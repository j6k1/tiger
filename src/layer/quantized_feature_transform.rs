//! Quantized Feature Transformation Layer Implementation
use std::fmt::{Debug};
use std::marker::PhantomData;

use nncombinator::arr::{Arr, Arr2};
use nncombinator::{Cons, Stack};
use nncombinator::device::Device;
use nncombinator::error::{EvaluateError, LayerInstantiationError, TrainingError, ModelLoadError, PersistenceError};
#[cfg(feature = "cuda")]
use nncombinator::layer::PersistProgress;
use nncombinator::layer::{BackwardAll, BatchBackward, BatchBackwardBase, BackwardBase, BatchDataType, BatchForward, BatchForwardBase, BatchPreTrain, BatchPreTrainBase, BatchSize, Bridge, BridgeBase, BridgeRepr, BatchBridge, BatchBridgeRepr, Forward, ForwardAll, InputMax, InputScale, InputTensorScalar, OnStep, OutputTensorScalar, PreTrain, PreTrainBase, UpdateWeight};
use nncombinator::optimizer::{Optimizer, OptimizerBuilder};
#[cfg(feature = "cuda")]
use nncombinator::mem::AsRawSlice;
use nncombinator::persistence::{Linear, LinearPersistence, Persistence};
#[cfg(feature = "cuda")]
use nncombinator::device::{DeviceAllocator, DeviceGpu};
#[cfg(feature = "cuda")]
use nncombinator::device::DeviceBatchAveraging;
use nncombinator::device::bridge::DeviceBridge;
use nncombinator::device::scale::DeviceScale;
use nncombinator::mapper::{BatchInternalReprMapper, BatchScalingMapper, InternalReprMapper, ScalingMapper};
#[cfg(feature = "cuda")]
use nncombinator::cuda::{CudaPtr, CudaTensor1dPtr, CudaTensor2dPtr, Kernel, ReadMemory, WriteMemory};
#[cfg(feature = "cuda")]
use crate::kernel::{FeatureTransformQuantizingWeights, FeatureTransformQuantizingWeightsArgs, FeatureTransformOutputMaxEstimation, FeatureTransformOutputMaxEstimationArgs, FeatureTransformOutputMaxEstimationGroup, ReduceMax, ReduceMaxArgs};
#[cfg(feature = "cuda")]
use nncombinator::cuda::allocator::CudaAllocator;
use crate::device::{DeviceFeatureTransform, DeviceFeatureTransformEvaluation};
#[cfg(feature = "cuda")]
use crate::device::DeviceQuantizedFeatureTransform;
use crate::features::{HalfKP, HalfKPList};

/// Feature transformation layer with quantization aware training support.
/// The f32 master weights (`units` / `bias`) are what the gradients update, while the i16 copies
/// (`qunits` / `qbias`) consumed by the forward propagation are rebuilt from the masters through
/// [`DeviceQuantizedFeatureTransform::quantization`] after every optimizer step, exactly like the
/// quantized linear layer of nncombinator does. The forward kernels accumulate in exact int32
/// arithmetic and fuse the saturating right shift by `shift`, so a single sample stays on the
/// quantized grid as int8 until it is dequantized right before the activation function downstream.
/// ([`Quantization`](nncombinator::layer::Quantization) is only used to load an inference-only
/// model, so this layer loads through persistence instead.)
pub struct QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<f32> + 'static {
    parent:P,
    device:D,
    units:C,
    bias:B,
    qunits:QC,
    qbias:QB,
    scale:f32,
    shift:usize,
    input_scale:f32,
    input_max:f32,
    unit_optimizer:OP,
    bias_optimizer:OP,
    i:PhantomData<I>
}

#[cfg(feature = "cuda")]
impl<P,I,A,OP,const NI:usize,const NO:usize> QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             PreTrain,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          OP: Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>,
          DeviceGpu<A>: Device<f32> + 'static,
          CudaPtr<f32,A>: WriteMemory<f32>,
          CudaPtr<i16,A>: WriteMemory<i16> {
    #[inline]
    pub fn new<UI,BI,OB: OptimizerBuilder<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer,Output=OP>>(parent:P,device:&DeviceGpu<A>,ui: UI, bi: BI, b:&OB)
        -> Result<QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>, LayerInstantiationError>
        where UI: FnMut() -> f32,
              BI: FnMut() -> f32 {
        let get_allocator = device.get_allocator();

        Ok(QuantizedFeatureTransformLayer {
            parent: parent,
            device: device.clone(),
            units: CudaTensor2dPtr::with_initializer(get_allocator,ui)?,
            bias: CudaTensor1dPtr::with_initializer(get_allocator,bi)?,
            qunits: CudaTensor2dPtr::with_initializer(get_allocator,|| 0i16)?,
            qbias: CudaTensor1dPtr::with_initializer(get_allocator,|| 0i16)?,
            scale: 1.,
            shift: 1,
            input_scale: 1.,
            input_max: 1.,
            unit_optimizer: b.build(NI*NO)?,
            bias_optimizer: b.build(NO)?,
            i:PhantomData::<I>
        })
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> Forward<HalfKP<NI>,Result<<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output,EvaluateError>>
    for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO> + 'static,
          I: Debug + Send + Sync,
          [(); NO * 2]: {
    #[inline]
    fn forward(&self, input:&HalfKP<NI>) -> Result<<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output,EvaluateError> {
        self.device.forward_feature_transform(&self.qbias,&self.qunits,input.into(),self.shift)
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> ForwardAll for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO> + 'static,
          I: Debug + Send + Sync + 'static,
          [(); NO * 2]: {
    type Input = I;
    type Output = <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output;

    #[inline]
    fn forward_all(&self, input: Self::Input) -> Result<Self::Output, EvaluateError> {
        let input = self.parent.forward_all(input)?;

        Ok(self.forward(&input)?)
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> PreTrainBase for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + PreTrainBase<PreOutput=HalfKP<NI>>,
          I: Debug + Send + Sync,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransform<i8,QC,QB,NI,NO>,
          OP: Optimizer<f32,D,D::Optimizer>,
          [(); NO * 2]: {
    type PreOutput = <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output;
    type OutStack = Cons<<P as PreTrainBase>::OutStack,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output>;
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> PreTrain for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             ForwardAll<Input=I,Output=HalfKP<NI>> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransform<i8,QC,QB,NI,NO> + 'static,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          [(); NO * 2]: {

    #[inline]
    fn pre_train(&self, input: Self::Input) -> Result<Self::OutStack, EvaluateError> {
        let r = self.parent.pre_train(input)?;

        let u = r.map(|r| self.forward(r.into()))?;

        Ok(Cons(r,u))
    }
}

// the backpropagated loss arrives as f32 gradients of the master weights' float forward output,
// because every gradient kernel runs on the unquantized masters rather than on the i16 copies
impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BackwardBase for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransform<i8,QC,QB,NI,NO> + DeviceFeatureTransformEvaluation<f32,C,B,NI,NO> + 'static,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          Self:UpdateWeight,
          [(); NO * 2]: {
    type LossInputScalar = f32;
    type LossInput = <D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output;
}

#[cfg(feature = "cuda")]
impl<P,I,A,OP,const NI:usize,const NO:usize> BackwardAll<f32>
    for QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + 'static,
          I: Debug + Send + Sync + 'static,
          A: CudaAllocator + Clone,
          OP: Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer> + 'static,
          DeviceGpu<A>: Device<f32> + DeviceFeatureTransform<i8,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,NI,NO> +
                          DeviceFeatureTransform<f32,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,NI,NO> + 'static,
          CudaPtr<f32,A>: ReadMemory<f32> + WriteMemory<f32>,
          CudaPtr<FeatureTransformOutputMaxEstimationGroup,A>: WriteMemory<FeatureTransformOutputMaxEstimationGroup>,
          for<'a> FeatureTransformQuantizingWeights::<'a,A,NI,NO>: Kernel<Args=FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO>>,
          for<'a> FeatureTransformOutputMaxEstimation::<'a,A,NI,NO>: Kernel<Args=FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO>>,
          for<'a> ReduceMax::<'a,A>: Kernel<Args=ReduceMaxArgs<'a,A>>,
          CudaTensor1dPtr<f32,A,NO>: ReadMemory<f32>,
          CudaTensor2dPtr<f32,A,NI,NO>: ReadMemory<f32>,
          for<'a> &'a <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalType: From<&'a CudaTensor1dPtr<f32,A,NO>>,
          for<'a> &'a <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalType: From<&'a CudaTensor2dPtr<f32,A,NI,NO>>,
          for<'a> <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalUpdateType<'a>: From<&'a mut CudaTensor1dPtr<f32,A,NO>>,
          for<'a> <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalUpdateType<'a>: From<&'a mut CudaTensor2dPtr<f32,A,NI,NO>>,
          [(); NO * 2]: {
    type LossOutput = ();

    #[inline]
    fn backward_all(&mut self, input: Self::LossInput, stack:Self::OutStack)
                    -> Result<(<Self as BackwardAll<f32>>::LossOutput,<Self as UpdateWeight>::GradientStack), TrainingError> {
        let (s,_) = stack.pop();

        let loss = input;

        let g = s.map(|o| {
            self.device.backward_feature_transform_weight_gradient(o.into(),&loss)
        })?;

        let bg = self.device.backward_feature_transform_bias_gradient(&loss)?;

        let (_,s) = self.parent.backward_all((), s)?;

        Ok(((),Cons(s,(g,bg))))
    }
}

#[cfg(feature = "cuda")]
impl<P,I,A,OP,const NI:usize,const NO:usize> UpdateWeight
    for QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + UpdateWeight + 'static,
          I: Debug + Send + Sync + 'static,
          A: CudaAllocator + Clone,
          OP: Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer> + 'static,
          DeviceGpu<A>: Device<f32> +
                          DeviceBatchAveraging<CudaTensor2dPtr<f32,A,NI,NO>,f32> +
                          DeviceBatchAveraging<CudaTensor1dPtr<f32,A,NO>,f32> +
                          DeviceQuantizedFeatureTransform<CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,NI,NO,QUnits=CudaTensor2dPtr<i16,A,NI,NO>,QBias=CudaTensor1dPtr<i16,A,NO>> + 'static,
          CudaPtr<f32,A>: ReadMemory<f32> + WriteMemory<f32>,
          CudaPtr<FeatureTransformOutputMaxEstimationGroup,A>: WriteMemory<FeatureTransformOutputMaxEstimationGroup>,
          for<'a> FeatureTransformQuantizingWeights::<'a,A,NI,NO>: Kernel<Args=FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO>>,
          for<'a> FeatureTransformOutputMaxEstimation::<'a,A,NI,NO>: Kernel<Args=FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO>>,
          for<'a> ReduceMax::<'a,A>: Kernel<Args=ReduceMaxArgs<'a,A>>,
          for<'a> &'a <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalType: From<&'a CudaTensor1dPtr<f32,A,NO>>,
          for<'a> &'a <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalType: From<&'a CudaTensor2dPtr<f32,A,NI,NO>>,
          for<'a> <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalUpdateType<'a>: From<&'a mut CudaTensor1dPtr<f32,A,NO>>,
          for<'a> <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalUpdateType<'a>: From<&'a mut CudaTensor2dPtr<f32,A,NI,NO>>,
          [(); NO * 2]: {
    type GradientStack = Cons<<P as UpdateWeight>::GradientStack,(CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>)>;

    #[inline]
    fn update_weight(&mut self, stack: Self::GradientStack, batch_size: usize) -> Result<(), TrainingError> {
        let (s,(g,bg)) = stack.pop();

        let bg = self.device.batch_averaging(bg,batch_size * 2)?;
        let g = self.device.batch_averaging(g,batch_size * 2)?;

        self.bias_optimizer.update((&bg).into(), (&mut self.bias).into())?;
        self.unit_optimizer.update((&g).into(),(&mut self.units).into())?;

        let r = self.parent.update_weight(s, batch_size)?;

        // the masters changed, so quantize them again to keep the i16 copies used by the forward
        // propagation in sync like QuantizedLinearLayer does. The master weights live in device
        // memory, so this stays on the GPU with no host round trip
        let (scale,shift,input_scale,max_input,qunits,qbias) = self.device.quantization(&self.units,&self.bias)?;

        self.scale = scale;
        self.shift = shift;
        self.input_scale = input_scale;
        self.input_max = max_input;
        self.qunits = qunits;
        self.qbias = qbias;

        Ok(r)
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BatchForwardBase for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransform<i8,QC,QB,NI,NO>,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<f32,D,D::Optimizer>,
          <I as BatchDataType>::Type: Debug + BatchSize,
          [(); NO * 2]: {
    type BatchInput = <I as BatchDataType>::Type;
    type BatchOutput = <D as DeviceFeatureTransform<i8,QC,QB,NI,NO>>::BatchOutput;
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BatchForward for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> + BatchPreTrain + BatchBackward<()> +
             'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransform<i8,QC,QB,NI,NO> + 'static,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          [(); NO * 2]: {
    #[inline]
    fn batch_forward(&self, input: Self::BatchInput) -> Result<Self::BatchOutput, TrainingError> {
        let input = self.parent.batch_forward(input)?;

        self.device.batch_forward_feature_transform(&self.qbias,&self.qunits,(&input).into(),self.shift)
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BatchPreTrainBase for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> + BatchPreTrain + BatchBackward<()> +
             'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransform<i8,QC,QB,NI,NO> + 'static,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          [(); NO * 2]: {
    type BatchPreOutput = <D as DeviceFeatureTransform<i8,QC,QB,NI,NO>>::BatchOutput;
    type BatchOutStack = Cons<<P as BatchPreTrainBase>::BatchOutStack, <D as DeviceFeatureTransform<i8,QC,QB,NI,NO>>::BatchOutput>;
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BatchPreTrain for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> +
             BatchPreTrain + BatchBackward<()> +
             'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransform<i8,QC,QB,NI,NO> + 'static,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          [(); NO * 2]:,
          Self: PreTrain {
    #[inline]
    fn batch_pre_train(&self, input: Self::BatchInput) -> Result<Self::BatchOutStack, TrainingError> {
        let r = self.parent.batch_pre_train(input)?;

        let u = r.map(|input| {
            self.device.batch_forward_feature_transform(&self.qbias,&self.qunits,input.into(),self.shift)
        })?;

        Ok(Cons(r,u))
    }
}

// the batch loss arrives as f32 gradients of the float forward propagation of the master weights,
// mirroring the single sample BackwardBase contract
impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BatchBackwardBase for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> +
             BatchPreTrain + BatchBackward<()> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          D: Device<f32> + DeviceFeatureTransform<i8,QC,QB,NI,NO> + DeviceFeatureTransform<f32,C,B,NI,NO> + 'static,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          Self: UpdateWeight,
          [(); NO * 2]: {
    type BatchLossInput = <D as DeviceFeatureTransform<f32,C,B,NI,NO>>::BatchOutput;
    type BatchLossOutput = ();
}

#[cfg(feature = "cuda")]
impl<P,I,A,OP,const NI:usize,const NO:usize> BatchBackward<f32>
    for QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> +
             BatchPreTrain + BatchBackward<()> + BatchBackwardBase<BatchLossInput=()> +
             'static,
          DeviceGpu<A>: Device<f32> + DeviceFeatureTransform<i8,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,NI,NO> +
                          DeviceFeatureTransform<f32,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,NI,NO> +
                          DeviceBatchAveraging<CudaTensor2dPtr<f32,A,NI,NO>,f32> +
                          DeviceBatchAveraging<CudaTensor1dPtr<f32,A,NO>,f32> + 'static,
          I: Debug + Send + Sync + 'static + BatchDataType,
          A: CudaAllocator + Clone,
          OP: Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          CudaPtr<f32,A>: ReadMemory<f32> + WriteMemory<f32>,
          CudaPtr<FeatureTransformOutputMaxEstimationGroup,A>: WriteMemory<FeatureTransformOutputMaxEstimationGroup>,
          for<'a> FeatureTransformQuantizingWeights::<'a,A,NI,NO>: Kernel<Args=FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO>>,
          for<'a> FeatureTransformOutputMaxEstimation::<'a,A,NI,NO>: Kernel<Args=FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO>>,
          for<'a> ReduceMax::<'a,A>: Kernel<Args=ReduceMaxArgs<'a,A>>,
          CudaTensor1dPtr<f32,A,NO>: ReadMemory<f32>,
          CudaTensor2dPtr<f32,A,NI,NO>: ReadMemory<f32>,
          for<'a> &'a <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalType: From<&'a CudaTensor1dPtr<f32,A,NO>>,
          for<'a> &'a <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalType: From<&'a CudaTensor2dPtr<f32,A,NI,NO>>,
          for<'a> <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalUpdateType<'a>: From<&'a mut CudaTensor1dPtr<f32,A,NO>>,
          for<'a> <OP as Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>>::InternalUpdateType<'a>: From<&'a mut CudaTensor2dPtr<f32,A,NI,NO>>,
          [(); NO * 2]: {

    #[inline]
    fn batch_backward(&mut self, input: Self::BatchLossInput, stack: Self::BatchOutStack)
        -> Result<(<Self as BatchBackwardBase>::BatchLossOutput,<Self as UpdateWeight>::GradientStack), TrainingError> {
        let (s, _) = stack.pop();

        let loss = input;

        let g = s.map(|o| {
            self.device.batch_backward_feature_transform_weight_gradient(o.into(), &loss)
        })?;

        let bg = self.device.batch_feature_transform_bias_gradient(&loss)?;


        let (_,s) = self.parent.batch_backward((), s)?;

        Ok(((),Cons(s,(g,bg))))
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> OnStep for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + OnStep,
          I: Debug + Send + Sync,
          D: Device<f32> + 'static,
          OP: Optimizer<f32,D,D::Optimizer> {
    fn on_step(&mut self, step: usize) -> Result<(), TrainingError> {
        self.unit_optimizer.on_step(step)?;
        self.bias_optimizer.on_step(step)?;

        Ok(self.parent.on_step(step)?)
    }
    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.unit_optimizer.on_frequently_step(step,frequently_step)?;
        self.bias_optimizer.on_frequently_step(step,frequently_step)?;

        Ok(self.parent.on_frequently_step(step,frequently_step)?)
    }
}

#[cfg(feature = "cuda")]
impl<T,P,I,A,OP,const NI:usize,const NO:usize> PersistProgress<T,Linear>
    for QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where T: LinearPersistence<f32>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> + PersistProgress<T,Linear> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + PreTrain,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          OP: Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer> + Persistence<T,Linear> + 'static,
          DeviceGpu<A>: Device<f32>,
          CudaPtr<f32,A>: ReadMemory<f32> + WriteMemory<f32> {
    fn load_progress(&mut self, persistence: &mut T) -> Result<(), TrainingError> {
        self.parent.load_progress(persistence)?;

        self.unit_optimizer.load(persistence)?;
        self.bias_optimizer.load(persistence)?;

        Ok(())
    }

    fn save_progress(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        self.parent.save_progress(persistence)?;

        self.unit_optimizer.save(persistence)?;
        self.bias_optimizer.save(persistence)?;

        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl<T,P,I,A,OP,const NI:usize,const NO:usize> Persistence<T,Linear>
    for QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where T: LinearPersistence<f32>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> + Persistence<T,Linear>,
          I: Debug + Send + Sync,
          A: CudaAllocator + Clone,
          OP: Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer> + 'static,
          DeviceGpu<A>: Device<f32> +
                         DeviceQuantizedFeatureTransform<CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,NI,NO,QUnits=CudaTensor2dPtr<i16,A,NI,NO>,QBias=CudaTensor1dPtr<i16,A,NO>>,
          CudaPtr<f32,A>: ReadMemory<f32> + WriteMemory<f32>,
          CudaPtr<FeatureTransformOutputMaxEstimationGroup,A>: WriteMemory<FeatureTransformOutputMaxEstimationGroup>,
          for<'a> FeatureTransformQuantizingWeights::<'a,A,NI,NO>: Kernel<Args=FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO>>,
          for<'a> FeatureTransformOutputMaxEstimation::<'a,A,NI,NO>: Kernel<Args=FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO>>,
          for<'a> ReduceMax::<'a,A>: Kernel<Args=ReduceMaxArgs<'a,A>>,
          CudaPtr<i16,A>: WriteMemory<i16> {
    /// nn.bin stores the f32 master weights of this layer. They are loaded into the device masters
    /// and quantized once into the i16 copies together with the scale / shift metadata downstream
    /// layers need, then training keeps both in sync through UpdateWeight.
    fn load(&mut self, persistence: &mut T) -> Result<(),ModelLoadError> {
        self.parent.load(persistence)?;

        let mut bias = Arr::<f32,NO>::new();

        for b in bias.iter_mut() {
            *b = persistence.read()?;
        }

        let mut units = Arr2::<f32,NI,NO>::new();

        for mut u in units.iter_mut() {
            for w in u.iter_mut() {
                *w = persistence.read()?;
            }
        }

        self.bias.memcpy(bias.as_raw_slice().as_ptr(),NO)?;
        self.units.memcpy(units.as_raw_slice().as_ptr(),NI*NO)?;

        let (scale,shift,input_scale,max_input,qunits,qbias) = self.device.quantization(&self.units,&self.bias)?;

        self.scale = scale;
        self.shift = shift;
        self.input_scale = input_scale;
        self.input_max = max_input;
        self.qunits = qunits;
        self.qbias = qbias;

        Ok(())
    }
    /// The exact f32 master weights are written back, so resuming training keeps the full precision
    /// and requantizing the loaded values reproduces a quantized network consistent with them.
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        self.parent.save(persistence)?;

        let bias = Arr::<f32,NO>::try_from(self.bias.read_to_vec()?)?;

        for b in bias.iter() {
            persistence.write(*b)?;
        }

        let units = Arr2::<f32,NI,NO>::try_from(self.units.read_to_vec()?)?;

        for u in units.iter() {
            for w in u.iter() {
                persistence.write(*w)?;
            }
        }

        Ok(())
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> InputTensorScalar for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<f32> + 'static {
    // the layer is fed sparse HalfKP features, and both sides of it live on the int8 quantized grid
    type Scalar = i8;
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> OutputTensorScalar for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<f32> + 'static {
    // the tensors this layer hands to the next quantized layer hold int8 activations
    type Scalar = i8;
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> InputMax for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<f32> + 'static {
    type Scalar = f32;
    fn input_max(&self) -> Self::Scalar {
        self.input_max
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> InputScale for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<f32> + 'static {
    fn input_scale(&self) -> f32 {
        self.input_scale
    }
}

// the bridge of this layer converts its quantized activations back into the float domain that the
// master weight gradients are computed in, exactly like a quantized linear layer does: an exact
// widening cast on the device followed by this layer's output scale. the gradient kernels of the
// layer above deref it as their float input, so the values have to match what the unquantized
// forward propagation produced.
impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BridgeBase
    for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          D: Device<f32> +
             DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO> +
             DeviceFeatureTransformEvaluation<f32,C,B,NI,NO> + 'static,
          <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          <D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type UseDevice = D;
    type RealScale = <D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output;
    type RealOutput = <D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output;
    type SourceInput = <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output;
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> Bridge
    for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          D: Device<f32> +
             DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO> +
             DeviceFeatureTransformEvaluation<f32,C,B,NI,NO> +
             DeviceBridge<i8,f32,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output> +
             DeviceScale<f32,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output,{NO*2}> + 'static,
          <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          <D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type RealMapper<'a> = ScalingMapper<'a,f32,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output,D,{NO*2}>
        where Self: 'a;

    #[inline]
    fn as_real<'a>(&'a self, input:&'a <Self as BridgeBase>::SourceInput) -> Result<Self::RealMapper<'a>,EvaluateError>
        where Self: 'a {
        let o = self.device.bridge_forward(input)?;

        ScalingMapper::new(&self.device,input,&o,self.scale)
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BridgeRepr
    for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          D: Device<f32> +
             DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO> +
             DeviceFeatureTransformEvaluation<f32,C,B,NI,NO> +
             DeviceBridge<f32,i8,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output> + 'static,
          <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          <D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type RepresentationOutput = <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output;
    type ReprMapper<'a> = InternalReprMapper<'a,f32,i8,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output,D,{NO*2}>
        where Self: 'a;

    #[inline]
    fn as_repr<'a>(&'a self, input:&'a <Self as BridgeBase>::RealOutput) -> Result<Self::ReprMapper<'a>,EvaluateError>
        where Self: 'a {
        InternalReprMapper::new(&self.device,input)
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BatchBridge
    for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> + BatchPreTrain + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          I: Debug + Send + Sync + 'static + BatchDataType,
          <I as BatchDataType>::Type: Debug + BatchSize + 'static,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          D: Device<f32> +
             DeviceFeatureTransform<i8,QC,QB,NI,NO> +
             DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO> +
             DeviceFeatureTransformEvaluation<f32,C,B,NI,NO> +
             DeviceBridge<i8,f32,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output> +
             DeviceScale<f32,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output,{NO*2}> + 'static,
          <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          <D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type BatchRealMapper<'a> = BatchScalingMapper<'a,f32,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output,D,{NO*2}>;

    #[inline]
    fn batch_as_real<'a>(&'a self, input:&'a <Self::SourceInput as BatchDataType>::Type) -> Result<Self::BatchRealMapper<'a>,EvaluateError>
        where Self: 'a {
        let o = self.device.batch_bridge_forward(input)?;

        Ok(BatchScalingMapper::new(&self.device,input,&o,self.scale)?)
    }
}

impl<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize> BatchBridgeRepr
    for QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + 'static,
          C: 'static,
          B: 'static,
          QC: 'static,
          QB: 'static,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<f32,D,D::Optimizer> + 'static,
          D: Device<f32> +
             DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO> +
             DeviceFeatureTransformEvaluation<f32,C,B,NI,NO> +
             DeviceBridge<f32,i8,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output> + 'static,
          <D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          <D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type BatchReprMapper<'a> = BatchInternalReprMapper<'a,f32,i8,<D as DeviceFeatureTransformEvaluation<f32,C,B,NI,NO>>::Output,<D as DeviceFeatureTransformEvaluation<i8,QC,QB,NI,NO>>::Output,D,{NO*2}>;

    #[inline]
    fn batch_as_repr<'a>(&'a self, input:&'a <Self::RealOutput as BatchDataType>::Type) -> Result<Self::BatchReprMapper<'a>,EvaluateError>
        where Self: 'a {
        Ok(BatchInternalReprMapper::new(&self.device,input)?)
    }
}

pub trait QuantizedFeatureTransformLayerInstantiation<P,I,C,B,QC,QB,D,OP,const NI:usize,const NO:usize>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<f32>,
          OP: Optimizer<f32,D,D::Optimizer>,
          [(); NO * 2]: {
    /// Create an instance of QuantizedFeatureTransformLayer
    /// # Arguments
    /// * `parent` - upper layer
    /// * `device` - Device object used for neural network computation
    /// * `ui` - Callback to generate weight of unit
    /// * `bi` - Callback to generate weight of bias
    /// * `b` - optimizer builder
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`LayerInstantiationError`]
    fn instantiation<OB: OptimizerBuilder<f32,D,D::Optimizer,Output=OP>>(parent:P,device:&D,ui: impl FnMut() -> f32, bi: impl FnMut() -> f32, b: &OB)
        -> Result<QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>,LayerInstantiationError>;
}

pub struct QuantizedFeatureTransformLayerBuilder<const NI:usize,const NO:usize> {
}

impl<const NI:usize,const NO:usize> QuantizedFeatureTransformLayerBuilder<NI,NO> {
    /// Create an instance of QuantizedFeatureTransformLayerBuilder
    pub fn new() -> QuantizedFeatureTransformLayerBuilder<NI,NO> {
        QuantizedFeatureTransformLayerBuilder {
        }
    }
}

#[cfg(feature = "cuda")]
impl<P,I,A,OP,const NI:usize,const NO:usize> QuantizedFeatureTransformLayerInstantiation<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>
    for QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          OP: Optimizer<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer>,
          DeviceGpu<A>: Device<f32>,
          CudaPtr<f32,A>: WriteMemory<f32>,
          CudaPtr<i16,A>: WriteMemory<i16>,
          [(); NO * 2]: {
    fn instantiation<OB: OptimizerBuilder<f32,DeviceGpu<A>,<DeviceGpu<A> as Device<f32>>::Optimizer,Output=OP>>(parent:P,device:&DeviceGpu<A>,ui: impl FnMut() -> f32, bi: impl FnMut() -> f32, b: &OB)
        -> Result<QuantizedFeatureTransformLayer<P,I,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,OP,NI,NO>,LayerInstantiationError> {
        QuantizedFeatureTransformLayer::<_,_,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,_,NI,NO>::new(parent, device, ui, bi, b)
    }
}

impl<const NI:usize,const NO:usize> QuantizedFeatureTransformLayerBuilder<NI,NO> {
    /// Create an instance of QuantizedFeatureTransformLayers
    /// # Arguments
    /// * `parent` - upper layer
    /// * `device` - Device object used for neural network computation
    /// * `ui` - Callback to generate weight of unit
    /// * `bi` - Callback to generate weight of bias
    /// * `b` - optimizer builder
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`LayerInstantiationError`]
    pub fn build<C,B,QC,QB,P,D,I,OP,OB>(&self,parent: P, device:&D, ui: impl FnMut() -> f32, bi: impl FnMut() -> f32, b:&OB)
        -> Result<QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>,LayerInstantiationError>
        where P: ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
                 PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain,
              I: Debug + Send + Sync + BatchDataType,
              D: Device<f32> + 'static,
              OP: Optimizer<f32,D,D::Optimizer> + 'static,
              OB: OptimizerBuilder<f32,D,D::Optimizer,Output=OP>,
              <I as BatchDataType>::Type: Debug + BatchSize,
              QuantizedFeatureTransformLayer<P,I,C,B,QC,QB,D,OP,NI,NO>: QuantizedFeatureTransformLayerInstantiation<P,I,C,B,QC,QB,D,OP,NI,NO>,
              [(); NO * 2]: {
        Ok(QuantizedFeatureTransformLayer::<P,I,C,B,QC,QB,D,OP,NI,NO>::instantiation(parent,device,ui,bi,b)?)
    }
}
