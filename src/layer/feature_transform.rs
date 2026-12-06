//! Feature Transformation Layer Implementation
use std::fmt::{Debug};
use std::marker::PhantomData;

use nncombinator::arr::{Arr, Arr2};
use nncombinator::{Cons, Stack};
use nncombinator::device::{Device, DeviceBatchAveraging, DeviceCpu};
use nncombinator::error::{EvaluateError, LayerInstantiationError, TrainingError, ModelLoadError, PersistenceError};
#[cfg(feature = "cuda")]
use nncombinator::layer::PersistProgress;
use nncombinator::layer::{BackwardAll, BatchBackward, BatchBackwardBase, BackwardBase, BatchDataType, BatchForward, BatchForwardBase, BatchPreTrain, BatchPreTrainBase, BatchSize, Bridge, BridgeRepr, Forward, ForwardAll, OnStep, OutputTensorScalar, PreTrain, PreTrainBase, UpdateWeight};
use nncombinator::layer::{BridgeBase, BatchBridge};
use nncombinator::optimizer::{Optimizer, OptimizerBuilder};
#[cfg(feature = "cuda")]
use nncombinator::mem::AsRawSlice;
use nncombinator::persistence::{Linear, LinearPersistence, Persistence};
use nncombinator::ope::UnitValue;
#[cfg(feature = "cuda")]
use nncombinator::device::{DeviceAllocator, DeviceGpu};
#[cfg(feature = "cuda")]
use nncombinator::cuda::{CudaPtr, CudaTensor1dPtr, CudaTensor2dPtr, ReadMemory, WriteMemory};
#[cfg(feature = "cuda")]
use nncombinator::cuda::allocator::CudaAllocator;
use nncombinator::mapper::{BatchIdentityMapper, IdentityMapper};
use crate::device::{DeviceFeatureTransform, DeviceFeatureTransformEvaluation};
use crate::features::{HalfKP, HalfKPList};

pub struct FeatureTransformLayer<U,P,I,C,B,D,OP,const NI:usize,const NO:usize>
    where U: UnitValue<U>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          D: Device<U> + 'static,
          OP: Optimizer<U,D> {
    parent:P,
    device:D,
    units:C,
    bias:B,
    unit_optimizer:OP,
    bias_optimizer:OP,
    i:PhantomData<I>,
    u:PhantomData<U>
}

impl<U,P,I,OP,const NI:usize,const NO:usize> FeatureTransformLayer<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>
    where U: UnitValue<U>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             PreTrain,
          I: Debug + Send + Sync,
          OP: Optimizer<U,DeviceCpu> {
    #[inline]
    pub fn new<OB: OptimizerBuilder<U,DeviceCpu,Output=OP>>(parent:P,device:&DeviceCpu,ui: impl FnMut() -> U, bi: impl FnMut() -> U, b:&OB)
        -> Result<FeatureTransformLayer<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>, LayerInstantiationError> {

        let mut units = Vec::with_capacity(NI*NO);
        let mut bias = Vec::with_capacity(NO);

        units.resize_with(NI*NO,ui);
        bias.resize_with(NO,bi);

        Ok(FeatureTransformLayer {
            parent: parent,
            device: device.clone(),
            units: units.try_into()?,
            bias: bias.try_into()?,
            unit_optimizer: b.build(NI*NO)?,
            bias_optimizer: b.build(NO)?,
            i:PhantomData::<I>,
            u:PhantomData::<U>
        })
    }
}
#[cfg(feature = "cuda")]
impl<U,P,I,A,OP,const NI:usize,const NO:usize> FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where U: UnitValue<U>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             PreTrain,
             DeviceGpu<A>: Device<U> + 'static,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          OP: Optimizer<U,DeviceGpu<A>>,
          CudaPtr<U,A>: WriteMemory<U> {
    #[inline]
    pub fn new<UI,BI,OB: OptimizerBuilder<U,DeviceGpu<A>,Output=OP>>(parent:P,device:&DeviceGpu<A>,ui: UI, bi: BI, b:&OB)
        -> Result<FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>, LayerInstantiationError>
        where U: UnitValue<U>,
              UI: FnMut() -> U,
              BI: FnMut() -> U {
        let get_allocator = device.get_allocator();

        Ok(FeatureTransformLayer {
            parent: parent,
            device: device.clone(),
            units: CudaTensor2dPtr::with_initializer(get_allocator,ui)?,
            bias: CudaTensor1dPtr::with_initializer(get_allocator,bi)?,
            unit_optimizer: b.build(NI*NO)?,
            bias_optimizer: b.build(NO)?,
            i:PhantomData::<I>,
            u:PhantomData::<U>
        })
    }
}

impl<T,U,P,I,OP,const NI:usize,const NO:usize> Persistence<T,Linear> for FeatureTransformLayer<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>
    where T: LinearPersistence<U>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> + Persistence<T,Linear> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + PreTrain,
          U: UnitValue<U>,
          I: Debug + Send + Sync,
          OP: Optimizer<U,DeviceCpu> + 'static {
    fn load(&mut self, persistence: &mut T) -> Result<(),ModelLoadError> {
        self.parent.load(persistence)?;

        for b in self.bias.iter_mut() {
            *b = persistence.read()?;
        }

        for mut u in self.units.iter_mut() {
            for w in u.iter_mut() {
                *w = persistence.read()?;
            }
        }

        Ok(())
    }

    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        self.parent.save(persistence)?;

        for b in self.bias.iter() {
            persistence.write(*b)?;
        }

        for u in self.units.iter() {
            for w in u.iter() {
                persistence.write(*w)?;
            }
        }

        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<T,U,P,I,A,OP,const NI:usize,const NO:usize> Persistence<T,Linear>
    for FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where T: LinearPersistence<U>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> + Persistence<T,Linear> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + PreTrain,
          DeviceGpu<A>: Device<U>,
          U: UnitValue<U>,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          OP: Optimizer<U,DeviceGpu<A>> + 'static,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U> {
    fn load(&mut self, persistence: &mut T) -> Result<(),ModelLoadError> {
        self.parent.load(persistence)?;

        let mut bias = Arr::<U,NO>::new();

        for b in bias.iter_mut() {
            *b = persistence.read()?;
        }

        let mut units = Arr2::<U,NI,NO>::new();

        for mut u in units.iter_mut() {
            for w in u.iter_mut() {
                *w = persistence.read()?;
            }
        }

        self.bias.memcpy(bias.as_raw_slice().as_ptr(),NO)?;
        self.units.memcpy(units.as_raw_slice().as_ptr(),NI*NO)?;

        Ok(())
    }

    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        self.parent.save(persistence)?;

        let bias = Arr::<U,NO>::try_from(self.bias.read_to_vec()?)?;

        for b in bias.iter() {
            persistence.write(*b)?;
        }

        let units = Arr2::<U,NI,NO>::try_from(self.units.read_to_vec()?)?;

        for u in units.iter() {
            for w in u.iter() {
                persistence.write(*w)?;
            }
        }

        Ok(())
    }
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> Forward<HalfKP<NI>,Result<<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output,EvaluateError>>
    for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<U,D> + 'static,
          [(); NO*2]: {
    #[inline]
    fn forward(&self, input:&HalfKP<NI>) -> Result<<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output,EvaluateError> {
        self.device.forward_feature_transform(&self.bias,&self.units,input.into(),0)
    }
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> ForwardAll for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + 'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<U,D> + 'static,
          [(); NO * 2]: {
    type Input = I;
    type Output = <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output;

    #[inline]
    fn forward_all(&self, input: Self::Input) -> Result<Self::Output, EvaluateError> {
        let input = self.parent.forward_all(input)?;

        Ok(self.forward(&input)?)
    }
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> PreTrainBase for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + PreTrainBase<PreOutput=HalfKP<NI>>,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO>,
          U: UnitValue<U>,
          OP: Optimizer<U,D>,
          [(); NO * 2]: {
    type PreOutput = <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output;
    type OutStack = Cons<<P as PreTrainBase>::OutStack,<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output>;
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> PreTrain for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             ForwardAll<Input=I,Output=HalfKP<NI>> + 'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<U,D> + 'static,
          [(); NO * 2]: {

    #[inline]
    fn pre_train(&self, input: Self::Input) -> Result<Self::OutStack, EvaluateError> {
        let r = self.parent.pre_train(input)?;

        let u = r.map(|r| self.forward(r.into()))?;

        Ok(Cons(r,u))
    }
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BackwardBase for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + 'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<U,D> + 'static,
          Self:UpdateWeight,
          [(); NO * 2]: {
    type LossInputScalar = U;
    type LossInput = <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output;
}
impl<U,P,I,OP,const NI:usize,const NO:usize> BackwardAll<U> for FeatureTransformLayer<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + 'static,
          U: UnitValue<U>,
          DeviceCpu: Device<U> + DeviceFeatureTransform<U,Arr2<U,NI,NO>,Arr<U,NO>,NI,NO> + 'static,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<U,DeviceCpu> + 'static,
          for<'a> &'a <OP as Optimizer<U,DeviceCpu>>::InternalType: From<&'a Arr2<U,NI,NO>>,
          for<'a> &'a <OP as Optimizer<U,DeviceCpu>>::InternalType: From<&'a Arr<U,NO>>,
          for<'a> <OP as Optimizer<U,DeviceCpu>>::InternalUpdateType<'a>: From<&'a mut Arr2<U,NI,NO>>,
          for<'a> <OP as Optimizer<U,DeviceCpu>>::InternalUpdateType<'a>: From<&'a mut Arr<U,NO>>,
          [(); NO * 2]: {
    type LossOutput = ();

    #[inline]
    fn backward_all(&mut self, input: Self::LossInput, stack:Self::OutStack)
        -> Result<(<Self as BackwardAll<U>>::LossOutput,<Self as UpdateWeight>::GradientStack), TrainingError> {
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
impl<U,P,I,A,OP,const NI:usize,const NO:usize> BackwardAll<U>
    for FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          A: CudaAllocator,
          OP: Optimizer<U,DeviceGpu<A>> + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          CudaTensor1dPtr<U,A,NO>: WriteMemory<U> + ReadMemory<U>,
          CudaTensor2dPtr<U,A,NI,NO>: WriteMemory<U> + ReadMemory<U>,
          DeviceGpu<A>: Device<U> + DeviceFeatureTransform<U,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,NI,NO> +
                          DeviceBatchAveraging<CudaTensor2dPtr<U,A,NI,NO>,U> +
                          DeviceBatchAveraging<CudaTensor1dPtr<U,A,NO>,U> + 'static,
          for<'a> &'a <OP as Optimizer<U,DeviceGpu<A>>>::InternalType: From<&'a CudaTensor1dPtr<U,A,NO>>,
          for<'a> &'a <OP as Optimizer<U,DeviceGpu<A>>>::InternalType: From<&'a CudaTensor2dPtr<U,A,NI,NO>>,
          for<'a> <OP as Optimizer<U,DeviceGpu<A>>>::InternalUpdateType<'a>: From<&'a mut CudaTensor1dPtr<U,A,NO>>,
          for<'a> <OP as Optimizer<U,DeviceGpu<A>>>::InternalUpdateType<'a>: From<&'a mut CudaTensor2dPtr<U,A,NI,NO>>,
          [(); NO * 2]: {
    type LossOutput = ();

    #[inline]
    fn backward_all(&mut self, input: Self::LossInput, stack:Self::OutStack)
                    -> Result<(<Self as BackwardAll<U>>::LossOutput,<Self as UpdateWeight>::GradientStack), TrainingError> {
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

impl<U,P,I,OP,const NI:usize,const NO:usize> UpdateWeight for FeatureTransformLayer<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + UpdateWeight + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<U,DeviceCpu> + 'static,
          for<'a> &'a <OP as Optimizer<U,DeviceCpu>>::InternalType: From<&'a Arr2<U,NI,NO>>,
          for<'a> &'a <OP as Optimizer<U,DeviceCpu>>::InternalType: From<&'a Arr<U,NO>>,
          for<'a> <OP as Optimizer<U,DeviceCpu>>::InternalUpdateType<'a>: From<&'a mut Arr2<U,NI,NO>>,
          for<'a> <OP as Optimizer<U,DeviceCpu>>::InternalUpdateType<'a>: From<&'a mut Arr<U,NO>> {
    type GradientStack = Cons<<P as UpdateWeight>::GradientStack,(Arr2<U,NI,NO>,Arr<U,NO>)>;

    #[inline]
    fn update_weight(&mut self, stack: Self::GradientStack, batch_size: usize) -> Result<(), TrainingError> {
        let (s,(g,bg)) = stack.pop();

        let bg = self.device.batch_averaging(bg,batch_size * 2)?;
        let g = self.device.batch_averaging(g,batch_size * 2)?;

        self.bias_optimizer.update((&bg).into(), (&mut self.bias).into())?;
        self.unit_optimizer.update((&g).into(),(&mut self.units).into())?;

        Ok(self.parent.update_weight(s,batch_size)?)
    }
}
#[cfg(feature = "cuda")]
impl<U,P,I,A,OP,const NI:usize,const NO:usize> UpdateWeight
    for FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + UpdateWeight + 'static,
          DeviceGpu<A>: Device<U> +
                          DeviceBatchAveraging<CudaTensor2dPtr<U,A,NI,NO>,U> +
                          DeviceBatchAveraging<CudaTensor1dPtr<U,A,NO>,U> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          OP: Optimizer<U,DeviceGpu<A>> + 'static,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          CudaTensor1dPtr<U,A,NO>: ReadMemory<U>,
          CudaTensor2dPtr<U,A,NI,NO>: ReadMemory<U>,
          for<'a> &'a <OP as Optimizer<U,DeviceGpu<A>>>::InternalType: From<&'a CudaTensor1dPtr<U,A,NO>>,
          for<'a> &'a <OP as Optimizer<U,DeviceGpu<A>>>::InternalType: From<&'a CudaTensor2dPtr<U,A,NI,NO>>,
          for<'a> <OP as Optimizer<U,DeviceGpu<A>>>::InternalUpdateType<'a>: From<&'a mut CudaTensor1dPtr<U,A,NO>>,
          for<'a> <OP as Optimizer<U,DeviceGpu<A>>>::InternalUpdateType<'a>: From<&'a mut CudaTensor2dPtr<U,A,NI,NO>> {
    type GradientStack = Cons<<P as UpdateWeight>::GradientStack,(CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>)>;

    #[inline]
    fn update_weight(&mut self, stack: Self::GradientStack, batch_size: usize) -> Result<(), TrainingError> {
        let (s,(g,bg)) = stack.pop();

        let bg = self.device.batch_averaging(bg,batch_size * 2)?;
        let g = self.device.batch_averaging(g,batch_size * 2)?;

        self.bias_optimizer.update((&bg).into(), (&mut self.bias).into())?;
        self.unit_optimizer.update((&g).into(),(&mut self.units).into())?;

        Ok(self.parent.update_weight(s, batch_size)?)
    }
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BatchForwardBase for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchPreTrain +
             BatchBackward<()> + 'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<U,D> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          [(); NO * 2]: {
    type BatchInput = <I as BatchDataType>::Type;
    type BatchOutput = <D as DeviceFeatureTransform<U,C,B,NI,NO>>::BatchOutput;
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BatchForward for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> + BatchPreTrain + BatchBackward<()> +
             'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<U,D> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          [(); NO * 2]: {
    #[inline]
    fn batch_forward(&self, input: Self::BatchInput) -> Result<Self::BatchOutput, TrainingError> {
        let input = self.parent.batch_forward(input)?;

        self.device.batch_forward_feature_transform(&self.bias,&self.units,(&input).into(),0)
    }
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BatchPreTrainBase for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> + BatchPreTrain + BatchBackward<()> +
             'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<U,D> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          [(); NO * 2]: {
    type BatchPreOutput = <D as DeviceFeatureTransform<U,C,B,NI,NO>>::BatchOutput;
    type BatchOutStack = Cons<<P as BatchPreTrainBase>::BatchOutStack, <D as DeviceFeatureTransform<U,C,B,NI,NO>>::BatchOutput>;
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BatchPreTrain for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> +
             BatchPreTrain + BatchBackward<()> +
             'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<U,D> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          [(); NO * 2]:,
          Self: PreTrain {
    #[inline]
    fn batch_pre_train(&self, input: Self::BatchInput) -> Result<Self::BatchOutStack, TrainingError> {
        let r = self.parent.batch_pre_train(input)?;

        let u = r.map(|input| {
            self.device.batch_forward_feature_transform(&self.bias,&self.units,input.into(),0)
        })?;

        Ok(Cons(r,u))
    }
}

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BatchBackwardBase for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=<HalfKP<NI> as BatchDataType>::Type> +
             BatchPreTrain + BatchBackward<()> + BatchBackwardBase<BatchLossInput=()> +
             'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<U,D> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          Self: UpdateWeight,
          [(); NO * 2]: {
    type BatchLossInput = <D as DeviceFeatureTransform<U,C,B,NI,NO>>::BatchOutput;
    type BatchLossOutput = ();
}

impl<U,P,I,OP,const NI:usize,const NO:usize> BatchBackward<U>
    for FeatureTransformLayer<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> +
             BatchPreTrain + BatchBackward<()> + BatchBackwardBase<BatchLossInput=()> +
             'static,
             DeviceCpu: Device<U> + DeviceFeatureTransform<U,Arr2<U,NI,NO>,Arr<U,NO>,NI,NO> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static + BatchDataType,
          OP: Optimizer<U,DeviceCpu> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          for<'a> &'a <OP as Optimizer<U,DeviceCpu>>::InternalType: From<&'a Arr2<U,NI,NO>>,
          for<'a> &'a <OP as Optimizer<U,DeviceCpu>>::InternalType: From<&'a Arr<U,NO>>,
          for<'a> <OP as Optimizer<U,DeviceCpu>>::InternalUpdateType<'a>: From<&'a mut Arr2<U,NI,NO>>,
          for<'a> <OP as Optimizer<U,DeviceCpu>>::InternalUpdateType<'a>: From<&'a mut Arr<U,NO>>,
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
#[cfg(feature = "cuda")]
impl<U,P,I,A,OP,const NI:usize,const NO:usize> BatchBackward<U>
    for FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type,BatchOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchForward +
             BatchPreTrainBase<BatchPreOutput=HalfKPList<NI>> +
             BatchPreTrain + BatchBackward<()> + BatchBackwardBase<BatchLossInput=()> +
             'static,
          DeviceGpu<A>: Device<U> + DeviceFeatureTransform<U,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,NI,NO> +
                          DeviceBatchAveraging<CudaTensor2dPtr<U,A,NI,NO>,U> +
                          DeviceBatchAveraging<CudaTensor1dPtr<U,A,NO>,U> + 'static,
          U: UnitValue<U>,
          I: Debug + Send + Sync + 'static + BatchDataType,
          A: CudaAllocator,
          OP: Optimizer<U,DeviceGpu<A>> + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize,
          CudaPtr<U,A>: WriteMemory<U>,
          CudaTensor1dPtr<U,A,NO>: ReadMemory<U>,
          CudaTensor2dPtr<U,A,NI,NO>: ReadMemory<U>,
          for<'a> &'a <OP as Optimizer<U,DeviceGpu<A>>>::InternalType: From<&'a CudaTensor1dPtr<U,A,NO>>,
          for<'a> &'a <OP as Optimizer<U,DeviceGpu<A>>>::InternalType: From<&'a CudaTensor2dPtr<U,A,NI,NO>>,
          for<'a> <OP as Optimizer<U,DeviceGpu<A>>>::InternalUpdateType<'a>: From<&'a mut CudaTensor1dPtr<U,A,NO>>,
          for<'a> <OP as Optimizer<U,DeviceGpu<A>>>::InternalUpdateType<'a>: From<&'a mut CudaTensor2dPtr<U,A,NI,NO>>,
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

impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> OnStep for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where U: UnitValue<U>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> + OnStep,
          D: Device<U> + 'static,
          OP: Optimizer<U,D> {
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
impl<T,U,P,I,A,OP,const NI:usize,const NO:usize> PersistProgress<T,Linear>
    for FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where T: LinearPersistence<U>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> + PersistProgress<T,Linear> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> + PreTrain,
          DeviceGpu<A>: Device<U>,
          U: UnitValue<U>,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          OP: Optimizer<U,DeviceGpu<A>> + Persistence<T,Linear> + 'static,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U> {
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
impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> OutputTensorScalar for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where U: UnitValue<U>,
          P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<U> + 'static,
          OP: Optimizer<U,D> {
    type Scalar = U;
}
impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BridgeBase
    for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + 'static,
          U: Default + Clone + Copy + UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO>,
          C: 'static,
          B: 'static,
          OP: Optimizer<U,D> + 'static,
          <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type UseDevice = D;
    type RealScale = <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output;
    type RealOutput = <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output;
    type SourceInput = <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output;
}
impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> Bridge
    for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + 'static,
          U: Default + Clone + Copy + UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO>,
          C: 'static,
          B: 'static,
          OP: Optimizer<U,D> + 'static,
          <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type RealMapper<'a> = IdentityMapper<'a,<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output,Self::UseDevice>
        where Self: 'a;

    fn as_real<'a>(&'a self, input: &'a <Self as ForwardAll>::Output) -> Result<Self::RealMapper<'a>, EvaluateError>
        where Self: 'a {
        Ok(IdentityMapper::new(input))
    }
}
impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BridgeRepr
    for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain + 'static,
          U: Default + Clone + Copy + UnitValue<U>,
          I: Debug + Send + Sync + 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO>,
          C: 'static,
          B: 'static,
          OP: Optimizer<U,D> + 'static,
          <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type RepresentationOutput = <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output;
    type ReprMapper<'a> = IdentityMapper<'a,<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output,Self::UseDevice>
        where Self: 'a;

    fn as_repr<'a>(&'a self, input: &'a <Self as ForwardAll>::Output) -> Result<Self::ReprMapper<'a>, EvaluateError>
        where Self: 'a {
        Ok(IdentityMapper::new(input))
    }
}
impl<U,P,I,C,B,D,OP,const NI:usize,const NO:usize> BatchBridge
    for FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> +
             BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain +
             BatchForwardBase<BatchInput=<I as BatchDataType>::Type, BatchOutput=<HalfKP<NI> as BatchDataType>::Type> +
             BatchPreTrainBase<BatchPreOutput=<HalfKP<NI> as BatchDataType>::Type> + BatchPreTrain +
             BatchBackwardBase + BatchBackward<()> + 'static,
          U: Default + Clone + Copy + UnitValue<U>,
          I: Debug + Send + Sync + BatchDataType + 'static,
          D: Device<U> + DeviceFeatureTransform<U,C,B,NI,NO>,
          C: 'static,
          B: 'static,
          OP: Optimizer<U,D> + 'static,
          <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output: Debug + BatchDataType + 'static,
          <<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output as BatchDataType>::Type: Debug + BatchSize + 'static,
          <I as BatchDataType>::Type: Debug + BatchSize + 'static,
          [(); NO * 2]: {
    type BatchRealMapper<'a> = BatchIdentityMapper<'a,<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output,Self::UseDevice>
        where Self: 'a;

    fn batch_as_real<'a>(&'a self, input: &'a <<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output as BatchDataType>::Type) -> Result<Self::BatchRealMapper<'a>, EvaluateError>
        where Self: 'a {
        Ok(BatchIdentityMapper::new(input))
    }
}
pub trait FeatureTransformLayerInstantiation<U,P,I,C,BC,D,OP,const NI:usize,const NO:usize>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain,
          U: Default + Clone + Copy + UnitValue<U>,
          I: Debug + Send + Sync,
          OP: Optimizer<U,D>,
          D: Device<U> {
    /// Create an instance of LinedarLayers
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
    fn instantiation<B: OptimizerBuilder<U,D,Output=OP>>(parent:P,device:&D,ui: impl FnMut() -> U, bi: impl FnMut() -> U, b: &B)
                                                         -> Result<FeatureTransformLayer<U,P,I,C,BC,D,OP,NI,NO>,LayerInstantiationError>;
}

impl<U,P,I,OP,const NI:usize,const NO:usize> FeatureTransformLayerInstantiation<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>
    for FeatureTransformLayer<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain,
          U: Default + Clone + Copy + UnitValue<U>,
          I: Debug + Send + Sync,
          OP: Optimizer<U,DeviceCpu> {
    fn instantiation<B: OptimizerBuilder<U,DeviceCpu,Output=OP>>(parent: P, device:&DeviceCpu,ui: impl FnMut() -> U, bi: impl FnMut() -> U, b: &B)
                                                                    -> Result<FeatureTransformLayer<U,P,I,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,OP,NI,NO>,LayerInstantiationError> {
        FeatureTransformLayer::<_,_,_,Arr2<U,NI,NO>,Arr<U,NO>,DeviceCpu,_,NI,NO>::new(parent,device,ui,bi,b)
    }
}

pub struct FeatureTransformLayerBuilder<const NI:usize,const NO:usize> {
}

impl<const NI:usize,const NO:usize> FeatureTransformLayerBuilder<NI,NO> {
    /// Create an instance of FeatureTransformLayerBuilder
    pub fn new() -> FeatureTransformLayerBuilder<NI,NO> {
        FeatureTransformLayerBuilder {
        }
    }
}
#[cfg(feature = "cuda")]
impl<U,P,I,A,OP,const NI:usize,const NO:usize> FeatureTransformLayerInstantiation<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>
    for FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
             PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain,
          U: Default + Clone + Copy + UnitValue<U>,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          OP: Optimizer<U,DeviceGpu<A>>,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    fn instantiation<B: OptimizerBuilder<U,DeviceGpu<A>,Output=OP>>(parent: P, device:&DeviceGpu<A>,ui: impl FnMut() -> U, bi: impl FnMut() -> U, b: &B)
                                                                    -> Result<FeatureTransformLayer<U,P,I,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,OP,NI,NO>,LayerInstantiationError> {
        FeatureTransformLayer::<_,_,_,CudaTensor2dPtr<U,A,NI,NO>,CudaTensor1dPtr<U,A,NO>,DeviceGpu<A>,_,NI,NO>::new(parent,device,ui,bi,b)
    }
}

impl<const NI:usize,const NO:usize> FeatureTransformLayerBuilder<NI,NO> {
    /// Create an instance of FeatureTransformLayers
    /// # Arguments
    /// * `parent` - upper layer
    /// * `device` - Device object used for neural network computation
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`LayerInstantiationError`]
    pub fn build<U,C,B,P,D,I,OP,OB>(&self,parent: P, device:&D, ui: impl FnMut() -> U, bi: impl FnMut() -> U, b:&OB)
        -> Result<FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>,LayerInstantiationError>
        where P: ForwardAll<Input=I,Output=HalfKP<NI>> + BackwardBase<LossInputScalar=(), LossInput=()> + BackwardAll<()> +
                 PreTrainBase<PreOutput=HalfKP<NI>> + PreTrain,
              U: Clone + Copy + UnitValue<U>,
              I: Debug + Send + Sync + BatchDataType,
              D: Device<U> + 'static,
              OP: Optimizer<U,D> + 'static,
              OB: OptimizerBuilder<U,D,Output=OP>,
              <I as BatchDataType>::Type: Debug + BatchSize,
              FeatureTransformLayer<U,P,I,C,B,D,OP,NI,NO>: FeatureTransformLayerInstantiation<U,P,I,C,B,D,OP,NI,NO> {
        Ok(FeatureTransformLayer::<U,P,I,C,B,D,OP,NI,NO>::instantiation(parent,device,ui,bi,b)?)
    }
}
