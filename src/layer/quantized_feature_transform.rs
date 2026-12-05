//! Quantized Feature Transformation Layer Implementation
use std::fmt::{Debug};
use std::marker::PhantomData;

use nncombinator::arr::{Arr, Arr2};
use nncombinator::device::Device;
use nncombinator::error::{EvaluateError, LayerInstantiationError, TrainingError};
use nncombinator::layer::{BatchDataType, BatchSize, Forward, ForwardAll, InputMax, InputScale, OnStep, OutputTensorScalar, Quantization};
use nncombinator::persistence::{Linear, LinearPersistence};
#[cfg(feature = "cuda")]
use nncombinator::device::{DeviceAllocator, DeviceGpu};
#[cfg(feature = "cuda")]
use nncombinator::cuda::{CudaPtr, CudaTensor1dPtr};
#[cfg(feature = "cuda")]
use nncombinator::cuda::CudaTensor2dPtr;
#[cfg(feature = "cuda")]
use nncombinator::cuda::WriteMemory;
#[cfg(feature = "cuda")]
use nncombinator::cuda::allocator::CudaAllocator;
use crate::device::{DeviceFeatureTransformEvaluation, DeviceQuantizedFeatureTransform};
use crate::features::HalfKP;

/// Feature transformation layer with quantized (int16) weights and bias.
/// The forward propagation runs on the exact int32 accumulation kernels of the device
/// (see src/device/simd.rs and the short kernels in src/kernel.cu), so its result matches
/// the CPU reference bit for bit. The f32 weights are quantized once by the [`Quantization`]
/// implementation, exactly like DiffFeatureTransformLayer does on the CPU side.
/// Backpropagation is not implemented for this layer: training keeps using the f32
/// FeatureTransformLayer and its f32 kernels.
pub struct QuantizedFeatureTransformLayer<U,P,I,C,B,D,const NI:usize,const NO:usize>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<U> + 'static {
    parent:P,
    device:D,
    units:C,
    bias:B,
    scale:f32,
    shift:usize,
    input_scale:f32,
    input_max:f32,
    i:PhantomData<I>,
    u:PhantomData<U>
}
#[cfg(feature = "cuda")]
impl<U,P,I,A,const NI:usize,const NO:usize> QuantizedFeatureTransformLayer<U,P,I,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,NI,NO>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          CudaPtr<i16,A>: WriteMemory<i16> {
    #[inline]
    pub fn new(parent:P,device:&DeviceGpu<A>)
        -> Result<QuantizedFeatureTransformLayer<U,P,I,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,NI,NO>, LayerInstantiationError> {

        let get_allocator = device.get_allocator();

        Ok(QuantizedFeatureTransformLayer {
            parent: parent,
            device: device.clone(),
            units: CudaTensor2dPtr::with_initializer(get_allocator,|| 0i16)?,
            bias: CudaTensor1dPtr::with_initializer(get_allocator,|| 0i16)?,
            scale: 1.,
            shift: 1,
            input_scale: 1.,
            input_max: 1.,
            i:PhantomData::<I>,
            u:PhantomData::<U>
        })
    }
}
impl<U,P,I,C,B,D,const NI:usize,const NO:usize> Forward<HalfKP<NI>,Result<<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output,EvaluateError>>
    for QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransformEvaluation<U,C,B,NI,NO> + 'static,
          U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          I: Debug + Send + Sync,
          [(); NO * 2]: {
    #[inline]
    fn forward(&self, input:&HalfKP<NI>) -> Result<<D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output,EvaluateError> {
        self.device.forward_feature_transform(&self.bias,&self.units,input.into())
    }
}

impl<U,P,I,C,B,D,const NI:usize,const NO:usize> ForwardAll for QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>> + 'static,
          C: 'static,
          B: 'static,
          D: Device<U> + DeviceFeatureTransformEvaluation<U,C,B,NI,NO> + 'static,
          U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          I: Debug + Send + Sync + 'static,
          [(); NO * 2]: {
    type Input = I;
    type Output = <D as DeviceFeatureTransformEvaluation<U,C,B,NI,NO>>::Output;

    #[inline]
    fn forward_all(&self, input: Self::Input) -> Result<Self::Output, EvaluateError> {
        let input = self.parent.forward_all(input)?;

        Ok(self.forward(&input)?)
    }
}

impl<U,P,I,C,B,D,const NI:usize,const NO:usize> OutputTensorScalar for QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<U> + 'static {
    type Scalar = U;
}
impl<U,P,I,C,B,D,const NI:usize,const NO:usize> InputMax for QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<U> + 'static {
    type Scalar = f32;
    fn input_max(&self) -> Self::Scalar {
        self.input_max
    }
}
impl<U,P,I,C,B,D,const NI:usize,const NO:usize> InputScale for QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<U> + 'static {
    fn input_scale(&self) -> f32 {
        self.input_scale
    }
}
impl<U,P,I,C,B,D,const NI:usize,const NO:usize> OnStep for QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          P: ForwardAll<Input=I,Output=HalfKP<NI>> + OnStep,
          I: Debug + Send + Sync,
          D: Device<U> + 'static {
    fn on_step(&mut self, step: usize) -> Result<(), TrainingError> {
        self.parent.on_step(step)
    }

    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.parent.on_frequently_step(step,frequently_step)
    }
}
impl<T,U,P,I,C,B,D,const NI:usize,const NO:usize> Quantization<T,Linear> for QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>
    where T: LinearPersistence<f32>,
          U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          I: Debug + Send + Sync,
          D: Device<U> +
             DeviceQuantizedFeatureTransform<C,B,NI,NO> + 'static {
    fn quantization(&mut self, persistence: &mut T) -> Result<(), TrainingError> {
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

        let (scale,shift,input_scale,input_max,units,bias) = self.device.quantization(&units,&bias)?;

        self.scale = scale;
        self.shift = shift;
        self.input_scale = input_scale;
        self.input_max = input_max;
        self.units = units;
        self.bias = bias;

        Ok(())
    }
}
pub trait QuantizedFeatureTransformLayerInstantiation<U,P,I,C,BC,D,const NI:usize,const NO:usize>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          I: Debug + Send + Sync,
          D: Device<U>,
          [(); NO * 2]: {
    /// Create an instance of QuantizedFeatureTransformLayer
    /// # Arguments
    /// * `parent` - upper layer
    /// * `device` - Device object used for neural network computation
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`LayerInstantiationError`]
    fn instantiation(parent:P,device:&D) -> Result<QuantizedFeatureTransformLayer<U,P,I,C,BC,D,NI,NO>,LayerInstantiationError>;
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
impl<U,P,I,A,const NI:usize,const NO:usize> QuantizedFeatureTransformLayerInstantiation<U,P,I,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,NI,NO>
    for QuantizedFeatureTransformLayer<U,P,I,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,NI,NO>
    where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
          U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          I: Debug + Send + Sync,
          A: CudaAllocator,
          CudaPtr<i16,A>: WriteMemory<i16>,
          [(); NO * 2]: {
    fn instantiation(parent:P,device:&DeviceGpu<A>) -> Result<QuantizedFeatureTransformLayer<U,P,I,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,NI,NO>,LayerInstantiationError> {
        QuantizedFeatureTransformLayer::<_,_,_,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,DeviceGpu<A>,NI,NO>::new(parent, device)
    }
}

impl<const NI:usize,const NO:usize> QuantizedFeatureTransformLayerBuilder<NI,NO> {
    /// Create an instance of QuantizedFeatureTransformLayers
    /// # Arguments
    /// * `parent` - upper layer
    /// * `device` - Device object used for neural network computation
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`LayerInstantiationError`]
    pub fn build<U,C,B,P,D,I>(&self,parent: P, device:&D)
        -> Result<QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>,LayerInstantiationError>
        where P: ForwardAll<Input=I,Output=HalfKP<NI>>,
              U: Default + Clone + Copy + Debug + Send + Sync + 'static,
              I: Debug + Send + Sync + BatchDataType,
              D: Device<U> + 'static,
              <I as BatchDataType>::Type: Debug + BatchSize,
              QuantizedFeatureTransformLayer<U,P,I,C,B,D,NI,NO>: QuantizedFeatureTransformLayerInstantiation<U,P,I,C,B,D,NI,NO>,
              [(); NO * 2]: {
        Ok(QuantizedFeatureTransformLayer::<U,P,I,C,B,D,NI,NO>::instantiation(parent, device)?)
    }
}
