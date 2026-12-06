pub mod simd;

use std::fmt::Debug;
use std::simd::Simd;
#[cfg(feature = "cuda")]
use libc::{size_t};
use rayon::prelude::{ParallelIterator, IntoParallelRefIterator, IndexedParallelIterator};
use simdoperator::backend::common::{SignFloat};
use nncombinator::arr::{SerializedVec};
use nncombinator::mem::{AsRawSlice};
use nncombinator::arr::{Arr, Arr2};
#[cfg(feature = "cuda")]
use nncombinator::device::Device;
use nncombinator::device::{DeviceCpu};
#[cfg(feature = "cuda")]
use nncombinator::error::{TypeConvertError};
use nncombinator::error::{EvaluateError, SpecializationError, TrainingError};
use nncombinator::layer::{BatchDataType, BatchSize};
use crate::features::{HalfKP, HalfKPDiff, HalfKPListView, HalfKPView};
#[cfg(feature = "cuda")]
use nncombinator::cuda::kernel::device::{BackwardLinear, BackwardLinearArgs, BackwardLinearBatch, BackwardLinearBatchArgs, LinearGradientBatch, LinearGradientBatchArgs, ReduceLinearBatch, ReduceLinearBatchArgs};
#[cfg(feature = "cuda")]
use nncombinator::device::{DeviceAllocator, DeviceGpu};
#[cfg(feature = "cuda")]
use nncombinator::cuda::{CudaConstPtr, CudaTensor1dPtr, CudaTensor2dPtr, CudaVec, CudaVecView, Kernel, WriteMemory, MemoryMoveTo, CudaPtr, CudaTensor1dPtrView, AsCudaPtr, AsCudaMutPtr, CudaMutPtr, ReadMemory};
#[cfg(feature = "cuda")]
use nncombinator::cuda::allocator::CudaAllocator;
#[cfg(feature = "cuda")]
use nncombinator::quantization::Quantizable;
#[cfg(feature = "cuda")]
use crate::kernel::{TransformFeaturesForward, TransformFeaturesForwardArgs, TransformFeaturesForwardBatch, TransformFeaturesForwardBatchArgs, TransformFeaturesGradient, TransformFeaturesGradientArgs, TransformFeaturesGradientBatch, TransformFeaturesGradientBatchArgs, TransformFeaturesInputToBits, TransformFeaturesInputToBitsArgs};
#[cfg(feature = "cuda")]
use crate::kernel::{FeatureTransformQuantizingWeights, FeatureTransformQuantizingWeightsArgs, FeatureTransformOutputMaxEstimation, FeatureTransformOutputMaxEstimationArgs, FeatureTransformOutputMaxEstimationGroup, FeatureTransformOutputMaxEstimationRange, ReduceMax, ReduceMaxArgs};
#[cfg(feature = "cuda")]
use crate::kernel::{QuantizedTransformFeaturesForward, QuantizedTransformFeaturesForwardArgs, QuantizedTransformFeaturesForwardBatch, QuantizedTransformFeaturesForwardBatchArgs};
#[cfg(feature = "cuda")]
use crate::nn::{BANMEN_SIZE, MOCHIGOMA_END};
use crate::math::Bits;

pub trait DeviceFeatureTransform<U,T,B,const NI: usize,const NO: usize>: DeviceFeatureTransformEvaluation<U,T,B,NI,NO>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static, [(); NO*2]: {
    type BatchOutput: BatchSize + Debug + 'static;
    fn backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPView<'a,NI>,loss:&'a Self::Output) -> Result<T,TrainingError>;
    fn backward_feature_transform_bias_gradient<'a>(&self,loss:&'a Self::Output) -> Result<B,TrainingError>;
    fn batch_forward_feature_transform<'a>(&self,bias:&B,units:&T,input:HalfKPListView<'a,NI>,shift:usize) -> Result<Self::BatchOutput,TrainingError>;
    fn batch_backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPListView<'a,NI>,loss:&'a Self::BatchOutput) -> Result<T,TrainingError>;
    fn batch_feature_transform_bias_gradient<'a>(&self,loss:&'a Self::BatchOutput) -> Result<B,TrainingError>;
}

pub trait DeviceFeatureTransformEvaluation<U,T,B,const NI: usize,const NO: usize>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static, [(); NO*2]: {
    type Output: BatchDataType + Debug + 'static;
    fn forward_feature_transform<'a>(&self,bias:&B,units:&T,input:HalfKPView<'a,NI>,shift:usize) -> Result<Self::Output,EvaluateError>;
}
/// Forward evaluation of the feature transformation layer for partial (diff applied) propagation.
/// It returns the raw unscaled accumulation value so that a diff update can be added before the
/// quantized activation is formed, therefore it takes no shift argument and the scaling to int8
/// happens separately through [`DeviceFeatureTransformEvaluationScaling`].
pub trait DeviceFeatureTransformPartialEvaluation<U,T,B,const NI: usize,const NO: usize>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static, [(); NO*2]: {
    type Output: BatchDataType + Debug + 'static;
    fn forward_feature_transform<'a>(&self,bias:&B,units:&T,input:HalfKPView<'a,NI>) -> Result<Self::Output,EvaluateError>;
}
pub trait DeviceFeatureTransformEvaluationScaling<U,T,B,const NI:usize, const NO: usize>: DeviceFeatureTransformPartialEvaluation<U,T,B,NI,NO>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static, [(); NO*2]: {
    type ScaledOutput: BatchDataType + Debug + 'static;
    fn forward_feature_transform_scaling<'a>(&self,shift:usize,input: &<Self as DeviceFeatureTransformPartialEvaluation<U,T,B,NI,NO>>::Output) -> Result<Self::ScaledOutput,EvaluateError>;
}
pub trait DeviceDiffFeatureTransform<U,I,T,B,const NI: usize,const NO: usize>: DeviceFeatureTransformPartialEvaluation<U,T,B,NI,NO>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          [(); NO*2]: {
    fn forward_diff_feature_transform(&self, bias: &B, units: &T, input: &I, partial_input: &Self::Output) -> Result<Self::Output, EvaluateError>;
}

/// Quantizes the f32 master weights of a feature transformation layer on the device that owns them.
/// `T` and `B` are the master weight containers **as they are stored on that device**, so the GPU
/// implementation quantizes device tensors without any host round trip. [`Self::QUnits`] and
/// [`Self::QBias`] name the i16 storage its forward propagation reads: unlike a linear layer, the
/// HalfKP gather adds one contiguous NO-length row per active feature index, so the CPU keeps the
/// row major `Arr2<i16>` instead of nncombinator's canonical column major quantized layout.
pub trait DeviceQuantizedFeatureTransform<T,B,const NI: usize, const NO: usize> {
    type RealOutput: BatchDataType + Debug + 'static;
    /// i16 weight container read by forward_feature_transform on this device
    type QUnits;
    /// i16 bias container read by forward_feature_transform on this device
    type QBias;
    fn quantization(&self, units: &T, bias: &B)
        -> Result<(f32,usize,f32,f32,Self::QUnits,Self::QBias),SpecializationError>;
}
#[cfg(target_feature = "avx512f")]
pub const LANES_F32: usize = 16;

#[cfg(all(target_feature = "avx2", not(target_feature = "avx512f")))]
pub const LANES_F32: usize = 8;

#[cfg(all(target_arch = "aarch64", not(any(target_feature = "avx2", target_feature = "avx512f"))))]
pub const LANES_F32: usize = 4;

#[cfg(not(any(
    target_feature = "avx2",
    target_feature = "avx512f",
    target_arch = "aarch64"
)))]
pub const LANES_F32: usize = 4;

#[cfg(target_feature = "avx512f")]
pub const LANES_F64: usize = 8;

#[cfg(all(target_feature = "avx2", not(target_feature = "avx512f")))]
pub const LANES_F64: usize = 4;

#[cfg(all(target_arch = "aarch64", not(any(target_feature = "avx2", target_feature = "avx512f"))))]
pub const LANES_F64: usize = 2;

#[cfg(not(any(
    target_feature = "avx2",
    target_feature = "avx512f",
    target_arch = "aarch64"
)))]
pub const LANES_F64: usize = 2;

impl<const NI: usize,const NO:usize> DeviceFeatureTransformEvaluation<f32,Arr2<f32,NI,NO>,Arr<f32,NO>,NI,NO> for DeviceCpu
    where [(); NO*2]: {
    type Output = Arr<f32, { NO * 2 }>;
    #[inline]
    fn forward_feature_transform<'a>(&self, bias: &Arr<f32, NO>, units: &Arr2<f32, NI, NO>, input: HalfKPView<'a, NI>, _shift: usize)
                                     -> Result<Arr<f32, { NO * 2 }>, EvaluateError> {
        let mut result = [0.0; NO * 2];

        let (rs, ro) = result.split_at_mut(NO);

        let bias = bias.as_raw_slice();

        for (indexes, r) in input.iter().zip([rs, ro]) {
            for oi in (0..NO).take(NO / LANES_F32 * LANES_F32).step_by(LANES_F32) {
                let mut acc = Simd::<f32, LANES_F32>::splat(0.0);

                for index in indexes.iter() {
                    assert!(*index < NI, "{} >= {}", *index, NI);

                    let w = &units[*index];

                    let w_row = &w[oi..];
                    let wv = Simd::<f32, LANES_F32>::from_slice(&w_row[..LANES_F32]);

                    acc += wv;
                }

                let bias = &bias[oi..];

                acc += Simd::<f32, LANES_F32>::from_slice(&bias[..LANES_F32]);

                acc.copy_to_slice(&mut r[oi..(oi + LANES_F32)]);
            }

            if NO % LANES_F32 > 0 {
                let offset = NO / LANES_F32 * LANES_F32;

                for oi in offset..NO {
                    let mut acc = 0.;

                    for index in indexes.iter() {
                        assert!(*index < NI, "{} >= {}", *index, NI);

                        let w = &units[*index];

                        acc += w[oi];
                    }

                    r[oi] = acc + bias[oi];
                }
            }
        }

        Ok(Arr::from(result))
    }
}
// the f32 cpu path has no quantization grid: the partial evaluation simply forwards to the float
// forward with no shift, which keeps the unquantized diff layer implementation working unchanged
impl<const NI: usize,const NO:usize> DeviceFeatureTransformPartialEvaluation<f32,Arr2<f32,NI,NO>,Arr<f32,NO>,NI,NO> for DeviceCpu
    where DeviceCpu: DeviceFeatureTransformEvaluation<f32,Arr2<f32,NI,NO>,Arr<f32,NO>,NI,NO>,
          [(); NO*2]: {
    type Output = <DeviceCpu as DeviceFeatureTransformEvaluation<f32,Arr2<f32,NI,NO>,Arr<f32,NO>,NI,NO>>::Output;
    #[inline]
    fn forward_feature_transform<'a>(&self,bias:&Arr<f32,NO>,units:&Arr2<f32,NI,NO>,input:HalfKPView<'a,NI>)
                                     -> Result<Self::Output, EvaluateError> {
        DeviceFeatureTransformEvaluation::forward_feature_transform(self,bias,units,input,0)
    }
}
impl<const NI: usize,const NO:usize> DeviceFeatureTransform<f32,Arr2<f32,NI,NO>,Arr<f32,NO>,NI,NO> for DeviceCpu
    where [(); NO*2]: {
    type BatchOutput = SerializedVec<f32, Arr<f32,{NO*2}>>;

    #[inline]
    fn backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPView<'a,NI>,loss:&'a Arr<f32,{NO*2}>) -> Result<Arr2<f32,NI,NO>,TrainingError> {
        let mut acc = Arr2::<f32,NI,NO>::new();

        let (sl,ol) = loss.split_at(NO);

        let sl = <&[f32;NO]>::try_from(sl)?;
        let ol = <&[f32;NO]>::try_from(ol)?;

        let input = input.to_vec::<f32>();

        let (si,oi) = input.split_at(NI);

        for (input,loss) in [si,oi].into_iter().zip([sl,ol].into_iter()){
            for (&input,mut acc) in input.iter().zip(acc.iter_mut()) {
                for (&loss,acc) in loss.iter().zip(acc.iter_mut()) {
                    *acc += input * loss;
                }
            }
        }

        Ok(acc)
    }

    #[inline]
    fn backward_feature_transform_bias_gradient<'a>(&self,loss:&'a Arr<f32,{NO*2}>) -> Result<Arr<f32,NO>,TrainingError> {
        let mut acc = Arr::<f32,NO>::new();

        {
            let (sl,ol) = loss.as_raw_slice().split_at(NO);

            for (acc,s) in acc.iter_mut().zip(sl.iter()) {
                *acc += *s;
            }

            for (acc,o) in acc.iter_mut().zip(ol.iter()) {
                *acc += *o;
            }        
        }

        Ok(acc)
    }

    #[inline]
    fn batch_forward_feature_transform<'a>(&self,bias:&Arr<f32,NO>,units:&Arr2<f32,NI,NO>,input:HalfKPListView<'a,NI>,_shift:usize)
         -> Result<SerializedVec<f32,Arr<f32,{NO*2}>>,TrainingError> {
        
        Ok(<&'a Vec<HalfKP<NI>>>::from(input).par_iter().map(|input| {
            DeviceFeatureTransformEvaluation::forward_feature_transform(self, bias, units, input.into(), _shift)
        }).collect::<Result<Vec<_>,_>>()?.into())
    }

    #[inline]
    fn batch_backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPListView<'a,NI>,loss:&'a SerializedVec<f32,Arr<f32,{NO*2}>>)
        -> Result<Arr2<f32,NI,NO>,TrainingError> {

        <&'a Vec<HalfKP<NI>>>::from(input).par_iter().zip(loss.par_iter()).map(|(i,loss)| {
            let mut acc = Arr2::<f32,NI,NO>::new();

            let (sl,ol) = loss.split_at(NO);

            let sl = <&[f32;NO]>::try_from(sl)?;
            let ol = <&[f32;NO]>::try_from(ol)?;

            let input = i.to_vec::<f32>();

            let (si,oi) = input.split_at(NI);

            for (input,loss) in [si,oi].into_iter()
                .zip([sl,ol].into_iter()){
                for (&input,mut acc) in input.iter().zip(acc.iter_mut()) {
                    for (&loss,acc) in loss.iter().zip(acc.iter_mut()) {
                        *acc += input * loss;
                    }
                }
            }

            Ok(acc)
        }).reduce(|| Ok(Arr2::new()), | acc, g | {
            acc.and_then(| mut acc | g.and_then(|g| {
                for (mut acc, g) in acc.iter_mut().zip(g.iter()) {
                    for (acc, &g) in acc.iter_mut().zip(g.iter()) {
                        *acc += g;
                    }
                }

                Ok(acc)
            }))
        })
    }

    #[inline]
    fn batch_feature_transform_bias_gradient<'a>(&self,loss:&'a SerializedVec<f32,Arr<f32,{NO*2}>>) -> Result<Arr<f32,NO>,TrainingError> {
        let g = loss.par_iter().fold(|| Arr::<f32,{NO*2}>::new(), | mut acc, loss | {
            for (acc,&loss) in acc.iter_mut().zip(loss.iter()) {
                *acc += loss;
            }

            acc
        }).reduce(|| Arr::new(), | mut acc, g | {
            for (acc,&g) in acc.iter_mut().zip(g.iter()) {
                *acc += g;
            }

            acc
        });

        let mut acc = Arr::<f32,NO>::new();

        {
            let (sl,ol) = g.as_raw_slice().split_at(NO);

            for (acc,s) in acc.iter_mut().zip(sl.iter()) {
                *acc += *s;
            }

            for (acc,o) in acc.iter_mut().zip(ol.iter()) {
                *acc += *o;
            }        
        }

        Ok(acc)
    }
}
#[cfg(feature = "cuda")]
impl<A,const NI: usize,const NO:usize> DeviceFeatureTransformEvaluation<f32,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,NI,NO> for DeviceGpu<A>
    where A: CudaAllocator + Clone,
          DeviceGpu<A>: Device<f32>,
          CudaPtr<usize,A>: WriteMemory<usize>,
          CudaPtr<u8,A>: WriteMemory<u8>,
          CudaVec<f32,CudaTensor1dPtr<f32,A,NO>,A>: AsCudaMutPtr<Pointee=f32,Allocator=A>,
          CudaVec<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>: ReadMemory<f32>,
          CudaTensor1dPtr<f32,A,NO>: ReadMemory<f32>,
          CudaTensor2dPtr<f32,A,NI,NO>: ReadMemory<f32>,
          for<'a> CudaPtr<f32,A>: WriteMemory<f32> + MemoryMoveTo<f32,CudaMutPtr<'a,f32,A>>,
          for<'a> CudaTensor1dPtrView<'a,f32,{NO*2}>: From<&'a CudaTensor1dPtr<f32,A,{NO*2}>>,
          for<'a> CudaVecView<'a,f32,CudaTensor1dPtrView<'a,f32,NI>>: TryFrom<&'a CudaVec<f32,CudaTensor1dPtr<f32,A,NI>,A>,Error=TypeConvertError>,
          for<'a> CudaVecView<'a,f32,CudaTensor1dPtrView<'a,f32,NO>>: TryFrom<&'a CudaVec<f32,CudaTensor1dPtr<f32,A,NO>,A>,Error=TypeConvertError>,
          for<'a> CudaVecView<'a,f32,CudaTensor1dPtrView<'a,f32,{NO*2}>>: TryFrom<&'a CudaVec<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>,Error=TypeConvertError>,
          for<'a> TransformFeaturesForward::<'a,f32,A,NI,NO>: Kernel<Args=TransformFeaturesForwardArgs<'a,f32,A,NI,NO>>,
          for<'a> TransformFeaturesGradient::<'a,f32,A,NI,NO>: Kernel<Args=TransformFeaturesGradientArgs<'a,f32,A,NI,NO>>,
          for<'a> BackwardLinear::<'a,f32,A,NI,NO>: Kernel<Args=BackwardLinearArgs<'a,f32,A,NI,NO>>,
          for<'a> LinearGradientBatch::<'a,f32,A,NI,NO>: Kernel<Args=LinearGradientBatchArgs<'a,f32,A,NI,NO>>,
          for<'a> TransformFeaturesForwardBatch::<'a,f32,A,NI,NO>: Kernel<Args=TransformFeaturesForwardBatchArgs<'a,f32,A,NI,NO>>,
          for<'a> TransformFeaturesGradientBatch::<'a,f32,A,NI,NO>: Kernel<Args=TransformFeaturesGradientBatchArgs<'a,f32,A,NI,NO>>,
          for<'a> BackwardLinearBatch::<'a,f32,A,NI,NO>: Kernel<Args=BackwardLinearBatchArgs<'a,f32,A,NI,NO>>,
          for<'a> ReduceLinearBatch::<'a,f32,A,NO>: Kernel<Args=ReduceLinearBatchArgs<'a,f32,A,NO>>, [(); NO*2]: {
    type Output = CudaTensor1dPtr<f32,A,{NO*2}>;
    #[inline]
    fn forward_feature_transform<'a>(&self,bias:&CudaTensor1dPtr<f32,A,NO>,units:&CudaTensor2dPtr<f32,A,NI,NO>,input:HalfKPView<'a,NI>,_shift:usize)
                                     -> Result<CudaTensor1dPtr<f32,A,{NO*2}>,EvaluateError> {
        let (indexes,boundaries):(Vec<size_t>,Vec<size_t>) = (&input).into();

        let mut indexes_ptr = CudaPtr::new(indexes.len(),self.get_allocator())?;
        let mut boundaries_ptr = CudaPtr::new(3,self.get_allocator())?;

        indexes_ptr.memcpy(indexes.as_ptr(),indexes.len())?;
        boundaries_ptr.memcpy(boundaries.as_ptr(),3)?;

        let output = CudaTensor1dPtr::<f32,A,{NO*2}>::new(self.get_allocator())?;

        let mut args = TransformFeaturesForwardArgs::new(
            indexes_ptr,
            boundaries_ptr,
            CudaConstPtr::new(units),
            CudaConstPtr::new(bias),
            output);

        let mut kernel = TransformFeaturesForward::<f32,A,NI,NO>::new();

        kernel.launch(&mut args)?;

        Ok(args.output)
    }
}
#[cfg(feature = "cuda")]
impl<A,const NI: usize,const NO:usize> DeviceFeatureTransform<f32,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,NI,NO> for DeviceGpu<A>
    where A: CudaAllocator + Clone,
          DeviceGpu<A>: Device<f32>,
          CudaPtr<usize,A>: WriteMemory<usize>,
          CudaPtr<u8,A>: WriteMemory<u8>,
          CudaVec<f32,CudaTensor1dPtr<f32,A,NO>,A>: AsCudaMutPtr<Pointee=f32,Allocator=A>,
          CudaVec<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>: ReadMemory<f32>,
          CudaTensor1dPtr<f32,A,NO>: ReadMemory<f32>,
          CudaTensor2dPtr<f32,A,NI,NO>: ReadMemory<f32>,
          for<'a> CudaPtr<f32,A>: WriteMemory<f32> + MemoryMoveTo<f32,CudaMutPtr<'a,f32,A>>,
          for<'a> CudaTensor1dPtrView<'a,f32,{NO*2}>: From<&'a CudaTensor1dPtr<f32,A,{NO*2}>>,
          for<'a> CudaVecView<'a,f32,CudaTensor1dPtrView<'a,f32,NI>>: TryFrom<&'a CudaVec<f32,CudaTensor1dPtr<f32,A,NI>,A>,Error=TypeConvertError>,
          for<'a> CudaVecView<'a,f32,CudaTensor1dPtrView<'a,f32,NO>>: TryFrom<&'a CudaVec<f32,CudaTensor1dPtr<f32,A,NO>,A>,Error=TypeConvertError>,
          for<'a> CudaVecView<'a,f32,CudaTensor1dPtrView<'a,f32,{NO*2}>>: TryFrom<&'a CudaVec<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>,Error=TypeConvertError>,
          for<'a> TransformFeaturesForward::<'a,f32,A,NI,NO>: Kernel<Args=TransformFeaturesForwardArgs<'a,f32,A,NI,NO>>,
          for<'a> TransformFeaturesGradient::<'a,f32,A,NI,NO>: Kernel<Args=TransformFeaturesGradientArgs<'a,f32,A,NI,NO>>,
          for<'a> BackwardLinear::<'a,f32,A,NI,NO>: Kernel<Args=BackwardLinearArgs<'a,f32,A,NI,NO>>,
          for<'a> LinearGradientBatch::<'a,f32,A,NI,NO>: Kernel<Args=LinearGradientBatchArgs<'a,f32,A,NI,NO>>,
          for<'a> TransformFeaturesForwardBatch::<'a,f32,A,NI,NO>: Kernel<Args=TransformFeaturesForwardBatchArgs<'a,f32,A,NI,NO>>,
          for<'a> TransformFeaturesGradientBatch::<'a,f32,A,NI,NO>: Kernel<Args=TransformFeaturesGradientBatchArgs<'a,f32,A,NI,NO>>,
          for<'a> BackwardLinearBatch::<'a,f32,A,NI,NO>: Kernel<Args=BackwardLinearBatchArgs<'a,f32,A,NI,NO>>,
          for<'a> ReduceLinearBatch::<'a,f32,A,NO>: Kernel<Args=ReduceLinearBatchArgs<'a,f32,A,NO>>, [(); NO*2]: {
    type BatchOutput = CudaVec<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>;
    #[inline]
    fn backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPView<'a,NI>,loss:&'a CudaTensor1dPtr<f32,A,{NO*2}>)
        -> Result<CudaTensor2dPtr<f32,A,NI,NO>,TrainingError> {
        let (indexes,_):(Vec<size_t>,Vec<size_t>) = (&input).into();

        let loss = CudaTensor1dPtrView::<f32,{NO*2}>::from(loss);

        let input = indexes.iter().fold(vec![0u8; (NI + 7) / 8], | mut acc, &i | {
            let chunk_index = i / 8;
            let bit_index = i - chunk_index * 8;

            acc[chunk_index] |= 1 << bit_index;
            acc
        });

        let mut input_ptr = CudaPtr::new((NI + 7) / 8 * 2,self.get_allocator())?;
        let output = CudaTensor2dPtr::<f32,A,NI,NO>::new(self.get_allocator())?;

        input_ptr.memcpy(input.as_ptr(),input.len())?;

        let mut args = TransformFeaturesGradientArgs::new(
            CudaConstPtr::new(&loss),
            input_ptr,
            output);

        let mut kernel = TransformFeaturesGradient::<f32,A,NI,NO>::new();

        kernel.launch(&mut args)?;

        Ok(args.output)
    }

    #[inline]
    fn backward_feature_transform_bias_gradient<'a>(&self,loss:&'a CudaTensor1dPtr<f32,A,{NO*2}>) -> Result<CudaTensor1dPtr<f32,A,NO>,TrainingError> {
        let mut loss_ptr = CudaVec::<f32,CudaTensor1dPtr<f32,A,NO>,A>::new(2,self.get_allocator())?;
        loss.as_cuda_ptr().memcpy_to(&mut loss_ptr.as_cuda_mut_ptr(),NO*2)?;

        let output_ptr = CudaTensor1dPtr::<f32,A,NO>::new(self.get_allocator())?;

        let loss_ptr = (&loss_ptr).try_into()?;

        let mut args = ReduceLinearBatchArgs::new(&loss_ptr,output_ptr,NO,2);

        let mut kernel = ReduceLinearBatch::<f32,A,NO>::new();

        kernel.launch(&mut args)?;

        Ok(args.output)
    }


    #[inline]
    fn batch_forward_feature_transform<'a>(&self,bias:&CudaTensor1dPtr<f32,A,NO>,units:&CudaTensor2dPtr<f32,A,NI,NO>,
                                            input:HalfKPListView<'a,NI>,_shift:usize)
         -> Result<CudaVec<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>,TrainingError> {
        let (indexes,boundaries):(Vec<size_t>,Vec<size_t>) = (&input).into();

        let len = input.size();

        let mut indexes_ptr = CudaPtr::new(indexes.len(),self.get_allocator())?;
        let mut boundaries_ptr = CudaPtr::new(boundaries.len(),self.get_allocator())?;

        indexes_ptr.memcpy(indexes.as_ptr(),indexes.len())?;
        boundaries_ptr.memcpy(boundaries.as_ptr(), boundaries.len())?;

        let output = CudaVec::<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>::new(len,self.get_allocator())?;

        let mut args = TransformFeaturesForwardBatchArgs::new(
            indexes_ptr,
            boundaries_ptr,
            CudaConstPtr::new(units),
            CudaConstPtr::new(bias),
            output,
            len);

        let mut kernel = TransformFeaturesForwardBatch::<f32,A,NI,NO>::new();

        kernel.launch(&mut args)?;

        Ok(args.output)
    }

    #[inline]
    fn batch_backward_feature_transform_weight_gradient<'a>(&self,input:HalfKPListView<'a,NI>,loss:&'a CudaVec<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>)
        -> Result<CudaTensor2dPtr<f32,A,NI,NO>,TrainingError> {
        let len = input.size();

        let (indexes,boundaries):(Vec<size_t>,Vec<size_t>) = (&input).into();

        let mut indexes_ptr = CudaPtr::new(indexes.len(),self.get_allocator())?;
        let mut boundaries_ptr = CudaPtr::new(boundaries.len(),self.get_allocator())?;

        indexes_ptr.memcpy(indexes.as_ptr(),indexes.len())?;
        boundaries_ptr.memcpy(boundaries.as_ptr(), boundaries.len())?;

        let bits = CudaPtr::<u8,A>::with_initializer((NI + 7) / 8 * len * 2, self.get_allocator(), || 0)?;

        let mut args = TransformFeaturesInputToBitsArgs::<A,NI>::new(indexes_ptr,boundaries_ptr,bits,len);

        let mut kernel = TransformFeaturesInputToBits::<A,NI>::new();

        kernel.launch(&mut args)?;

        let input_ptr = args.bits;
        let loss = CudaVecView::<f32,CudaTensor1dPtrView<f32,{NO*2}>>::try_from(loss)?;

        let output = CudaTensor2dPtr::<f32,A,NI,NO>::new(self.get_allocator())?;

        let mut args = TransformFeaturesGradientBatchArgs::new(
            CudaConstPtr::new(&loss),
            input_ptr,
            output,
            len);

        let mut kernel = TransformFeaturesGradientBatch::<f32,A,NI,NO>::new();

        kernel.launch(&mut args)?;

        Ok(args.output)
    }

    #[inline]
    fn batch_feature_transform_bias_gradient<'a>(&self,loss:&'a CudaVec<f32,CudaTensor1dPtr<f32,A,{NO*2}>,A>) -> Result<CudaTensor1dPtr<f32,A,NO>,TrainingError> {
        let len = loss.size();

        let mut loss_ptr = CudaVec::<f32,CudaTensor1dPtr<f32,A,NO>,A>::new(len * 2,self.get_allocator())?;
        loss.memcpy_to(&mut loss_ptr,len * 2 * NO)?;

        let output_ptr = CudaTensor1dPtr::<f32,A,NO>::new(self.get_allocator())?;

        let loss_ptr = (&loss_ptr).try_into()?;

        let mut args = ReduceLinearBatchArgs::new(&loss_ptr,output_ptr,NO,2 * len);

        let mut kernel = ReduceLinearBatch::<f32,A,NO>::new();

        kernel.launch(&mut args)?;

        Ok(args.output)
    }
}
/// The shared memory budget of the estimation kernel: the sum of top_k over all groups must not exceed this.
/// It mirrors `FT_ESTIMATION_MAX_TOP_K_TOTAL` in src/kernel.cu, so both values have to be kept in sync.
#[cfg(feature = "cuda")]
const FT_ESTIMATION_MAX_TOP_K_TOTAL: usize = 40;
/// Build the exclusive group table of the HalfKP top-k bound used to estimate raw_next_input_max.
/// The ranges and k limits mirror the quantization loops in src/device/simd.rs verbatim:
/// promoted pieces share the Kin rows, and every board range spans one piece kind over all 81 squares.
#[cfg(feature = "cuda")]
fn feature_transform_output_max_estimation_groups() -> [FeatureTransformOutputMaxEstimationGroup; 7] {
    use crate::nn::{InputCreator, OPPONENT_INDEX_MAP, PIECE_END, SELF_INDEX_MAP};
    use usiagent::shogi::{KomaKind, MochigomaKind, Teban};

    let banmen = |teban:Teban,koma:KomaKind| FeatureTransformOutputMaxEstimationRange {
        start: InputCreator::input_index_of_banmen(teban,koma,0,0).unwrap() as u32,
        len: BANMEN_SIZE as u32
    };

    let mochigoma = |map:&[usize;7],kind:MochigomaKind,len:u32| FeatureTransformOutputMaxEstimationRange {
        start: (PIECE_END + map[kind as usize]) as u32,
        len: len
    };

    let group = |ranges:&[FeatureTransformOutputMaxEstimationRange],top_k:u32| {
        assert!(ranges.len() <= 6,"an estimation group holds at most 6 ranges, got {}",ranges.len());

        let mut g = FeatureTransformOutputMaxEstimationGroup::default();

        g.num_ranges = ranges.len() as u32;
        g.top_k = top_k;

        for (r,dst) in ranges.iter().zip(g.ranges.iter_mut()) {
            *dst = *r;
        }

        g
    };

    let groups = [
        group(&[banmen(Teban::Sente,KomaKind::SFu),banmen(Teban::Sente,KomaKind::SKin),
                banmen(Teban::Gote,KomaKind::GFu),banmen(Teban::Gote,KomaKind::GKin),
                mochigoma(&SELF_INDEX_MAP,MochigomaKind::Fu,18),mochigoma(&OPPONENT_INDEX_MAP,MochigomaKind::Fu,18)],18),

        group(&[banmen(Teban::Sente,KomaKind::SKyou),banmen(Teban::Sente,KomaKind::SKin),
                banmen(Teban::Gote,KomaKind::GKyou),banmen(Teban::Gote,KomaKind::GKin),
                mochigoma(&SELF_INDEX_MAP,MochigomaKind::Kyou,4),mochigoma(&OPPONENT_INDEX_MAP,MochigomaKind::Kyou,4)],4),

        group(&[banmen(Teban::Sente,KomaKind::SKei),banmen(Teban::Sente,KomaKind::SKin),
                banmen(Teban::Gote,KomaKind::GKei),banmen(Teban::Gote,KomaKind::GKin),
                mochigoma(&SELF_INDEX_MAP,MochigomaKind::Kei,4),mochigoma(&OPPONENT_INDEX_MAP,MochigomaKind::Kei,4)],4),

        group(&[banmen(Teban::Sente,KomaKind::SGin),banmen(Teban::Sente,KomaKind::SKin),
                banmen(Teban::Gote,KomaKind::GGin),banmen(Teban::Gote,KomaKind::GKin),
                mochigoma(&SELF_INDEX_MAP,MochigomaKind::Gin,4),mochigoma(&OPPONENT_INDEX_MAP,MochigomaKind::Gin,4)],4),

        group(&[banmen(Teban::Sente,KomaKind::SKin),banmen(Teban::Gote,KomaKind::GKin),
                mochigoma(&SELF_INDEX_MAP,MochigomaKind::Kin,4),mochigoma(&OPPONENT_INDEX_MAP,MochigomaKind::Kin,4)],4),

        group(&[banmen(Teban::Sente,KomaKind::SKaku),banmen(Teban::Sente,KomaKind::SKakuN),
                banmen(Teban::Gote,KomaKind::GKaku),banmen(Teban::Gote,KomaKind::GKakuN),
                mochigoma(&SELF_INDEX_MAP,MochigomaKind::Kaku,2),mochigoma(&OPPONENT_INDEX_MAP,MochigomaKind::Kaku,2)],2),

        group(&[banmen(Teban::Sente,KomaKind::SHisha),banmen(Teban::Sente,KomaKind::SHishaN),
                banmen(Teban::Gote,KomaKind::GHisha),banmen(Teban::Gote,KomaKind::GHishaN),
                mochigoma(&SELF_INDEX_MAP,MochigomaKind::Hisha,2),mochigoma(&OPPONENT_INDEX_MAP,MochigomaKind::Hisha,2)],2)
    ];

    // the estimation kernel keeps every group's top-k list in one shared memory buffer sized
    // FT_ESTIMATION_MAX_TOP_K_TOTAL slots, so the sum of all k limits has to fit into it
    assert!(groups.iter().map(|g| g.top_k as usize).sum::<usize>() <= FT_ESTIMATION_MAX_TOP_K_TOTAL,
            "the sum of the top-k limits must not exceed {} shared memory slots",FT_ESTIMATION_MAX_TOP_K_TOTAL);

    groups
}
#[cfg(feature = "cuda")]
impl<A,const NI: usize, const NO: usize> DeviceQuantizedFeatureTransform<CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,NI,NO> for DeviceGpu<A>
    where A: CudaAllocator + Clone + 'static,
          CudaPtr<f32,A>: ReadMemory<f32> + WriteMemory<f32>,
          CudaPtr<FeatureTransformOutputMaxEstimationGroup,A>: WriteMemory<FeatureTransformOutputMaxEstimationGroup>,
          for<'a> FeatureTransformQuantizingWeights::<'a,A,NI,NO>: Kernel<Args=FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO>>,
          for<'a> FeatureTransformOutputMaxEstimation::<'a,A,NI,NO>: Kernel<Args=FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO>>,
          for<'a> ReduceMax::<'a,A>: Kernel<Args=ReduceMaxArgs<'a,A>>,
          [(); NO*2]: {
    type RealOutput = Arr<f32,{NO*2}>;
    // the quantized copies keep the device tensor container and the row major layout of the master
    // weights, which is exactly what forward_transform_features_batch_short gathers
    type QUnits = <CudaTensor2dPtr<f32,A,NI,NO> as Quantizable<i16>>::Quantized;
    type QBias = <CudaTensor1dPtr<f32,A,NO> as Quantizable<i16>>::Quantized;

    fn quantization(&self, units: &CudaTensor2dPtr<f32,A,NI,NO>, bias: &CudaTensor1dPtr<f32,A,NO>)
        -> Result<(f32,usize,f32,f32,Self::QUnits,Self::QBias),SpecializationError> {
        // the master weights already live in device memory, so they are read straight from the device
        // tensors and no host transfer is needed at all
        let mut quantizing_args = FeatureTransformQuantizingWeightsArgs::new(units,bias,
                                                                             CudaTensor2dPtr::<i16,A,NI,NO>::new(self.get_allocator())?,
                                                                             CudaTensor1dPtr::<i16,A,NO>::new(self.get_allocator())?,
                                                                             simd::SCALE);

        {
            let mut kernel = FeatureTransformQuantizingWeights::<A,NI,NO>::new();

            kernel.launch(&mut quantizing_args)?;
        }

        assert_eq!(NO % 32,0,"the output size must be a multiple of the warp size to estimate the maximum output with one warp per column set");

        let groups = feature_transform_output_max_estimation_groups();

        let mut d_groups = CudaPtr::<FeatureTransformOutputMaxEstimationGroup,A>::new(groups.len(),self.get_allocator())?;

        d_groups.memcpy(groups.as_ptr(),groups.len())?;

        // one entry per block of FeatureTransformOutputMaxEstimation, small enough for the single block ReduceMax kernel
        let stats_len = NO / 32 * BANMEN_SIZE;

        let block_stats = CudaPtr::<f32,A>::new(stats_len,self.get_allocator())?;

        let mut estimation_args = FeatureTransformOutputMaxEstimationArgs::new(&quantizing_args.qunits,&quantizing_args.qbias,
                                                                               &d_groups,block_stats,groups.len(),NO,MOCHIGOMA_END,BANMEN_SIZE);

        {
            let mut kernel = FeatureTransformOutputMaxEstimation::<A,NI,NO>::new();

            kernel.launch(&mut estimation_args)?;
        }

        let stats = CudaPtr::<f32,A>::new(1,self.get_allocator())?;

        let mut reduce_args = ReduceMaxArgs::new(&estimation_args.block_stats,stats,stats_len);

        {
            let mut kernel = ReduceMax::new();

            kernel.launch(&mut reduce_args)?;
        }

        // the CPU reference starts from 0.0, so a degenerate all-negative estimation clamps to 0 just like there
        let raw_next_input_max = reduce_args.output.read_to_vec()?[0].max(0.);

        drop(reduce_args);
        drop(estimation_args);

        let shift = (raw_next_input_max / i8::MAX as f32).max(1.0).log2().ceil() as usize;
        let next_input_max = raw_next_input_max / (1 << shift) as f32;
        let scale = simd::SCALE / (1 << shift) as f32;

        Ok((1. / scale,shift,scale,next_input_max,quantizing_args.qunits,quantizing_args.qbias))
    }
}
#[cfg(feature = "cuda")]
impl<A,const NI: usize,const NO:usize> DeviceFeatureTransformEvaluation<i8,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,NI,NO> for DeviceGpu<A>
    where A: CudaAllocator + Clone,
          CudaPtr<size_t,A>: WriteMemory<size_t>,
          [(); NO*2]: {
    type Output = CudaTensor1dPtr<i8,A,{NO*2}>;
    // quantized forward of the feature transformation layer. the accumulation is done in exact
    // int32 arithmetic like the CPU reference (src/device/simd.rs), then saturating right-shifted
    // by shift and demoted to int8 inside the kernel, so the result matches the scaled CPU value
    // bit for bit while staying on the quantized grid for the next layer.
    // backpropagation stays on the f32 master weight kernels, so no gradient path is used here
    #[inline]
    fn forward_feature_transform<'a>(&self,bias:&CudaTensor1dPtr<i16,A,NO>,units:&CudaTensor2dPtr<i16,A,NI,NO>,input:HalfKPView<'a,NI>,shift:usize)
                                     -> Result<CudaTensor1dPtr<i8,A,{NO*2}>,EvaluateError> {
        let (indexes,boundaries):(Vec<size_t>,Vec<size_t>) = (&input).into();

        let mut indexes_ptr = CudaPtr::new(indexes.len(),self.get_allocator())?;
        let mut boundaries_ptr = CudaPtr::new(3,self.get_allocator())?;

        indexes_ptr.memcpy(indexes.as_ptr(),indexes.len())?;
        boundaries_ptr.memcpy(boundaries.as_ptr(),3)?;

        let output = CudaTensor1dPtr::<i8,A,{NO*2}>::new(self.get_allocator())?;

        let mut args = QuantizedTransformFeaturesForwardArgs::new(
            indexes_ptr,
            boundaries_ptr,
            CudaConstPtr::new(units),
            CudaConstPtr::new(bias),
            output,
            shift);

        let mut kernel = QuantizedTransformFeaturesForward::<A,NI,NO>::new();

        kernel.launch(&mut args)?;

        Ok(args.output)
    }
}
#[cfg(feature = "cuda")]
impl<A,const NI: usize,const NO:usize> DeviceFeatureTransform<i8,CudaTensor2dPtr<i16,A,NI,NO>,CudaTensor1dPtr<i16,A,NO>,NI,NO> for DeviceGpu<A>
    where A: CudaAllocator + Clone,
          CudaPtr<size_t,A>: WriteMemory<size_t>,
          [(); NO*2]: {
    type BatchOutput = CudaVec<i8,CudaTensor1dPtr<i8,A,{NO*2}>,A>;

    // the quantized weights are not differentiable: training backpropagates through the f32 master
    // weights with the float kernels, so these paths must never be reached during learning
    #[inline]
    fn backward_feature_transform_weight_gradient<'a>(&self,_input:HalfKPView<'a,NI>,_loss:&'a Self::Output) -> Result<CudaTensor2dPtr<i16,A,NI,NO>,TrainingError> {
        unimplemented!("the quantized feature transformation layer backpropagates through its f32 master weights")
    }

    #[inline]
    fn backward_feature_transform_bias_gradient<'a>(&self,_loss:&'a Self::Output) -> Result<CudaTensor1dPtr<i16,A,NO>,TrainingError> {
        unimplemented!("the quantized feature transformation layer backpropagates through its f32 master weights")
    }

    #[inline]
    fn batch_forward_feature_transform<'a>(&self,bias:&CudaTensor1dPtr<i16,A,NO>,units:&CudaTensor2dPtr<i16,A,NI,NO>,
                                            input:HalfKPListView<'a,NI>,shift:usize)
         -> Result<CudaVec<i8,CudaTensor1dPtr<i8,A,{NO*2}>,A>,TrainingError> {
        let (indexes,boundaries):(Vec<size_t>,Vec<size_t>) = (&input).into();

        let len = input.size();

        let mut indexes_ptr = CudaPtr::new(indexes.len(),self.get_allocator())?;
        let mut boundaries_ptr = CudaPtr::new(boundaries.len(),self.get_allocator())?;

        indexes_ptr.memcpy(indexes.as_ptr(),indexes.len())?;
        boundaries_ptr.memcpy(boundaries.as_ptr(), boundaries.len())?;

        let output = CudaVec::<i8,CudaTensor1dPtr<i8,A,{NO*2}>,A>::new(len,self.get_allocator())?;

        let mut args = QuantizedTransformFeaturesForwardBatchArgs::new(
            indexes_ptr,
            boundaries_ptr,
            CudaConstPtr::new(units),
            CudaConstPtr::new(bias),
            output,
            len,
            shift);

        let mut kernel = QuantizedTransformFeaturesForwardBatch::<A,NI,NO>::new();

        kernel.launch(&mut args)?;

        Ok(args.output)
    }

    #[inline]
    fn batch_backward_feature_transform_weight_gradient<'a>(&self,_input:HalfKPListView<'a,NI>,_loss:&'a Self::BatchOutput) -> Result<CudaTensor2dPtr<i16,A,NI,NO>,TrainingError> {
        unimplemented!("the quantized feature transformation layer backpropagates through its f32 master weights")
    }

    #[inline]
    fn batch_feature_transform_bias_gradient<'a>(&self,_loss:&'a Self::BatchOutput) -> Result<CudaTensor1dPtr<i16,A,NO>,TrainingError> {
        unimplemented!("the quantized feature transformation layer backpropagates through its f32 master weights")
    }
}
impl<const NI: usize,const NO: usize> DeviceDiffFeatureTransform<f32,HalfKPDiff<SignFloat<f32>>,Arr2<f32,NI,NO>,Arr<f32,NO>,NI,NO> for DeviceCpu
    where DeviceCpu: DeviceFeatureTransform<f32,Arr2<f32,NI,NO>,Arr<f32,NO>,NI,NO,Output=Arr<f32,{NO*2}>>,
          [(); NO*2]: {
    fn forward_diff_feature_transform(&self, _: &Arr<f32,NO>, units: &Arr2<f32,NI,NO>,
                                      input: &HalfKPDiff<SignFloat<f32>>, partial_input:&Arr<f32,{NO*2}>)
        -> Result<Self::Output, EvaluateError> {
        let mut result = [0.0;NO*2];

        let (rs,ro) = result.split_at_mut(NO);
        let (pos,poo) = partial_input.split_at(NO);

        for ((indexes,r),po) in input.iter().zip([rs,ro]).zip([pos,poo]) {
            let mut oi = 0;

            assert_eq!(po.len(),NO,"po.len() != NO, po.len() = {}",po.len());

            while oi + LANES_F32 <= NO {
                let mut acc = Simd::<f32,LANES_F32>::from_slice(&po[oi..(oi + LANES_F32)]);

                for &(index,sign) in indexes.iter() {
                    let sign = Simd::<u32,LANES_F32>::splat(sign.mask());
                    assert!(index < NI,"{} >= {}",index,NI);

                    let w = &units[index];

                    let w_row = &w[oi..];
                    let wv = Simd::<f32,LANES_F32>::from_slice(&w_row[..LANES_F32]).to_bits() * sign;

                    acc += Simd::<f32,LANES_F32>::from_bits(wv);
                }

                acc.copy_to_slice(&mut r[oi..(oi + LANES_F32)]);

                oi += LANES_F32;
            }

            if NO % LANES_F32 > 0 {
                let offset = NO / LANES_F32 * LANES_F32;

                for oi in offset..NO {
                    let mut acc = po[oi];

                    for &(index,sign) in indexes.iter() {
                        assert!(index < NI,"{} >= {}",index,NI);

                        let w = &units[index];

                        acc += f32::from_bits(w[oi].to_bits() ^ sign.mask());
                    }

                    r[oi] = acc;
                }
            }
        }

        Ok(Arr::from(result))
    }
}
