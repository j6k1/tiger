use std::ffi::c_void;
use std::fmt::Debug;
use std::marker::PhantomData;
use std::mem;
use cuda_runtime_sys::dim3;
use libc::{c_uint, size_t};
use nncombinator::cuda::{AsKernelPtr, CudaConstPtr, CudaPtr, CudaTensor1dPtr, CudaTensor1dPtrView, CudaTensor2dPtr, CudaVec, CudaVecView, DataTypeInfo, Kernel, KernelArgs, KernelLaunchConfig};
use nncombinator::cuda::allocator::CudaAllocator;
use nncombinator::ope::UnitValue;

extern "C" {
    fn forward_transform_features_batch_float(indexes: *const size_t, boundaries: *const size_t,
                                        units: *const f32, bias: *const f32, output: *mut f32,
                                        output_len: size_t, batch_size: size_t);
    fn transform_features_gradient_batch_float(loss: *const f32,indexes: *const size_t,
                                               boundaries: *const size_t,
                                               output: *mut f32,
                                               input_len: size_t,
                                               output_len: size_t,
                                               batch_size: size_t);
    fn transform_features_input_to_bits(indexes: *const size_t,
                                        boundaries: *const size_t,
                                        bits: *mut u8,
                                        input_len: size_t,
                                        batch_size: size_t);
    fn bi_mix_accumulator_float(input: *const f32,
                                output: *mut f32,
                                input_len: size_t,
                                batch_size: size_t);
    fn feature_transform_quantizing_weights_float(units: *const f32,
                                                  bias: *const f32,
                                                  qunits: *mut i16,
                                                  qbias: *mut i16,
                                                  units_len: size_t,
                                                  bias_len: size_t,
                                                  scale: f32);
    fn feature_transform_max_output_float(qunits: *const i16,
                                          qbias: *const i16,
                                          groups: *const FeatureTransformOutputMaxEstimationGroup,
                                          block_stats: *mut f32,
                                          num_groups: size_t,
                                          no: size_t,
                                          chunk_stride: size_t);
    fn reduce_max_float(input: *const f32,len: size_t,output: *mut f32);
    fn forward_transform_features_batch_short(indexes: *const size_t, boundaries: *const size_t,
                                             units: *const i16, bias: *const i16, output: *mut i8,
                                             output_len: size_t, batch_size: size_t, shift: size_t);
}
/// A contiguous [start, start + len) range of feature rows inside one king square chunk of the HalfKP layout.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct FeatureTransformOutputMaxEstimationRange {
    pub start:u32,
    pub len:u32
}
/// One exclusive HalfKP group used to estimate the maximum output of the feature transformation layer.
/// The layout must match `ft_estimation_group` in src/kernel.cu.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct FeatureTransformOutputMaxEstimationGroup {
    pub ranges:[FeatureTransformOutputMaxEstimationRange; 6],
    pub num_ranges:u32,
    pub top_k:u32
}
/// Defines the list that is passed to the cuda kernel function as arguments for quantizing
/// the weights and bias of the feature transformation layer from f32 to i16.
pub struct FeatureTransformQuantizingWeightsArgs<'a,A,const NI:usize,const NO:usize>
    where A: CudaAllocator + 'static {
    units: CudaConstPtr<'a,CudaTensor2dPtr<f32,A,NI,NO>>,
    bias: CudaConstPtr<'a,CudaTensor1dPtr<f32,A,NO>>,
    pub qunits: CudaTensor2dPtr<i16,A,NI,NO>,
    pub qbias: CudaTensor1dPtr<i16,A,NO>,
    units_len: usize,
    bias_len: usize,
    scale: f32
}
/// Create an instance of an object representing the argument list for quantizing the weights and bias
/// of the feature transformation layer from f32 to i16.
impl<'a,A,const NI:usize,const NO:usize> FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO>
    where A: CudaAllocator + 'static {
    /// Create a FeatureTransformQuantizingWeightsArgs instance
    /// # Arguments
    /// * `units` - f32 weight on device memory
    /// * `bias` - f32 bias on device memory
    /// * `qunits` - quantized i16 weight (output)
    /// * `qbias` - quantized i16 bias (output)
    /// * `scale` - quantization scale applied to every weight and bias
    pub fn new(units:&'a CudaTensor2dPtr<f32,A,NI,NO>,
               bias:&'a CudaTensor1dPtr<f32,A,NO>,
               qunits:CudaTensor2dPtr<i16,A,NI,NO>,
               qbias:CudaTensor1dPtr<i16,A,NO>,
               scale:f32) -> FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO> {
        FeatureTransformQuantizingWeightsArgs {
            units: CudaConstPtr::new(units),
            bias: CudaConstPtr::new(bias),
            qunits: qunits,
            qbias: qbias,
            units_len: NI * NO,
            bias_len: NO,
            scale: scale
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> KernelArgs for FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO>
    where A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.units,
            &mut self.bias,
            &mut self.qunits,
            &mut self.qbias,
            &mut self.units_len,
            &mut self.bias_len,
            &mut self.scale
        ]
    }
}
/// Implementation of the f32 -> i16 weight quantization of the feature transformation layer
pub struct FeatureTransformQuantizingWeights<'a,A,const NI:usize,const NO:usize>
    where A: CudaAllocator + 'static {
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,A,const NI:usize,const NO:usize> FeatureTransformQuantizingWeights<'a,A,NI,NO>
    where A: CudaAllocator + 'static {
    /// Create a FeatureTransformQuantizingWeights instance
    pub fn new() -> FeatureTransformQuantizingWeights<'a,A,NI,NO> {
        FeatureTransformQuantizingWeights {
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>,
            no:PhantomData::<[();NO]>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> Kernel for FeatureTransformQuantizingWeights<'a,A,NI,NO>
    where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = feature_transform_quantizing_weights_float as *const c_void;
    type Args = FeatureTransformQuantizingWeightsArgs<'a,A,NI,NO>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        let total = args.units_len + args.bias_len;

        KernelLaunchConfig {
            grid_dim: dim3 { x: (total as c_uint + 255) / 256, y: 1, z: 1 },
            block_dim: dim3 { x: 256, y: 1, z: 1},
            shared_memory_size: 0
        }
    }
}
/// Defines the list that is passed to the cuda kernel function as arguments for estimating
/// raw_next_input_max (the maximum output of the feature transformation layer) with the
/// HalfKP exclusive-group top-k bound.
pub struct FeatureTransformOutputMaxEstimationArgs<'a,A,const NI:usize,const NO:usize>
    where A: CudaAllocator + 'static {
    qunits: CudaConstPtr<'a,CudaTensor2dPtr<i16,A,NI,NO>>,
    qbias: CudaConstPtr<'a,CudaTensor1dPtr<i16,A,NO>>,
    groups: CudaConstPtr<'a,CudaPtr<FeatureTransformOutputMaxEstimationGroup,A>>,
    pub block_stats: CudaPtr<f32,A>,
    num_groups: usize,
    no: usize,
    chunk_stride: usize,
    // used only by the launch config (grid.y), not passed to the kernel itself
    king_squares: usize
}
/// Create an instance of an object representing the argument list for estimating
/// raw_next_input_max with the HalfKP exclusive-group top-k bound.
impl<'a,A,const NI:usize,const NO:usize> FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO>
    where A: CudaAllocator + 'static {
    /// Create a FeatureTransformOutputMaxEstimationArgs instance
    /// # Arguments
    /// * `qunits` - quantized i16 weight
    /// * `qbias` - quantized i16 bias
    /// * `groups` - exclusive group table (see feature_transform_output_max_estimation_groups)
    /// * `block_stats` - per block maximum (output, size = (NO / 32) * king_squares)
    /// * `num_groups` - number of entries of groups
    /// * `no` - number of output units (row stride of qunits)
    /// * `chunk_stride` - number of feature rows belonging to one king square (MOCHIGOMA_END)
    /// * `king_squares` - number of king squares (BANMEN_SIZE)
    pub fn new(qunits:&'a CudaTensor2dPtr<i16,A,NI,NO>,
               qbias:&'a CudaTensor1dPtr<i16,A,NO>,
               groups:&'a CudaPtr<FeatureTransformOutputMaxEstimationGroup,A>,
               block_stats:CudaPtr<f32,A>,
               num_groups:usize,
               no:usize,
               chunk_stride:usize,
               king_squares:usize) -> FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO> {
        FeatureTransformOutputMaxEstimationArgs {
            qunits: CudaConstPtr::new(qunits),
            qbias: CudaConstPtr::new(qbias),
            groups: CudaConstPtr::new(groups),
            block_stats: block_stats,
            num_groups: num_groups,
            no: no,
            chunk_stride: chunk_stride,
            king_squares: king_squares
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> KernelArgs for FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO>
    where A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.qunits,
            &mut self.qbias,
            &mut self.groups,
            &mut self.block_stats,
            &mut self.num_groups,
            &mut self.no,
            &mut self.chunk_stride
        ]
    }
}
/// Implementation of the raw_next_input_max estimation of the feature transformation layer
pub struct FeatureTransformOutputMaxEstimation<'a,A,const NI:usize,const NO:usize>
    where A: CudaAllocator + 'static {
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,A,const NI:usize,const NO:usize> FeatureTransformOutputMaxEstimation<'a,A,NI,NO>
    where A: CudaAllocator + 'static {
    /// Create a FeatureTransformOutputMaxEstimation instance
    pub fn new() -> FeatureTransformOutputMaxEstimation<'a,A,NI,NO> {
        FeatureTransformOutputMaxEstimation {
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>,
            no:PhantomData::<[();NO]>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> Kernel for FeatureTransformOutputMaxEstimation<'a,A,NI,NO>
    where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = feature_transform_max_output_float as *const c_void;
    type Args = FeatureTransformOutputMaxEstimationArgs<'a,A,NI,NO>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        // one warp (32 threads) per 32 consecutive output columns and per king square.
        // blockDim.x must stay equal to FT_ESTIMATION_LANES(=32) in src/kernel.cu
        KernelLaunchConfig {
            grid_dim: dim3 { x: ((args.no + 31) / 32) as c_uint, y: args.king_squares as c_uint, z: 1 },
            block_dim: dim3 { x: 32, y: 1, z: 1},
            shared_memory_size: 0
        }
    }
}
/// Define the list passed to the CUDA kernel function as an argument for reducing a float array into its maximum value.
pub struct ReduceMaxArgs<'a,A>
    where A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaPtr<f32,A>>,
    pub output: CudaPtr<f32,A>,
    len: usize
}
/// Create an instance of an object representing the argument list for reducing a float array into its maximum value.
impl<'a,A> ReduceMaxArgs<'a,A>
    where A: CudaAllocator + 'static {
    /// Create a ReduceMaxArgs instance
    /// # Arguments
    /// * `input` - input values on device memory
    /// * `output` - reduced maximum value (output, 1 element)
    /// * `len` - number of elements of input
    pub fn new(input:&'a CudaPtr<f32,A>,output:CudaPtr<f32,A>,len:usize) -> ReduceMaxArgs<'a,A> {
        ReduceMaxArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: len
        }
    }
}
impl<'a,A> KernelArgs for ReduceMaxArgs<'a,A>
    where A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.len,
            &mut self.output
        ]
    }
}
/// Implementation of the maximum value reduction used after the per block statistics of the feature transformation layer quantization
pub struct ReduceMax<'a,A>
    where A: CudaAllocator + 'static {
    a:PhantomData<A>,
    l:PhantomData<&'a ()>
}
impl<'a,A> ReduceMax<'a,A>
    where A: CudaAllocator + 'static {
    /// Create a ReduceMax instance
    pub fn new() -> ReduceMax<'a,A> {
        ReduceMax {
            a: PhantomData::<A>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A> Kernel for ReduceMax<'a,A>
    where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = reduce_max_float as *const c_void;
    type Args = ReduceMaxArgs<'a,A>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        // the statistics array is small (one entry per block of FeatureTransformOutputMaxEstimation),
        // so a single block with grid-stride loops is enough. see reduce_max_float in src/kernel.cu
        assert!(args.len <= 1024,"reduce_max_float expects at most 1024 elements, got {}",args.len);

        KernelLaunchConfig {
            grid_dim: dim3 { x: 1, y: 1, z: 1 },
            block_dim: dim3 { x: ((args.len + 31) / 32 * 32).min(1024) as c_uint, y: 1, z: 1},
            shared_memory_size: 0
        }
    }
}
/// Defines the list that is passed to the cuda kernel function as arguments for the quantized
/// computation of Forward propagation of linear layers specialized for processing HalfKP.
pub struct QuantizedTransformFeaturesForwardArgs<'a,A,const NI:usize,const NO:usize>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    indexes: CudaPtr<size_t,A>,
    boundaries: CudaPtr<size_t,A>,
    units: CudaConstPtr<'a,CudaTensor2dPtr<i16,A,NI,NO>>,
    bias: CudaConstPtr<'a,CudaTensor1dPtr<i16,A,NO>>,
    pub output: CudaTensor1dPtr<i8,A,{NO*2}>,
    output_len: usize,
    batch_size: usize,
    shift: usize
}
/// Create an instance of an object representing the argument list during
/// the quantized forward propagation calculation of the linear layer specialized for processing HalfKP.
impl<'a,A,const NI:usize,const NO:usize> QuantizedTransformFeaturesForwardArgs<'a,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a QuantizedTransformFeaturesForwardArgs instance
    /// # Arguments
    /// * `indexes` - Indexes at which the input resides
    /// * `boundaries` - Index Boundaries
    /// * `units` - quantized weight on device memory
    /// * `bias` - quantized bias on device memory
    /// * `output` - int8 activation (int32 accumulation right-shifted by shift, saturating)
    /// * `shift` - width of the arithmetic right shift applied to every accumulated element
    pub fn new(indexes:CudaPtr<size_t,A>,
               boundaries:CudaPtr<size_t,A>,
               units: CudaConstPtr<'a,CudaTensor2dPtr<i16,A,NI,NO>>,
               bias: CudaConstPtr<'a,CudaTensor1dPtr<i16,A,NO>>,
               output:CudaTensor1dPtr<i8,A,{NO*2}>,
               shift:usize) -> QuantizedTransformFeaturesForwardArgs<'a,A,NI,NO> {
        QuantizedTransformFeaturesForwardArgs {
            indexes: indexes,
            boundaries: boundaries,
            units: units,
            bias: bias,
            output: output,
            output_len: NO,
            batch_size: 2,
            shift: shift
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> KernelArgs for QuantizedTransformFeaturesForwardArgs<'a,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.indexes,
            &mut self.boundaries,
            &mut self.units,
            &mut self.bias,
            &mut self.output,
            &mut self.output_len,
            &mut self.batch_size,
            &mut self.shift
        ]
    }
}
/// Implementation of the quantized forward propagation calculations for linear layers
pub struct QuantizedTransformFeaturesForward<'a,A,const NI:usize,const NO:usize>
    where A: CudaAllocator + 'static, [(); NO*2]: {
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,A,const NI:usize,const NO:usize> QuantizedTransformFeaturesForward<'a,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a QuantizedTransformFeaturesForward instance
    pub fn new() -> QuantizedTransformFeaturesForward<'a,A,NI,NO> {
        QuantizedTransformFeaturesForward {
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>,
            no:PhantomData::<[();NO]>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> Kernel for QuantizedTransformFeaturesForward<'a,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    const FUNC_PTR: *const c_void = forward_transform_features_batch_short as *const c_void;
    type Args = QuantizedTransformFeaturesForwardArgs<'a,A,NI,NO>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        // one warp per output element of both king square rows. note that the f32 wrapper
        // (TransformFeaturesForward) launches only output_len blocks and leaves the second row
        // unwritten, so here the grid covers batch_size * output_len elements
        KernelLaunchConfig {
            grid_dim: dim3 { x: (args.output_len * args.batch_size) as c_uint, y: 1, z: 1 },
            block_dim: dim3 { x: 32, y: 1, z: 1},
            shared_memory_size: 0
        }
    }
}
/// Defines the list that is passed to the cuda kernel function as arguments for the quantized
/// computation of Forward propagation of linear layers specialized for processing HalfKP.
pub struct QuantizedTransformFeaturesForwardBatchArgs<'a,A,const NI:usize,const NO:usize>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    indexes: CudaPtr<size_t,A>,
    boundaries: CudaPtr<size_t,A>,
    units: CudaConstPtr<'a,CudaTensor2dPtr<i16,A,NI,NO>>,
    bias: CudaConstPtr<'a,CudaTensor1dPtr<i16,A,NO>>,
    pub output: CudaVec<i8,CudaTensor1dPtr<i8,A,{NO*2}>,A>,
    output_len: usize,
    batch_size: usize,
    shift: usize
}
/// Create an instance of an object representing the argument list during
/// the quantized forward propagation calculation of the linear layer specialized for processing HalfKP.
impl<'a,A,const NI:usize,const NO:usize> QuantizedTransformFeaturesForwardBatchArgs<'a,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a QuantizedTransformFeaturesForwardBatchArgs instance
    /// # Arguments
    /// * `indexes` - Indexes at which the input resides
    /// * `boundaries` - Index Boundaries
    /// * `units` - quantized weight on device memory
    /// * `bias` - quantized bias on device memory
    /// * `output` - int8 activation (int32 accumulation right-shifted by shift, saturating) with one NO*2-length row per sample
    /// * `batch_size` - batch_count
    /// * `shift` - right shift applied to the accumulator before storing as int8
    pub fn new(indexes:CudaPtr<size_t,A>,
               boundaries:CudaPtr<size_t,A>,
               units: CudaConstPtr<'a,CudaTensor2dPtr<i16,A,NI,NO>>,
               bias: CudaConstPtr<'a,CudaTensor1dPtr<i16,A,NO>>,
               output:CudaVec<i8,CudaTensor1dPtr<i8,A,{NO*2}>,A>,
               batch_size: usize,
               shift:usize) -> QuantizedTransformFeaturesForwardBatchArgs<'a,A,NI,NO> {
        QuantizedTransformFeaturesForwardBatchArgs {
            indexes: indexes,
            boundaries: boundaries,
            units: units,
            bias: bias,
            output: output,
            output_len: NO,
            batch_size: batch_size * 2,
            shift: shift
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> KernelArgs for QuantizedTransformFeaturesForwardBatchArgs<'a,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.indexes,
            &mut self.boundaries,
            &mut self.units,
            &mut self.bias,
            &mut self.output,
            &mut self.output_len,
            &mut self.batch_size,
            &mut self.shift
        ]
    }
}
/// Implementation of the quantized forward propagation calculations for linear layers
pub struct QuantizedTransformFeaturesForwardBatch<'a,A,const NI:usize,const NO:usize>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,A,const NI:usize,const NO:usize> QuantizedTransformFeaturesForwardBatch<'a,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a QuantizedTransformFeaturesForwardBatch instance
    pub fn new() -> QuantizedTransformFeaturesForwardBatch<'a,A,NI,NO> {
        QuantizedTransformFeaturesForwardBatch {
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>,
            no:PhantomData::<[();NO]>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> Kernel for QuantizedTransformFeaturesForwardBatch<'a,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    const FUNC_PTR: *const c_void = forward_transform_features_batch_short as *const c_void;
    type Args = QuantizedTransformFeaturesForwardBatchArgs<'a,A,NI,NO>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: (args.output_len * args.batch_size) as c_uint, y: 1, z: 1 },
            block_dim: dim3 { x: 32, y: 1, z: 1},
            shared_memory_size: 0
        }
    }
}

/// Defines the list that is passed to the cuda kernel function as arguments for the computation
/// of Forward propagation of linear layers specialized for processing HalfKP.
pub struct TransformFeaturesForwardArgs<'a,T,A,const NI:usize,const NO:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    indexes: CudaPtr<size_t,A>,
    boundaries: CudaPtr<size_t,A>,
    units: CudaConstPtr<'a,CudaTensor2dPtr<T,A,NI,NO>>,
    bias: CudaConstPtr<'a,CudaTensor1dPtr<T,A,NO>>,
    pub output: CudaTensor1dPtr<T,A,{NO*2}>,
    output_len: usize,
    batch_size: usize
}
/// Create an instance of an object representing the argument list during
/// the forward propagation calculation of the linear layer specialized for processing HalfKP.
impl<'a,T,A,const NI:usize,const NO:usize> TransformFeaturesForwardArgs<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a TransformFeaturesForwardArgs instance
    /// # Arguments
    /// * `indexes` - Indexes at which the input resides
    /// * `boundaries` - Index Boundaries
    /// * `units` - weight
    /// * `bias` - bias
    /// * `output` - output
    pub fn new(indexes:CudaPtr<size_t,A>,
               boundaries:CudaPtr<size_t,A>,
               units: CudaConstPtr<'a,CudaTensor2dPtr<T,A,NI,NO>>,
               bias: CudaConstPtr<'a,CudaTensor1dPtr<T,A,NO>>,
               output:CudaTensor1dPtr<T,A,{NO*2}>) -> TransformFeaturesForwardArgs<'a,T,A,NI,NO> {
        TransformFeaturesForwardArgs {
            indexes: indexes,
            boundaries: boundaries,
            units: units,
            bias: bias,
            output: output,
            output_len: NO,
            batch_size: 2
        }
    }
}
impl<'a,T,A,const NI:usize,const NO:usize> KernelArgs for TransformFeaturesForwardArgs<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.indexes,
            &mut self.boundaries,
            &mut self.units,
            &mut self.bias,
            &mut self.output,
            &mut self.output_len,
            &mut self.batch_size
        ]
    }
}
/// Implementation of forward propagation calculations for linear layers
pub struct TransformFeaturesForward<'a,T,A,const NI:usize,const NO:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>, [(); NO*2]: {
    t:PhantomData<T>,
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const NI:usize,const NO:usize> TransformFeaturesForward<'a,T,A,NI,NO,>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a TransformFeaturesForward instance
    pub fn new() -> TransformFeaturesForward<'a,T,A,NI,NO> {
        TransformFeaturesForward {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>,
            no:PhantomData::<[();NO]>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> Kernel for TransformFeaturesForward<'a,f32,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    const FUNC_PTR: *const c_void = forward_transform_features_batch_float as *const c_void;
    type Args = TransformFeaturesForwardArgs<'a,f32,A,NI,NO>;

    fn launch_config(&self, _: &Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: NO as c_uint, y: 1, z: 1 },
            block_dim: dim3 { x: 32, y: 1, z: 1},
            shared_memory_size: 0
        }
    }
}
/// Defines the list that is passed to the cuda kernel function as arguments for the computation
/// of Forward propagation of linear layers specialized for processing HalfKP.
pub struct TransformFeaturesForwardBatchArgs<'a,T,A,const NI:usize,const NO:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    indexes: CudaPtr<size_t,A>,
    boundaries: CudaPtr<size_t,A>,
    units: CudaConstPtr<'a,CudaTensor2dPtr<T,A,NI,NO>>,
    bias: CudaConstPtr<'a,CudaTensor1dPtr<T,A,NO>>,
    pub output: CudaVec<T,CudaTensor1dPtr<T,A,{NO*2}>,A>,
    output_len: usize,
    batch_size: usize
}
/// Create an instance of an object representing the argument list during
/// the forward propagation calculation of the linear layer specialized for processing HalfKP.
impl<'a,T,A,const NI:usize,const NO:usize> TransformFeaturesForwardBatchArgs<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a TransformFeaturesForwardBatchArgs instance
    /// # Arguments
    /// * `indexes` - Indexes at which the input resides
    /// * `boundaries` - Index Boundaries
    /// * `units` - weight
    /// * `bias` - bias
    /// * `output` - output
    /// * `batch_size` - batch_count
    pub fn new(indexes:CudaPtr<size_t,A>,
               boundaries:CudaPtr<size_t,A>,
               units: CudaConstPtr<'a,CudaTensor2dPtr<T,A,NI,NO>>,
               bias: CudaConstPtr<'a,CudaTensor1dPtr<T,A,NO>>,
               output:CudaVec<T,CudaTensor1dPtr<T,A,{NO*2}>,A>,
               batch_size: usize) -> TransformFeaturesForwardBatchArgs<'a,T,A,NI,NO> {
        TransformFeaturesForwardBatchArgs {
            indexes: indexes,
            boundaries: boundaries,
            units: units,
            bias: bias,
            output: output,
            output_len: NO,
            batch_size: batch_size * 2
        }
    }
}
impl<'a,T,A,const NI:usize,const NO:usize> KernelArgs for TransformFeaturesForwardBatchArgs<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.indexes,
            &mut self.boundaries,
            &mut self.units,
            &mut self.bias,
            &mut self.output,
            &mut self.output_len,
            &mut self.batch_size
        ]
    }
}
/// Implementation of forward propagation calculations for linear layers
pub struct TransformFeaturesForwardBatch<'a,T,A,const NI:usize,const NO:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    t:PhantomData<T>,
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const NI:usize,const NO:usize> TransformFeaturesForwardBatch<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a TransformFeaturesForwardBatch instance
    pub fn new() -> TransformFeaturesForwardBatch<'a,T,A,NI,NO> {
        TransformFeaturesForwardBatch {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>,
            no:PhantomData::<[();NO]>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> Kernel for TransformFeaturesForwardBatch<'a,f32,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    const FUNC_PTR: *const c_void = forward_transform_features_batch_float as *const c_void;
    type Args = TransformFeaturesForwardBatchArgs<'a,f32,A,NI,NO>;

    fn launch_config(&self, args: &Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: (NO * args.batch_size) as c_uint, y: 1, z: 1 },
            block_dim: dim3 { x: 32, y: 1, z: 1},
            shared_memory_size: 0
        }
    }
}
/// Define the list passed to the CUDA kernel function as an argument
/// for calculating the weight update amount for the linear layer specialized for HalfKP processing.
pub struct TransformFeaturesGradientArgs<'a,T,A,const NI:usize,const NO:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    loss: CudaConstPtr<'a,CudaTensor1dPtrView<'a,T,{NO*2}>>,
    input: CudaPtr<u8,A>,
    pub output: CudaTensor2dPtr<T,A,NI,NO>,
    input_len: usize,
    output_len: usize,
    batch_size: usize
}
/// During the calculation of weight updates for the linear layer specialized
/// for HalfKP processing, create an instance of the object representing the argument list.
impl<'a,T,A,const NI:usize,const NO:usize> TransformFeaturesGradientArgs<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a TransformFeaturesGradientArgs instance
    /// # Arguments
    /// * `loss` - loss
    /// * `input` - input (bits)
    /// * `output` - output
    pub fn new(loss: CudaConstPtr<'a,CudaTensor1dPtrView<'a,T,{NO*2}>>,
               input: CudaPtr<u8,A>,
               output:CudaTensor2dPtr<T,A,NI,NO>) -> TransformFeaturesGradientArgs<'a,T,A,NI,NO> {
        TransformFeaturesGradientArgs {
            loss: loss,
            input: input,
            output: output,
            input_len: NI,
            output_len: NO,
            batch_size: 2
        }
    }
}
impl<'a,T,A,const NI:usize,const NO:usize> KernelArgs for TransformFeaturesGradientArgs<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.loss,
            &mut self.input,
            &mut self.output,
            &mut self.input_len,
            &mut self.output_len,
            &mut self.batch_size
        ]
    }
}
/// Implementation of Weight Update Calculation in Linear Layers
pub struct TransformFeaturesGradient<'a,T,A,const NI:usize,const NO:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>, [(); NO*2]: {
    t:PhantomData<T>,
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const NI:usize,const NO:usize> TransformFeaturesGradient<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a TransformFeaturesGradient instance
    pub fn new() -> TransformFeaturesGradient<'a,T,A,NI,NO> {
        TransformFeaturesGradient {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>,
            no:PhantomData::<[();NO]>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> Kernel for TransformFeaturesGradient<'a,f32,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    const FUNC_PTR: *const c_void = transform_features_gradient_batch_float as *const c_void;
    type Args = TransformFeaturesGradientArgs<'a, f32, A, NI, NO>;

    fn launch_config(&self, _: &Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: (NI as c_uint + 15) / 16, y: (NO as c_uint + 15) / 16, z: 1 },
            block_dim: dim3 { x: 16, y: 16, z: 1 },
            shared_memory_size: 2 * 256 * mem::size_of::<f32>() / 2 + 256 * mem::size_of::<f32>()
        }
    }
}
/// Define the list passed to the CUDA kernel function as an argument
/// for calculating the weight update amount of the linear layer specialized for HalfKP processing.
pub struct TransformFeaturesGradientBatchArgs<'a,T,A,const NI:usize,const NO:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    loss: CudaConstPtr<'a,CudaVecView<'a,T,CudaTensor1dPtrView<'a,T,{NO*2}>>>,
    input: CudaPtr<u8,A>,
    pub output: CudaTensor2dPtr<T,A,NI,NO>,
    input_len: usize,
    output_len: usize,
    batch_size: usize
}
/// During the calculation of weight updates for the linear layer specialized
/// for HalfKP processing, create an instance of the object representing the argument list.
impl<'a,T,A,const NI:usize,const NO:usize> TransformFeaturesGradientBatchArgs<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a TransformFeaturesGradientBatchArgs instance
    /// * `loss` - loss
    /// * `input` - input (bits)
    /// * `output` - output
    /// * `batch_size` - batch_count
    pub fn new(loss: CudaConstPtr<'a,CudaVecView<'a,T,CudaTensor1dPtrView<'a,T,{NO*2}>>>,
               input: CudaPtr<u8,A>,
               output:CudaTensor2dPtr<T,A,NI,NO>,
               batch_size: usize) -> TransformFeaturesGradientBatchArgs<'a,T,A,NI,NO> {
        TransformFeaturesGradientBatchArgs {
            loss: loss,
            input: input,
            output: output,
            input_len: NI,
            output_len: NO,
            batch_size: batch_size * 2
        }
    }
}
impl<'a,T,A,const NI:usize,const NO:usize> KernelArgs for TransformFeaturesGradientBatchArgs<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.loss,
            &mut self.input,
            &mut self.output,
            &mut self.input_len,
            &mut self.output_len,
            &mut self.batch_size
        ]
    }
}
/// Implementation of Weight Update Calculation in Linear Layers Specialized for HalfKP
pub struct TransformFeaturesGradientBatch<'a,T,A,const NI:usize,const NO:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    t:PhantomData<T>,
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const NI:usize,const NO:usize> TransformFeaturesGradientBatch<'a,T,A,NI,NO>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); NO*2]: {
    /// Create a TransformFeaturesGradientBatch instance
    pub fn new() -> TransformFeaturesGradientBatch<'a,T,A,NI,NO> {
        TransformFeaturesGradientBatch {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>,
            no:PhantomData::<[();NO]>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> Kernel for TransformFeaturesGradientBatch<'a,f32,A,NI,NO>
    where A: CudaAllocator + 'static,
          [(); NO*2]: {
    const FUNC_PTR: *const c_void = transform_features_gradient_batch_float as *const c_void;
    type Args = TransformFeaturesGradientBatchArgs<'a,f32,A,NI,NO>;

    fn launch_config(&self, _: &Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: (NI as c_uint + 15) / 16, y: (NO as c_uint + 15) / 16 , z: 1 },
            block_dim: dim3 { x: 16, y: 16, z: 1 },
            shared_memory_size: 2 * 256 * mem::size_of::<f32>() / 2 + 256 * mem::size_of::<f32>()
        }
    }
}
/// Expand sparse inputs into bit vector format inputs.
pub struct TransformFeaturesInputToBitsArgs<A,const NI:usize>
    where A: CudaAllocator {
    indexes: CudaPtr<size_t,A>,
    boundaries: CudaPtr<size_t,A>,
    pub bits: CudaPtr<u8,A>,
    input_len: usize,
    batch_size: usize
}
/// Create an instance of an object representing the argument list passed to a CUDA kernel that expands sparse inputs into bit vectors.
impl<A,const NI:usize> TransformFeaturesInputToBitsArgs<A,NI>
    where A: CudaAllocator {
    /// Create a TransformFeaturesInputToBitsArgs instance
    /// # Arguments
    /// * `indexes` - Indexes at which the input resides
    /// * `boundaries` - Index Boundaries
    /// * `bits` - Input bits
    /// * `batch_size` - batch_count
    pub fn new(indexes:CudaPtr<size_t,A>,
               boundaries:CudaPtr<size_t,A>,
               bits:CudaPtr<u8,A>,
               batch_size: usize) -> TransformFeaturesInputToBitsArgs<A,NI> {
        TransformFeaturesInputToBitsArgs {
            indexes: indexes,
            boundaries: boundaries,
            bits: bits,
            input_len: NI,
            batch_size: batch_size * 2
        }
    }
}
impl<A,const NI:usize> KernelArgs for TransformFeaturesInputToBitsArgs<A,NI>
    where A: CudaAllocator {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.indexes,
            &mut self.boundaries,
            &mut self.bits,
            &mut self.input_len,
            &mut self.batch_size
        ]
    }
}
/// Implementation of sparse input conversion to bit vectors
pub struct TransformFeaturesInputToBits<A,const NI:usize> {
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>
}
impl<A,const NI:usize> TransformFeaturesInputToBits<A,NI>
    where A: CudaAllocator {
    /// Create a TransformFeaturesInputToBits instance
    pub fn new() -> TransformFeaturesInputToBits<A,NI> {
        TransformFeaturesInputToBits {
            a: PhantomData::<A>,
            ni:PhantomData::<[();NI]>
        }
    }
}
impl<A,const NI:usize> Kernel for TransformFeaturesInputToBits<A,NI>
    where A: CudaAllocator {
    const FUNC_PTR: *const c_void = transform_features_input_to_bits as *const c_void;
    type Args = TransformFeaturesInputToBitsArgs<A,NI>;

    fn launch_config(&self, args: &Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: (args.batch_size as c_uint + 1023) / 1024, y: 1, z: 1 },
            block_dim: dim3 { x: 1024, y: 1, z: 1 },
            shared_memory_size: 0
        }
    }
}
/// Define a list passed to the CUDA kernel function as an argument for performing calculations
/// that mix the outputs of the active and inactive sides.
pub struct AccumulatorArgs<'a,T,A,const N:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    input: CudaConstPtr<'a,CudaTensor1dPtrView<'a,T,{N*2}>>,
    pub output: CudaTensor1dPtr<T,A,{N*2}>,
    input_len: usize,
    batch_size: usize
}
/// Create an instance of an object representing the argument list used when performing calculations
/// that combine the outputs of active and inactive players.
impl<'a,T,A,const N:usize> AccumulatorArgs<'a,T,A,N>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    /// Create a AccumulatorArgs instance
    /// # Arguments
    /// * `input` - input
    /// * `output` - output
    pub fn new(input: CudaConstPtr<'a,CudaTensor1dPtrView<'a,T,{N*2}>>,
               output:CudaTensor1dPtr<T,A,{N*2}>) -> AccumulatorArgs<'a,T,A,N> {
        AccumulatorArgs {
            input: input,
            output: output,
            input_len: N,
            batch_size: 2
        }
    }
}
impl<'a,T,A,const N:usize> KernelArgs for AccumulatorArgs<'a,T,A,N>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.input_len,
            &mut self.batch_size
        ]
    }
}
/// Implementation of mix input calculation in Accumulator Layers
pub struct Accumulator<'a,T,A,const N:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>, [(); N*2]: {
    t:PhantomData<T>,
    a:PhantomData<A>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const N:usize> Accumulator<'a,T,A,N>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    /// Create a Accumulator instance
    pub fn new() -> Accumulator<'a,T,A,N> {
        Accumulator {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for Accumulator<'a,f32,A,N>
    where A: CudaAllocator + 'static,
          [(); N*2]: {
    const FUNC_PTR: *const c_void = bi_mix_accumulator_float as *const c_void;
    type Args = AccumulatorArgs<'a,f32,A,N>;

    fn launch_config(&self, args: &Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: (N as c_uint + 15) / 16, y: (args.batch_size as c_uint + 15) / 16, z: 1 },
            block_dim: dim3 { x: 16, y: 16, z: 1 },
            shared_memory_size: 0
        }
    }
}
/// Define the list passed to the CUDA kernel function during batch processing,
// and use it as an argument to perform calculations that mix outputs from the active and inactive sides.
pub struct AccumulatorBatchArgs<'a,T,A,const N:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    input: CudaConstPtr<'a,CudaVecView<'a,T,CudaTensor1dPtrView<'a,T,{N*2}>>>,
    pub output: CudaVec<T,CudaTensor1dPtr<T,A,{N*2}>,A>,
    input_len: usize,
    batch_size: usize
}
/// Create an instance of an object representing the argument list used when performing calculations
/// that combine the outputs of active and inactive players during batch processing.
impl<'a,T,A,const N:usize> AccumulatorBatchArgs<'a,T,A,N>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    /// Create a AccumulatorBatchArgs instance
    /// * `input` - input (bits)
    /// * `output` - output
    /// * `batch_size` - batch_count
    pub fn new(input: CudaConstPtr<'a,CudaVecView<'a,T,CudaTensor1dPtrView<'a,T,{N*2}>>>,
               output:CudaVec<T,CudaTensor1dPtr<T,A,{N*2}>,A>,
               batch_size: usize) -> AccumulatorBatchArgs<'a,T,A,N> {
        AccumulatorBatchArgs {
            input: input,
            output: output,
            input_len: N,
            batch_size: batch_size * 2
        }
    }
}
impl<'a,T,A,const N:usize> KernelArgs for AccumulatorBatchArgs<'a,T,A,N>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.input_len,
            &mut self.batch_size
        ]
    }
}
/// Implementation of Weight Update Calculation in Linear Layers Specialized for HalfKP
pub struct AccumulatorBatch<'a,T,A,const N:usize>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    t:PhantomData<T>,
    a:PhantomData<A>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const N:usize> AccumulatorBatch<'a,T,A,N>
    where T: DataTypeInfo + Debug + Default + UnitValue<T>,
          A: CudaAllocator + 'static,
          [(); N*2]: {
    /// Create a AccumulatorBatch instance
    pub fn new() -> AccumulatorBatch<'a,T,A,N> {
        AccumulatorBatch {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            l:PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for AccumulatorBatch<'a,f32,A,N>
    where A: CudaAllocator + 'static,
          [(); N*2]: {
    const FUNC_PTR: *const c_void = bi_mix_accumulator_float as *const c_void;
    type Args = AccumulatorBatchArgs<'a,f32,A,N>;

    fn launch_config(&self, args: &Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: (N as c_uint + 15) / 16, y: (args.batch_size as c_uint + 15) / 16 , z: 1 },
            block_dim: dim3 { x: 16, y: 16, z: 1 },
            shared_memory_size: 0
        }
    }
}
