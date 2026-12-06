#include<cmath>
#include<mma.h>
#include<cuda.h>
#include<cuda_runtime.h>

using namespace nvcuda;

static __device__ half _to_half(float x) {
    return __float2half(x);
}

static __device__ half _to_half(double x) {
    return __double2half(x);
}

static __device__ size_t calc_index(size_t row, size_t col, size_t leading_dimension) {
    return row * leading_dimension + col;
}

#define BLOCK_SHARED_SMALL 32
#define TILE_SIZE 16
#define TILE_SIZE_2D 256
#define BSEARCH_PART_LEN 10
#define HALFKP_ACTIVE_INPUTS 40

template<typename T>

__device__ void forward_transform_features_batch(const size_t * __restrict__ indexes,
                                                 const size_t * __restrict__ boundaries,
                                                 const T * __restrict__ units,
                                                 const T * __restrict__ bias, T *output,
                                                 const size_t output_len,
                                                 const size_t batch_size) {
    extern __shared__ char smem[];

    const size_t index = blockIdx.x;

    const size_t batch_index = index / output_len;
    size_t start_index = 0;
    size_t end_index = 0;

    if (batch_index < batch_size) {
        start_index = boundaries[batch_index];
        end_index = boundaries[batch_index + 1];

        const size_t out_index = index - batch_index * output_len;

        T acc = 0.0;

        const size_t tid = threadIdx.x;

        for (size_t i = tid; i < end_index - start_index; i += 32) {
            acc += units[indexes[start_index + i] * output_len + out_index];
        }

        acc += __shfl_down_sync(0xffffffff,acc,16);
        acc += __shfl_down_sync(0xffffffff,acc,8);
        acc += __shfl_down_sync(0xffffffff,acc,4);
        acc += __shfl_down_sync(0xffffffff,acc,2);
        acc += __shfl_down_sync(0xffffffff,acc,1);

        if (tid == 0 && index < batch_size * output_len) {
            output[index] = acc + bias[out_index];
        }
    }
}

template<typename T>

__device__ void transform_features_gradient_batch(const T * __restrict__ loss,
                                                  const uint8_t * __restrict__ input,
                                                  T *output,
                                                  const size_t input_len,
                                                  const size_t output_len,
                                                  const size_t batch_size) {
    extern __shared__ char smem[];

    float *sdata_c = reinterpret_cast<float*>(&smem[0]);
    half *sdata_a = reinterpret_cast<half*>(&smem[TILE_SIZE_2D * sizeof(float)]);
    half *sdata_b = reinterpret_cast<half*>(&smem[TILE_SIZE_2D * sizeof(float) + TILE_SIZE_2D * sizeof(half)]);

    wmma::fragment<wmma::matrix_a, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, TILE_SIZE, TILE_SIZE, TILE_SIZE, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, TILE_SIZE, TILE_SIZE, TILE_SIZE, float> c_frag;

    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;
    size_t bx = blockIdx.x * TILE_SIZE;
    size_t by = blockIdx.y * TILE_SIZE;

    wmma::fill_fragment(c_frag, 0.0f);

    __syncthreads();

    for (int k = 0; k < batch_size; k += TILE_SIZE) {
        size_t chunk_offset = (input_len + 7) / 8 * (k + ty);
        size_t chunk_index = (bx + tx) / 8;
        size_t bit_index = (bx + tx) - chunk_index * 8;

        if (k + ty < batch_size && bx + tx < input_len &&
            (input[chunk_offset + chunk_index] & (1 << bit_index)) != 0) {
            sdata_a[tx * TILE_SIZE + ty] = __float2half(1.0f);
        } else {
            sdata_a[tx * TILE_SIZE + ty] = __float2half(0.0f);
        }

        if (k + ty < batch_size && by + tx < output_len) {
            T g = loss[calc_index(k+ty, by+tx, output_len)];

            half h = _to_half(g);

            sdata_b[ty * TILE_SIZE + tx] = h;
        } else {
            sdata_b[ty * TILE_SIZE + tx] = __float2half(0.0f);
        }
        __syncthreads();

        wmma::load_matrix_sync(a_frag, sdata_a, TILE_SIZE);
        wmma::load_matrix_sync(b_frag, sdata_b, TILE_SIZE);

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(sdata_c, c_frag, TILE_SIZE, wmma::mem_row_major);

    __syncthreads();

    if (ty + by < output_len && tx + bx < input_len) {
        output[calc_index(tx+bx,ty+by,output_len)] = (T)sdata_c[tx * TILE_SIZE + ty];
    }
}

template<typename T>

__device__ void bi_mix_accumulator(const T * __restrict__ input,
                                         T *output,
                                   const size_t input_len,
                                   const size_t batch_size) {
    size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    size_t batch_index = blockIdx.y * blockDim.y + threadIdx.y;

    long offset = (batch_index % 2) == 0 ? input_len : -((long)input_len);

    if (index < input_len && batch_index < batch_size) {
        output[batch_index * input_len + index] = input[batch_index * input_len + index] + input[batch_index * input_len + index + offset];
    }
}

extern "C" {
    __global__ void forward_transform_features_batch_float(const size_t * __restrict__ indexes,
                                                           const size_t * __restrict__ boundaries,
                                                           const float * __restrict__ units,
                                                           const float * __restrict__ bias, float *output,
                                                           const size_t output_len,
                                                           const size_t batch_size) {
        forward_transform_features_batch(indexes,boundaries,units,bias,output,output_len,batch_size);
    }

    __global__ void bi_mix_accumulator_float(const float * __restrict__ input,
                                                   float *output,
                                             const size_t input_len,
                                             const size_t batch_size) {
        bi_mix_accumulator(input,output,input_len,batch_size);
    }

    __global__ void forward_transform_features_batch_double(const size_t * __restrict__ indexes,
                                                            const size_t * __restrict__ boundaries,
                                                            const double * __restrict__ units,
                                                            const double * __restrict__ bias, double *output,
                                                            const size_t output_len,
                                                            const size_t batch_size) {
        forward_transform_features_batch(indexes,boundaries,units,bias,output,output_len,batch_size);
    }

    __global__ void transform_features_gradient_batch_float(const float * __restrict__ loss,
                                                            const uint8_t * __restrict__ input,
                                                            float *output,
                                                            const size_t input_len,
                                                            const size_t output_len,
                                                            const size_t batch_size) {
        transform_features_gradient_batch(loss,input,output,input_len,output_len,batch_size);
    }

    __global__ void transform_features_gradient_batch_double(const double * __restrict__ loss,
                                                             const uint8_t * __restrict__ input,
                                                             double *output,
                                                             const size_t input_len,
                                                             const size_t output_len,
                                                             const size_t batch_size) {
        transform_features_gradient_batch(loss,input,output,input_len,output_len,batch_size);
    }

    __global__ void bi_mix_accumulator_double(const double * __restrict__ input,
                                                    double *output,
                                              const size_t input_len,
                                              const size_t batch_size) {
        bi_mix_accumulator(input,output,input_len,batch_size);
    }

    __global__ void transform_features_input_to_bits(const size_t * __restrict__ indexes,
                                                     const size_t * __restrict__ boundaries,
                                                     uint8_t * bits,
                                                     const size_t input_len,
                                                     const size_t batch_size) {
        size_t batch_index = blockIdx.x * blockDim.x + threadIdx.x;

        if (batch_index < batch_size) {
            size_t start_index = boundaries[batch_index];
            size_t end_index = boundaries[batch_index + 1];

            for (size_t j = start_index; j < end_index; j++) {
                size_t input_index = indexes[j];

                size_t chunk_offset = (input_len + 7) / 8 * batch_index;
                size_t chunk_index = input_index / 8;
                size_t bit_index = input_index - chunk_index * 8;

                bits[chunk_offset + chunk_index] |= 1 << bit_index;
            }
        }
    }

    // ---- feature transform weight quantization ---------------------------------------------------
    // CUDA port of DeviceQuantizedFeatureTransform::quantization (src/device/simd.rs).
    // Phase 1 casts f32 weights/bias to i16 exactly like the CPU reference
    // `(w * SCALE).clamp(i16::MIN as f32, i16::MAX as f32) as i16` (pre-clamped truncating cast).
    // Phase 2 estimates raw_next_input_max with the HalfKP exclusive-group top-k bound. The group
    // table is built host side (feature_transform_output_max_estimation_groups in src/device/mod.rs)
    // and mirrors the ranges / k limits of the CPU loops verbatim. Every candidate value is an
    // integer-valued float below 2^24, so all sums are exact and match the CPU reference
    // bit for bit regardless of evaluation order.

    #define FT_ESTIMATION_LANES 32
    #define FT_ESTIMATION_MAX_RANGES 6
    // the shared memory budget for all top-k lists: the host side asserts sum(top_k) <= this value
    // (FT_ESTIMATION_MAX_TOP_K_TOTAL in src/device/mod.rs, keep both constants in sync)
    #define FT_ESTIMATION_MAX_TOP_K_TOTAL 40

    /// A contiguous [start, start + len) range of feature rows inside one king square chunk.
    typedef struct { uint32_t start; uint32_t len; } ft_estimation_range;

    /// One exclusive HalfKP group: its ranges (row offsets within a king square chunk) and the top-k limit.
    typedef struct {
        ft_estimation_range ranges[FT_ESTIMATION_MAX_RANGES];
        uint32_t num_ranges;
        uint32_t top_k;
    } ft_estimation_group;

    /// Mirror of the CPU side `insert`: keeps a descending top-k list with the smallest kept
    /// value at index (current_size - 1) * stride. Each lane owns one column via acc = &s_top[slot_base][lane].
    static __device__ uint32_t ft_top_k_insert(float *acc,const size_t stride,const uint32_t max_size,
                                               uint32_t current_size,const float w) {
        if(current_size == 0) {
            acc[0] = w;
            return 1;
        }

        bool inserted = false;

        if(current_size < max_size) {
            acc[current_size * stride] = w;
            current_size += 1;
            inserted = true;
        } else if(w > acc[(current_size - 1) * stride]) {
            acc[(current_size - 1) * stride] = w;
            inserted = true;
        }

        if(!inserted) return current_size;

        for(int i = (int)current_size - 1;i >= 1;--i) {
            const float cur = acc[i * stride];
            const float prev = acc[(i - 1) * stride];

            if(cur > prev) {
                acc[i * stride] = prev;
                acc[(i - 1) * stride] = cur;
            } else {
                break;
            }
        }

        return current_size;
    }

    /// Must be launched with blockDim.x == FT_ESTIMATION_LANES (see FeatureTransformMaxOutputEstimation::launch_config).
    __global__ void feature_transform_max_output_float(const int16_t * __restrict__ qunits,
                                                       const int16_t * __restrict__ qbias,
                                                       const ft_estimation_group *groups,
                                                       float *block_stats,
                                                       const size_t num_groups,
                                                       const size_t no,
                                                       const size_t chunk_stride) {
        __shared__ float s_top[FT_ESTIMATION_MAX_TOP_K_TOTAL][FT_ESTIMATION_LANES];

        const uint32_t lane = threadIdx.x;
        size_t col = (size_t)blockIdx.x * FT_ESTIMATION_LANES + lane;

        if(col >= no) {  // out of range lanes duplicate the last column and never change the block max
            col = no - 1;
        }

        const int16_t *base = qunits + (size_t)blockIdx.y * chunk_stride * no;

        float sum = 0.0f;
        uint32_t slot_base = 0;

        for(size_t g = 0;g < num_groups;++g) {
            const ft_estimation_group group = groups[g];

            float *acc = &s_top[slot_base][lane];
            uint32_t current_size = 0;

            // consecutive lanes read consecutive columns of the same row, so every load is fully coalesced
            for(uint32_t r = 0;r < group.num_ranges;++r) {
                const size_t start = (size_t)group.ranges[r].start;
                const size_t len = group.ranges[r].len;

                for(size_t e = 0;e < len;++e) {
                    current_size = ft_top_k_insert(acc,FT_ESTIMATION_LANES,group.top_k,current_size,
                                                   (float)base[(start + e) * no + col]);
                }
            }

            for(uint32_t s = 0;s < current_size;++s) sum += acc[s * FT_ESTIMATION_LANES];

            slot_base += group.top_k;
        }

        sum += (float)qbias[col];

        float m = sum;
        for(int off = 16;off > 0;off >>= 1) m = fmaxf(m,__shfl_down_sync(0xffffffffu,m,off));

        if(lane == 0) block_stats[blockIdx.y * gridDim.x + blockIdx.x] = m;
    }

    /// Must be launched with a single block of up to 1024 threads (see ReduceMax::launch_config).
    __global__ void reduce_max_float(const float * __restrict__ input,const size_t len,float *output) {
        __shared__ float sred[32];

        float v = -INFINITY;
        for(size_t i = threadIdx.x;i < len;i += blockDim.x) {
            if(input[i] > v) v = input[i];
        }

        for(int off = 16;off > 0;off >>= 1) v = fmaxf(v,__shfl_down_sync(0xffffffffu,v,off));

        const uint32_t wid = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31;

        if(lane == 0) sred[wid] = v;
        __syncthreads();

        if(wid == 0) {
            float wv = (threadIdx.x < ((blockDim.x + 31) >> 5)) ? sred[threadIdx.x] : -INFINITY;
            for(int off = 16;off > 0;off >>= 1) wv = fmaxf(wv,__shfl_down_sync(0xffffffffu,wv,off));
            if(lane == 0) output[0] = wv;
        }
    }

    __global__ void feature_transform_quantizing_weights_float(const float * __restrict__ units,
                                                               const float * __restrict__ bias,
                                                               int16_t *qunits,
                                                               int16_t *qbias,
                                                               const size_t units_len,
                                                               const size_t bias_len,
                                                               const float scale) {
        for(size_t i = blockIdx.x * blockDim.x + threadIdx.x;i < units_len + bias_len;i += gridDim.x * blockDim.x) {
            if(i < units_len) {
                qunits[i] = (int16_t)fminf(fmaxf(units[i] * scale,-32768.0f),32767.0f);
            } else {
                const size_t j = i - units_len;

                qbias[j] = (int16_t)fminf(fmaxf(bias[j] * scale,-32768.0f),32767.0f);
            }
        }
    }

    // ---- quantized feature transform forward ------------------------------------------------------
    // CUDA port of DeviceFeatureTransformEvaluation<i8, Arr2<i16>, Arr<i16>> (src/device/simd.rs).
    // The weights and the bias are int16 and the accumulation is done in exact integer arithmetic,
    // so the result matches the CPU reference bit for bit regardless of evaluation order.
    // Backpropagation stays on the f32 kernels (transform_features_gradient_batch_float), so there
    // are no quantized gradient kernels here.

    /// Quantized forward propagation of the feature transformation layer specialized for HalfKP.
    /// One warp computes one output element: it strides over the active feature indexes of the
    /// king square row and reduces the gathered int16 weights into an exact int32 sum, then adds
    /// bias. The result is right-shifted by shift and stored saturating as int8, so this kernel
    /// fuses forward_feature_transform (DeviceFeatureTransformEvaluation<i8,...>) and
    /// forward_feature_transform_scaling of the CPU reference into a single pass.
    __global__ void forward_transform_features_batch_short(const size_t * __restrict__ indexes,
                                                           const size_t * __restrict__ boundaries,
                                                           const int16_t * __restrict__ units,
                                                           const int16_t * __restrict__ bias,
                                                           int8_t *output,
                                                           const size_t output_len,
                                                           const size_t batch_size,
                                                           const size_t shift) {
        const size_t index = blockIdx.x;

        const size_t batch_index = index / output_len;

        if (batch_index < batch_size) {
            size_t start_index = boundaries[batch_index];
            size_t end_index = boundaries[batch_index + 1];

            const size_t out_index = index - batch_index * output_len;

            int32_t acc = 0;

            const size_t tid = threadIdx.x;

            for (size_t i = tid; i < end_index - start_index; i += 32) {
                acc += (int32_t)units[indexes[start_index + i] * output_len + out_index];
            }

            acc += __shfl_down_sync(0xffffffff,acc,16);
            acc += __shfl_down_sync(0xffffffff,acc,8);
            acc += __shfl_down_sync(0xffffffff,acc,4);
            acc += __shfl_down_sync(0xffffffff,acc,2);
            acc += __shfl_down_sync(0xffffffff,acc,1);

            if (tid == 0 && index < batch_size * output_len) {
                int32_t v = (acc + (int32_t)bias[out_index]) >> shift;

                output[index] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
            }
        }
    }
}