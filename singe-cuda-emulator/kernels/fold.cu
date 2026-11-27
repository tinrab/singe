// Reductions for the GPU backend's NCCL collectives.
// Each kernel folds one input per rank in rank order with the arithmetic of `src/nccl/reduce.rs`, so results match the PTX backend bit for bit:
// integers wrap, half types widen to float for each step and round back after it, and an average divides once at the end.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

enum Operator : unsigned { SUM = 0, PRODUCT = 1, MAX = 2, MIN = 3, AVERAGE = 4, SCALED_SUM = 5 };

template <typename T, typename Unsigned, unsigned long long Max>
struct Integer {
    using Value = T;

    static __device__ T add(T a, T b) { return (T)(Unsigned)((Unsigned)a + (Unsigned)b); }

    static __device__ T multiply(T a, T b) { return (T)(Unsigned)((Unsigned)a * (Unsigned)b); }

    static __device__ T maximum(T a, T b) { return a > b ? a : b; }

    static __device__ T minimum(T a, T b) { return a < b ? a : b; }

    // A count beyond the type's range exceeds every value's magnitude, so the quotient is zero.
    static __device__ T divide(T a, unsigned count) { return (unsigned long long)count > Max ? (T)0 : (T)(a / (T)count); }
};

struct F32 {
    using Value = float;

    static __device__ float add(float a, float b) { return __fadd_rn(a, b); }

    static __device__ float multiply(float a, float b) { return __fmul_rn(a, b); }

    static __device__ float maximum(float a, float b) { return fmaxf(a, b); }

    static __device__ float minimum(float a, float b) { return fminf(a, b); }

    static __device__ float divide(float a, unsigned count) { return __fdiv_rn(a, (float)count); }
};

struct F64 {
    using Value = double;

    static __device__ double add(double a, double b) { return __dadd_rn(a, b); }

    static __device__ double multiply(double a, double b) { return __dmul_rn(a, b); }

    static __device__ double maximum(double a, double b) { return fmax(a, b); }

    static __device__ double minimum(double a, double b) { return fmin(a, b); }

    static __device__ double divide(double a, unsigned count) { return __ddiv_rn(a, (double)count); }
};

struct F16 {
    using Value = __half;

    static __device__ float wide(__half a) { return __half2float(a); }

    static __device__ __half narrow(float a) { return __float2half_rn(a); }

    static __device__ __half add(__half a, __half b) { return narrow(__fadd_rn(wide(a), wide(b))); }

    static __device__ __half multiply(__half a, __half b) { return narrow(__fmul_rn(wide(a), wide(b))); }

    static __device__ __half maximum(__half a, __half b) { return narrow(fmaxf(wide(a), wide(b))); }

    static __device__ __half minimum(__half a, __half b) { return narrow(fminf(wide(a), wide(b))); }

    static __device__ __half divide(__half a, unsigned count) { return narrow(__fdiv_rn(wide(a), (float)count)); }
};

struct Bf16 {
    using Value = __nv_bfloat16;

    static __device__ float wide(__nv_bfloat16 a) { return __bfloat162float(a); }

    static __device__ __nv_bfloat16 narrow(float a) { return __float2bfloat16_rn(a); }

    static __device__ __nv_bfloat16 add(__nv_bfloat16 a, __nv_bfloat16 b) { return narrow(__fadd_rn(wide(a), wide(b))); }

    static __device__ __nv_bfloat16 multiply(__nv_bfloat16 a, __nv_bfloat16 b) { return narrow(__fmul_rn(wide(a), wide(b))); }

    static __device__ __nv_bfloat16 maximum(__nv_bfloat16 a, __nv_bfloat16 b) { return narrow(fmaxf(wide(a), wide(b))); }

    static __device__ __nv_bfloat16 minimum(__nv_bfloat16 a, __nv_bfloat16 b) { return narrow(fminf(wide(a), wide(b))); }

    static __device__ __nv_bfloat16 divide(__nv_bfloat16 a, unsigned count) { return narrow(__fdiv_rn(wide(a), (float)count)); }
};

// Folds element `index` of `ranks` inputs, `stride` bytes apart and starting `offset` bytes in, scaling each by its rank's scalar for a scaled sum.
// The scalars sit 8 bytes apart.
template <typename A>
__device__ void fold(const char* inputs, uint64_t stride, uint64_t offset, unsigned ranks, const char* scalars, unsigned op,
                     char* output, uint64_t count) {
    using T = typename A::Value;
    for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; index < count; index += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t at = offset + index * sizeof(T);
        T result = *(const T*)(inputs + at);
        if (op == SCALED_SUM) {
            result = A::multiply(result, *(const T*)scalars);
        }
        for (unsigned rank = 1; rank < ranks; rank++) {
            T value = *(const T*)(inputs + rank * stride + at);
            switch (op) {
                case SCALED_SUM:
                    result = A::add(result, A::multiply(value, *(const T*)(scalars + rank * 8)));
                    break;
                case SUM:
                case AVERAGE:
                    result = A::add(result, value);
                    break;
                case PRODUCT:
                    result = A::multiply(result, value);
                    break;
                case MAX:
                    result = A::maximum(result, value);
                    break;
                case MIN:
                    result = A::minimum(result, value);
                    break;
            }
        }
        if (op == AVERAGE) {
            result = A::divide(result, ranks);
        }
        *(T*)(output + index * sizeof(T)) = result;
    }
}

#define FOLD(name, arithmetic)                                                                                                   \
    extern "C" __global__ void name(const char* inputs, uint64_t stride, uint64_t offset, unsigned ranks, const char* scalars, \
                                    unsigned op, char* output, uint64_t count) {                                               \
        fold<arithmetic>(inputs, stride, offset, ranks, scalars, op, output, count);                                            \
    }

using I8 = Integer<int8_t, uint8_t, INT8_MAX>;
using U8 = Integer<uint8_t, uint8_t, UINT8_MAX>;
using I32 = Integer<int32_t, uint32_t, INT32_MAX>;
using U32 = Integer<uint32_t, uint32_t, UINT32_MAX>;
using I64 = Integer<int64_t, uint64_t, INT64_MAX>;
using U64 = Integer<uint64_t, uint64_t, UINT64_MAX>;

FOLD(fold_i8, I8)
FOLD(fold_u8, U8)
FOLD(fold_i32, I32)
FOLD(fold_u32, U32)
FOLD(fold_i64, I64)
FOLD(fold_u64, U64)
FOLD(fold_f16, F16)
FOLD(fold_f32, F32)
FOLD(fold_f64, F64)
FOLD(fold_bf16, Bf16)
