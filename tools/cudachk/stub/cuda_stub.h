// Minimal CUDA declarations so clang can type-check CUDA sources without the CUDA SDK (syntax check only).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __align__(n) __attribute__((aligned(n)))
struct uint3 { unsigned x, y, z; };
struct dim3 { unsigned x, y, z; __host__ __device__ dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
#include <__clang_cuda_builtin_vars.h>
struct __align__(8) uint2 { unsigned x, y; };
struct __align__(16) uint4 { unsigned x, y, z, w; };
struct __align__(8) float2 { float x, y; };
struct __align__(16) float4 { float x, y, z, w; };
__host__ __device__ uint2 make_uint2(unsigned, unsigned);
__host__ __device__ uint4 make_uint4(unsigned, unsigned, unsigned, unsigned);
__host__ __device__ float4 make_float4(float, float, float, float);
__host__ __device__ float2 make_float2(float, float);
typedef struct CUstream_st* cudaStream_t;
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaHostRegisterMapped = 2, cudaHostRegisterPortable = 1 };
cudaError_t cudaHostRegister(void*, size_t, unsigned);
cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned);
const char* cudaGetErrorString(cudaError_t);
extern "C" int cudaConfigureCall(dim3, dim3, size_t = 0, cudaStream_t = 0);
extern "C" unsigned __cudaPushCallConfiguration(dim3, dim3, size_t = 0, void* = 0);
__device__ void __syncthreads();
__device__ void __threadfence_system();
__device__ void __threadfence();
__device__ float __shfl_xor_sync(unsigned, float, int, int = 32);
__device__ int __shfl_xor_sync(unsigned, int, int, int = 32);
__device__ float __shfl_sync(unsigned, float, int, int = 32);
__device__ int __shfl_sync(unsigned, int, int, int = 32);
__device__ uint4 __ldg(const uint4*);
__device__ unsigned short __ldg(const unsigned short*);
__device__ unsigned char __ldg(const unsigned char*);
__device__ float __ldg(const float*);
__device__ float __expf(float);
__device__ float __int_as_float(int);
__device__ float tanhf(float);
__device__ float expf(float);
__device__ float logf(float);
__device__ float sqrtf(float);
__device__ float rsqrtf(float);
__device__ float fminf(float, float);
__device__ float fmaxf(float, float);
__device__ int min(int, int);
__device__ long long min(long long, long long);
__device__ int max(int, int);
__device__ float __ldcg(const float*);
__device__ double __ldcg(const double*);
__device__ int64_t __ldcg(const int64_t*);
__device__ long __ldcg(const long*);
__device__ long long __ldcg(const long long*);
__device__ int atomicAdd(int*, int);
__device__ double pow(double, double);
__device__ double exp(double);
__device__ void sincos(double, double*, double*);
__device__ int __ldcg(const int*);
__device__ unsigned __byte_perm(unsigned, unsigned, unsigned);
__device__ uint2 __ldg(const uint2*);
__device__ uint4 __ldcs(const uint4*);
__device__ uint2 __ldcs(const uint2*);
__device__ unsigned short __ldcs(const unsigned short*);
__device__ unsigned char __ldcs(const unsigned char*);
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
cudaError_t cudaGetDevice(int*);
cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
struct __align__(16) int4 { int x, y, z, w; };
struct int2 { int x, y; };
__host__ __device__ int2 make_int2(int, int);
__device__ int __dp4a(int, int, int);
__device__ unsigned __dp4a(unsigned, unsigned, unsigned);
__device__ float4 __ldcg(const float4*);
__device__ uint4 __ldcg(const uint4*);
__device__ void __syncwarp(unsigned = 0xffffffffu);
typedef struct { char reserved[64]; } cudaIpcMemHandle_t;
#define cudaIpcMemLazyEnablePeerAccess 1
cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t*, void*);
cudaError_t cudaIpcOpenMemHandle(void**, cudaIpcMemHandle_t, unsigned);
cudaError_t cudaMalloc(void**, size_t);
cudaError_t cudaMemset(void*, int, size_t);
__device__ float __shfl_down_sync(unsigned, float, unsigned, int = 32);
__device__ unsigned __ballot_sync(unsigned, int);
__device__ int __popc(unsigned);
__device__ size_t __cvta_generic_to_shared(const void*);
__device__ float __fadd_rn(float, float);
__device__ float __fmul_rn(float, float);
__device__ int __ldg(const int*);
enum cudaFuncAttribute { cudaFuncAttributePreferredSharedMemoryCarveout = 9, cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
template <class T> cudaError_t cudaFuncSetAttribute(T*, cudaFuncAttribute, int);
struct cudaFuncAttributes { int numRegs; size_t sharedSizeBytes; int maxThreadsPerBlock; };
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*, const void*);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int*, const void*, int, size_t);
typedef struct CUevent_st* cudaEvent_t;
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = 0);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
#ifndef INFINITY
#define INFINITY __builtin_inff()
#endif
__device__ float exp2f(float);
__device__ float fmaf(float, float, float);
__device__ int __any_sync(unsigned, int);
__device__ long long max(long long, long long);
typedef struct { char reserved[64]; } cudaIpcEventHandle_t;
enum { cudaEventDisableTiming = 2, cudaEventInterprocess = 4, cudaStreamNonBlocking = 1 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned);
cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t*, cudaEvent_t);
cudaError_t cudaIpcOpenEventHandle(cudaEvent_t*, cudaIpcEventHandle_t);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned);
cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned);
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t cudaGetLastError();
template <class T> cudaError_t cudaMemcpyToSymbol(const T&, const void*, size_t, size_t = 0, cudaMemcpyKind = cudaMemcpyHostToDevice);
// round 17: the decision kernels
__device__ double __longlong_as_double(long long);
__device__ unsigned __ldcg(const unsigned*);
__device__ unsigned long long __ldcg(const unsigned long long*);
__device__ double ceil(double);
__device__ unsigned long long __shfl_xor_sync(unsigned, unsigned long long, int, int = 32);
__device__ unsigned __shfl_xor_sync(unsigned, unsigned, int, int = 32);
__device__ unsigned long long __shfl_up_sync(unsigned, unsigned long long, unsigned, int = 32);
__device__ unsigned __shfl_up_sync(unsigned, unsigned, unsigned, int = 32);
__device__ unsigned long long __shfl_sync(unsigned, unsigned long long, int, int = 32);
__device__ unsigned __shfl_sync(unsigned, unsigned, int, int = 32);
__device__ unsigned atomicAdd(unsigned*, unsigned);
__device__ unsigned long long atomicAdd(unsigned long long*, unsigned long long);
__device__ unsigned long long atomicMax(unsigned long long*, unsigned long long);
__device__ int __ffs(unsigned);
__device__ unsigned long long __umul64hi(unsigned long long, unsigned long long);
// (rebuilt after a temp cleanup) more intrinsics the sources use
__device__ int __float2int_rn(float);
__device__ float fabsf(float);
__device__ unsigned __float_as_uint(float);
__device__ float __uint_as_float(unsigned);
__device__ int __float_as_int(float);
__device__ void __nanosleep(unsigned);
__device__ long long clock64();
__device__ float __fdividef(float, float);
__device__ float __frcp_rn(float);
__device__ float __saturatef(float);
__device__ float log1pf(float);
__device__ float powf(float, float);
__device__ float floorf(float);
__device__ float ceilf(float);
__device__ float roundf(float);
__device__ float truncf(float);
__device__ float sinf(float);
__device__ float cosf(float);
__device__ void sincosf(float, float*, float*);
__device__ unsigned __ldcv(const unsigned*);
__device__ unsigned min(unsigned, unsigned);
__device__ unsigned max(unsigned, unsigned);
__device__ float __shfl_up_sync(unsigned, float, unsigned, int = 32);
__device__ int __shfl_up_sync(unsigned, int, unsigned, int = 32);
__device__ int __shfl_down_sync(unsigned, int, unsigned, int = 32);
__device__ int atomicExch(int*, int);
__device__ unsigned atomicExch(unsigned*, unsigned);
__device__ int atomicCAS(int*, int, int);
__device__ float atomicAdd(float*, float);
__device__ int atomicSub(int*, int);
__device__ int atomicMax(int*, int);
__device__ unsigned __activemask();
__device__ int __clz(int);
__device__ unsigned __brev(unsigned);
__device__ int __mul24(int, int);
__device__ long long __double_as_longlong(double);
cudaError_t cudaDeviceSynchronize();
// Round 19
__device__ unsigned __match_any_sync(unsigned, long long);
__device__ unsigned __match_any_sync(unsigned, unsigned long long);
__device__ unsigned __match_any_sync(unsigned, int);
__device__ unsigned __match_any_sync(unsigned, unsigned);
__device__ unsigned short __ldcg(const unsigned short*);
__device__ unsigned char __ldcg(const unsigned char*);
__device__ unsigned __ldg(const unsigned*);
