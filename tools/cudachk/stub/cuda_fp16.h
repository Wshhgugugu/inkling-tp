// Stand-in for <cuda_fp16.h> (syntax check only).
#pragma once
#include "cuda_stub.h"
struct __align__(2) __half { unsigned short x; __host__ __device__ __half() {} __host__ __device__ __half(float); __host__ __device__ operator float() const; };
struct __align__(4) __half2 { __half x, y; };
typedef __half half;
typedef __half2 half2;
__device__ __half __float2half(float);
__device__ __half __float2half_rn(float);
__device__ float __half2float(__half);
__device__ __half2 __floats2half2_rn(float, float);
__device__ __half2 __float2half2_rn(float);
__device__ float2 __half22float2(__half2);
__device__ float __low2float(__half2);
__device__ float __high2float(__half2);
__device__ __half2 __half2half2(__half);
__device__ __half2 __halves2half2(__half, __half);
__device__ __half __ushort_as_half(unsigned short);
__device__ unsigned short __half_as_ushort(__half);
__device__ __half2 __hsub2(__half2, __half2);
__device__ __half2 __hadd2(__half2, __half2);
__device__ __half2 __hmul2(__half2, __half2);
__device__ __half2 __hfma2(__half2, __half2, __half2);
__device__ __half __ldg(const __half*);
__device__ __half2 __ldg(const __half2*);
