// Stand-in for <ATen/cuda/CUDAContext.h> (syntax check only).
#pragma once
#include "../../cuda_stub.h"
namespace at { namespace cuda {
struct CUDAStream { operator cudaStream_t() const; cudaStream_t stream() const; };
CUDAStream getCurrentCUDAStream(int device = -1);
}}  // namespace at::cuda
