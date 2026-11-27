// Stand-in for <torch/extension.h>: the host-side types the extension's wrappers use (syntax check only).
#pragma once
#include <stdint.h>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <initializer_list>
#include "../cuda_stub.h"
namespace c10 { struct Half { unsigned short x; }; }
namespace at { using Half = c10::Half; }
namespace torch {
enum ScalarType { kFloat32, kFloat, kFloat16, kHalf, kInt64, kInt32, kInt, kUInt8, kInt8, kBool };
struct TensorOptions {
    TensorOptions dtype(ScalarType) const;
};
struct Tensor {
    template <class T> T* data_ptr() const;
    void* data_ptr() const;
    int64_t numel() const;
    int64_t size(int64_t) const;
    int64_t dim() const;
    Tensor to(ScalarType) const;
    Tensor contiguous() const;
    Tensor view(std::initializer_list<int64_t>) const;
    TensorOptions options() const;
    ScalarType scalar_type() const;
    bool is_cuda() const;
};
Tensor empty(std::initializer_list<int64_t>, TensorOptions);
template <class F> F wrap_pybind_function(F f) { return f; }
}  // namespace torch
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw 0; } while (0)
