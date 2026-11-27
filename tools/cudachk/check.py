"""Write the extension's .cu and .cpp the way load_inline would, for a clang syntax check (no CUDA SDK needed):
python tools/cudachk/check.py PKG_ROOT OUT_DIR, then
clang++ -x cuda --cuda-gpu-arch=sm_75 -nocudainc -nocudalib -fsyntax-only -Itools/cudachk/stub -std=c++17 OUT_DIR/ext.cu
"""
import os
import sys

sys.path.insert(0, sys.argv[1])
try:
    import torch  # noqa: F401
except ImportError:  # only the CUDA source strings are needed: a stand-in module will do
    import types
    from unittest import mock
    fake = types.ModuleType("torch")
    fake.__getattr__ = lambda name: mock.MagicMock()
    sys.modules["torch"] = fake
    for sub in ("torch.nn", "torch.nn.functional", "torch.distributed", "torch.utils", "torch.utils.cpp_extension"):
        m = types.ModuleType(sub)
        m.__getattr__ = lambda name: mock.MagicMock()
        sys.modules[sub] = m
from inkling_tp import cuda_ops  # noqa: E402
from inkling_tp.fused_cuda import FUSED_FUNCS  # noqa: E402
from inkling_tp.spec_cuda import SPEC_FUNCS  # noqa: E402

out = sys.argv[2]
cu = cuda_ops.CUDA + cuda_ops.FUSED_CUDA + cuda_ops.SPEC_CUDA
cpp = cuda_ops.CPP + cuda_ops.FUSED_CPP + cuda_ops.SPEC_CPP
funcs = ["moe_decode", "attn_decode", "deq_experts", "ar_register", "ar_run"] + FUSED_FUNCS + SPEC_FUNCS
from inkling_tp import draft_cuda  # noqa: E402
cu += draft_cuda.DRAFT_CUDA
cpp += draft_cuda.DRAFT_CPP
funcs += draft_cuda.DRAFT_FUNCS
open(os.path.join(out, "ext.cu"), "w").write('#include "cuda_stub.h"\n' + cu)
binds = "\n".join(f'm.def("{f}", torch::wrap_pybind_function({f}), "{f}");' for f in funcs)
open(os.path.join(out, "ext.cpp"), "w").write(cpp + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + binds + "\n}\n")
print("wrote", len(funcs), "functions")
