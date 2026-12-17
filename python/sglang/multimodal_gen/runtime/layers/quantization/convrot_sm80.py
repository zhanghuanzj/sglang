# SPDX-License-Identifier: Apache-2.0
"""A100 ConvRot quantization for the MiniMax H3 output projections."""

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import torch

# Cumulative per worker, like the H3 attention counters.
projection_calls = Counter()
_WIDTHS = (7168, 14336)


@functools.cache
def _quant_kernel():
    root = Path(__file__).resolve().parents[4]
    source = root / "kernels/jit/csrc/diffusion/convrot_sm80.cu"
    flags = (
        "-std=c++20",
        "-arch=sm_80",
        "--use_fast_math",
        "-O3",
        "--shared",
        "-Xcompiler=-fPIC",
    )
    key = hashlib.sha256(source.read_bytes() + repr(flags).encode()).hexdigest()[:20]
    cache = (
        Path(os.getenv("SGLANG_CACHE_DIR", "~/.cache/sglang")).expanduser() / "h3-sm80"
    )
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / f"convrot-{key}.so"
    if not target.exists():
        # Publish only a completed library when multiple workers start at once.
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / target.name
            subprocess.run(["nvcc", *flags, source, "-o", output], check=True)
            output.replace(target)

    kernel = ctypes.CDLL(str(target)).h3_quant
    ptr = ctypes.c_void_p
    kernel.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ptr]
    kernel.restype = ctypes.c_int
    return kernel


def _supported(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 8 == 0
        and x.size(1) in _WIDTHS
        and 0 < x.size(0) < 2**31
        and torch.cuda.get_device_capability(x.device) == (8, 0)
    )


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Caller validates row layout and selects the current CUDA device."""
    q = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((len(x), 1), device=x.device, dtype=torch.float32)
    err = _quant_kernel()(
        x.data_ptr(),
        q.data_ptr(),
        scale.data_ptr(),
        *x.shape,
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"H3 ConvRot CUDA launch failed with code {err}")
    return q, scale


def try_linear(x, weight, scale, bias, group_size) -> torch.Tensor | None:
    """Return None to delegate unsupported shapes and layouts to comfy_kitchen."""
    if (
        group_size != 256
        or bias is not None
        or not _supported(x)
        or x.size(0) < 4096
        or weight.shape != (5376, x.size(1))
        or weight.dtype != torch.int8
        or weight.device != x.device
        or scale.device != x.device
        or not weight.is_contiguous()
        or not scale.is_contiguous()
        or scale.dtype != torch.float32
        or scale.shape != (5376, 1)
    ):
        return None

    from comfy_kitchen.backends.cuda import _C
    from comfy_kitchen.backends.cuda import _wrap_for_dlpack as wrap

    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        q, xs = _quantize(x)
        out = x.new_empty((len(x), len(weight)))
        ok = _C.cutlass_int8_dequant(
            wrap(q),
            wrap(weight),
            wrap(xs),
            wrap(scale),
            wrap(out.new_empty(0)),
            wrap(out),
            2,
            torch.cuda.current_stream().cuda_stream,
        )
        if not ok:
            return None
    projection_calls[f"convrot_{x.size(1)}_{weight.size(0)}"] += 1
    return out
