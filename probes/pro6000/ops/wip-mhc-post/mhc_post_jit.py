"""Zero-shared-memory 256-bit JIT CUDA kernel for MHC post-layer residual mix (hc = 4)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_SUPPORTED_HC = 4
_ELEMS_PER_THREAD = 16  # 16 x bf16 = 32 bytes (256-bit)
_VEC_ALIGN_BYTES = 32
_WEIGHT_ALIGN_BYTES = 16


@cache_once
def _jit_mhc_post_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "mhc_post_hc4",
        *args,
        cuda_files=["layernorm/mhc_post_jit.cuh"],
        cuda_wrappers=[
            ("mhc_post_hc4", f"MhcPostKernel<{args}>::run"),
        ],
    )


@cache_once
def can_use_jit_mhc_post() -> bool:
    if is_hip_runtime():
        return False
    try:
        _jit_mhc_post_module()
        return True
    except Exception as e:
        logger.warning(f"Failed to load mhc_post JIT kernel: {e}")
        return False


def _normalize_post(post: torch.Tensor, num_tokens: int) -> torch.Tensor | None:
    if post.ndim == 3 and post.shape == (num_tokens, _SUPPORTED_HC, 1):
        return post.squeeze(-1)
    if post.ndim == 2 and post.shape == (num_tokens, _SUPPORTED_HC):
        return post
    return None


def is_jit_mhc_post_supported(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    out: torch.Tensor | None = None,
) -> bool:
    """Metadata-only check (no device sync) for the JIT hc=4 mhc_post path."""
    if not (
        x.is_cuda
        and residual.is_cuda
        and post_layer_mix.is_cuda
        and comb_res_mix.is_cuda
    ):
        return False
    if x.ndim != 2 or residual.ndim != 3 or comb_res_mix.ndim != 3:
        return False
    num_tokens, hidden_size = x.shape
    if (
        residual.shape != (num_tokens, _SUPPORTED_HC, hidden_size)
        or comb_res_mix.shape != (num_tokens, _SUPPORTED_HC, _SUPPORTED_HC)
        or hidden_size <= 0
        or hidden_size % _ELEMS_PER_THREAD != 0
    ):
        return False
    post_2d = _normalize_post(post_layer_mix, num_tokens)
    if post_2d is None:
        return False
    if not (
        x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and post_2d.dtype == torch.float32
        and comb_res_mix.dtype == torch.float32
    ):
        return False
    if not (
        x.is_contiguous()
        and residual.is_contiguous()
        and post_2d.is_contiguous()
        and comb_res_mix.is_contiguous()
    ):
        return False
    if not (
        x.data_ptr() % _VEC_ALIGN_BYTES == 0
        and residual.data_ptr() % _VEC_ALIGN_BYTES == 0
        and post_2d.data_ptr() % _WEIGHT_ALIGN_BYTES == 0
        and comb_res_mix.data_ptr() % _WEIGHT_ALIGN_BYTES == 0
    ):
        return False
    if out is not None:
        if not (
            out.is_cuda
            and out.dtype == torch.bfloat16
            and out.shape == residual.shape
            and out.is_contiguous()
            and out.data_ptr() % _VEC_ALIGN_BYTES == 0
        ):
            return False
    return can_use_jit_mhc_post()


def mhc_post_jit(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute the zero-smem 256-bit CUDA JIT mhc_post kernel (supports in-place out=residual)."""
    num_tokens = x.shape[0]
    post_2d = _normalize_post(post_layer_mix, num_tokens)
    assert post_2d is not None, f"Unexpected post_layer_mix shape: {post_layer_mix.shape}"
    if out is None:
        out = torch.empty_like(residual)
    if num_tokens == 0 or x.shape[1] == 0:
        return out
    _jit_mhc_post_module().mhc_post_hc4(x, residual, post_2d, comb_res_mix, out)
    return out
