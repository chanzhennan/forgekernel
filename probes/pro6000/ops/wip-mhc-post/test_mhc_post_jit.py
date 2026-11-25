"""Unit tests for the zero-shared-memory 256-bit JIT CUDA mhc_post kernel."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

try:
    from sglang.kernels.ops.layernorm.mhc import mhc_post
    from sglang.kernels.ops.layernorm.mhc_post_jit import (
        can_use_jit_mhc_post,
        is_jit_mhc_post_supported,
        mhc_post_jit,
    )

    HAS_KERNELS = True
except ImportError:
    HAS_KERNELS = False

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _skip_if_unavailable():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.version.hip:
        pytest.skip("mhc_post JIT kernel is CUDA-specific")
    if not HAS_KERNELS:
        pytest.skip("mhc_post_jit not importable")
    if not can_use_jit_mhc_post():
        pytest.skip("mhc_post JIT kernel unavailable / failed to compile")


def _torch_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Exact fp32 reference matching mhc_post_tilelang:
    out[n, j, h] = bf16(post[n, j] * x[n, h] + sum_i comb[n, i, j] * residual[n, i, h]).
    """
    p = post.squeeze(-1) if post.ndim == 3 else post
    x_f = x.float()
    r_f = residual.float()
    out_f = p.unsqueeze(-1) * x_f.unsqueeze(1) + torch.einsum("nij,nih->njh", comb, r_f)
    return out_f.to(torch.bfloat16)


def _make_inputs(
    num_tokens: int,
    hidden_size: int,
    hc: int = 4,
    post_3d: bool = False,
    seed: int = 0,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((num_tokens, hidden_size), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
    residual = (
        torch.randn((num_tokens, hc, hidden_size), device="cuda", dtype=torch.bfloat16, generator=gen)
        * 0.5
    )
    post = torch.rand((num_tokens, hc), device="cuda", dtype=torch.float32, generator=gen) * 2.0
    if post_3d:
        post = post.unsqueeze(-1)
    comb = torch.rand((num_tokens, hc, hc), device="cuda", dtype=torch.float32, generator=gen)
    comb = comb / comb.sum(dim=-1, keepdim=True)
    return x, residual, post, comb


@pytest.mark.parametrize("num_tokens", [1, 8, 64, 384, 512, 2048, 4096])
@pytest.mark.parametrize("hidden_size", [128, 4096, 5120, 7168])
def test_mhc_post_jit_matches_torch_ref(num_tokens, hidden_size):
    _skip_if_unavailable()
    x, residual, post, comb = _make_inputs(num_tokens, hidden_size, seed=num_tokens * 31 + hidden_size)
    assert is_jit_mhc_post_supported(x, residual, post, comb)

    out_jit = mhc_post_jit(x, residual, post, comb)
    out_ref = _torch_ref(x, residual, post, comb)
    torch.cuda.synchronize()

    assert out_jit.shape == out_ref.shape and out_jit.dtype == torch.bfloat16
    diff = (out_jit.float() - out_ref.float()).abs()
    # Allow at most 1 bf16 ULP due to FMA vs unfused mul+add rounding
    ref_ulp = torch.nextafter(
        out_ref.abs(), torch.full_like(out_ref, float("inf"))
    ).float() - out_ref.abs().float()
    max_allowed = torch.clamp(ref_ulp, min=1e-5)
    assert torch.all(diff <= max_allowed), (
        f"max_abs={diff.max().item()}, max_allowed_at_worst={max_allowed[diff.argmax()].item()}"
    )


@pytest.mark.parametrize("num_tokens", [1, 64, 512])
@pytest.mark.parametrize("post_3d", [False, True])
def test_mhc_post_entry_matches_tilelang(monkeypatch, num_tokens, post_3d):
    _skip_if_unavailable()
    import sglang.kernels.ops.layernorm.mhc as mhc_mod

    monkeypatch.setattr(mhc_mod, "is_dsa_prefill_cp_interleave", lambda: False)
    x, residual, post, comb = _make_inputs(num_tokens, 5120, post_3d=post_3d, seed=100 + num_tokens)

    prev = envs.SGLANG_MHC_JIT_POST.get()
    try:
        envs.SGLANG_MHC_JIT_POST.set(True)
        out_jit = mhc_post(x, residual, post, comb)
        envs.SGLANG_MHC_JIT_POST.set(False)
        out_tl = mhc_post(x, residual, post, comb)
    finally:
        envs.SGLANG_MHC_JIT_POST.set(prev)
    torch.cuda.synchronize()

    diff = (out_jit.float() - out_tl.float()).abs()
    tl_ulp = torch.nextafter(
        out_tl.abs(), torch.full_like(out_tl, float("inf"))
    ).float() - out_tl.abs().float()
    max_allowed = torch.clamp(tl_ulp, min=1e-5)
    assert torch.all(diff <= max_allowed), f"JIT vs TileLang max_abs={diff.max().item()}"


def test_mhc_post_jit_inplace_and_zero_tokens():
    _skip_if_unavailable()
    # Zero tokens: no-op, returns empty tensor
    x0, r0, p0, c0 = _make_inputs(0, 5120, seed=7)
    out0 = mhc_post_jit(x0, r0, p0, c0)
    torch.cuda.synchronize()
    assert out0.shape == (0, 4, 5120)

    # In-place out=residual must match out-of-place bit-exactly
    x, residual, post, comb = _make_inputs(64, 5120, seed=42)
    out_oop = mhc_post_jit(x, residual, post, comb)
    res_inplace = residual.clone()
    out_ip = mhc_post_jit(x, res_inplace, post, comb, out=res_inplace)
    torch.cuda.synchronize()
    assert out_ip.data_ptr() == res_inplace.data_ptr()
    assert torch.equal(out_ip, out_oop)


def test_mhc_post_jit_unsupported_guards():
    _skip_if_unavailable()
    # hc != 4
    x, r2, p2, c2 = _make_inputs(16, 128, hc=2, seed=1)
    assert not is_jit_mhc_post_supported(x, r2, p2, c2)

    # H % 16 != 0
    x_bad, r_bad, p_bad, c_bad = _make_inputs(16, 136, hc=4, seed=2)
    assert not is_jit_mhc_post_supported(x_bad, r_bad, p_bad, c_bad)

    # Misaligned base pointer (2-byte offset breaks 32-byte alignment)
    x_al, r_al, p_al, c_al = _make_inputs(16, 144, hc=4, seed=3)
    x_mis = x_al[:, 1:129]  # non-contiguous and misaligned
    assert not is_jit_mhc_post_supported(x_mis, r_al[:, :, :128].contiguous(), p_al, c_al)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
