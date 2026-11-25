"""SM120 Split-D fused mHC sublayer boundary + JIT register-resident Sinkhorn.

Extends ``sglang.srt.layers.fused_hc_boundary`` with a 2D ``(M_blocks, SPLIT_D)``
grid so that small and medium prefill/decode batches (T = 64..4096) saturate
RTX PRO 6000's 188 SMs, then finalizes RMSNorm across D-slices (when SPLIT_D > 1)
and runs the SM120 register-resident JIT ``hc_mix_reduce_sinkhorn_jit`` kernel.

Numerics:
- ``h`` is bit-exact with ``mhc_post_tilelang`` (``max_abs = 0.0``).
- ``y`` matches ``RMSNorm(hc_combine(h, pre_prev))`` within 1 BF16 ULP.
- ``pre, post_next, comb_next`` match the unfused DeepGEMM + Sinkhorn path
  within ~1e-5 (same TF32-rounded split-BF16 MMA as ``fused_hc_boundary.py``).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.srt.layers.fused_hc_boundary import split_mix_weight


@triton.jit
def _fused_hc_boundary_split_d_kernel(
    x_ptr,
    res_ptr,
    post_ptr,
    comb_ptr,
    pre_ptr,
    wn_ptr,
    w2_ptr,
    h_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    part_ysq_ptr,
    M,
    norm_eps,
    sx,
    sr_m,
    sr_k,
    sp_m,
    sp_k,
    sc_m,
    sc_j,
    sc_k,
    sq_m,
    sq_k,
    D: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_D: tl.constexpr,
    H_STORE_CACHE: tl.constexpr,
    COMPUTE_MIX: tl.constexpr,
):
    K: tl.constexpr = 4 * D
    D_SLICE: tl.constexpr = D // SPLIT_D
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    sd = tl.program_id(1)
    d_start = sd * D_SLICE
    rmask = rows < M
    r64 = rows.to(tl.int64)
    m2 = rmask[:, None]

    pp = post_ptr + r64 * sp_m
    cp = comb_ptr + r64 * sc_m
    qp = pre_ptr + r64 * sq_m
    x_row = x_ptr + r64[:, None] * sx
    r_row = res_ptr + r64[:, None] * sr_m
    h_row = h_ptr + r64[:, None] * K
    y_row = y_ptr + r64[:, None] * D

    NW: tl.constexpr = 2 * MIX_PAD
    nw = tl.arange(0, NW)
    acc = tl.zeros([BLOCK_M, NW], dtype=tl.float32)
    sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    ysq = tl.zeros([BLOCK_M], dtype=tl.float32)

    for d_off in range(0, D_SLICE, BLOCK_D):
        offs_d = d_start + d_off + tl.arange(0, BLOCK_D)
        od = offs_d[None, :]
        xv = tl.load(x_row + od, mask=m2, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        r0 = tl.load(r_row + od, mask=m2, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        r1 = tl.load(
            r_row + sr_k + od, mask=m2, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        r2 = tl.load(
            r_row + 2 * sr_k + od, mask=m2, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        r3 = tl.load(
            r_row + 3 * sr_k + od, mask=m2, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)

        yacc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        tacc = tl.zeros([BLOCK_M, NW], dtype=tl.float32)

        for k in tl.static_range(4):
            hk = libdevice.mul_rn(
                tl.load(cp + k * sc_k, mask=rmask, other=0.0)[:, None], r0
            )
            hk = tl.fma(tl.load(pp + k * sp_k, mask=rmask, other=0.0)[:, None], xv, hk)
            hk = tl.fma(
                tl.load(cp + sc_j + k * sc_k, mask=rmask, other=0.0)[:, None], r1, hk
            )
            hk = tl.fma(
                tl.load(cp + 2 * sc_j + k * sc_k, mask=rmask, other=0.0)[:, None],
                r2,
                hk,
            )
            hk = tl.fma(
                tl.load(cp + 3 * sc_j + k * sc_k, mask=rmask, other=0.0)[:, None],
                r3,
                hk,
            )
            hb = hk.to(tl.bfloat16)
            tl.store(h_row + k * D + od, hb, mask=m2, cache_modifier=H_STORE_CACHE)
            hf = hb.to(tl.float32)
            yacc = tl.fma(
                tl.load(qp + k * sq_k, mask=rmask, other=0.0)[:, None], hf, yacc
            )
            if COMPUTE_MIX:
                sq += tl.sum(hf * hf, axis=1)
                kd = (k * D + offs_d)[:, None]
                wt = tl.load(
                    w2_ptr + nw[None, :] * K + kd, eviction_policy="evict_last"
                )
                tacc = tl.dot(hb, wt, tacc)

        acc += tacc
        yb = yacc.to(tl.bfloat16)
        tl.store(y_row + od, yb, mask=m2, eviction_policy="evict_last")
        yf = yb.to(tl.float32)
        ysq += tl.sum(yf * yf, axis=1)

    # Combine hi + lo halves in FP32 so each D-slice emits 1 slice (instead of 2)
    # to part_mix[SPLIT_D, M, MIX] and part_sq[SPLIT_D, M].
    acc_sum = tl.sum(tl.reshape(acc, (BLOCK_M, 2, MIX_PAD)), axis=1)
    n_idx = tl.arange(0, MIX_PAD)[None, :]
    mix_dst = (sd.to(tl.int64) * M + r64[:, None]) * MIX + n_idx
    tl.store(part_mix_ptr + mix_dst, acc_sum, mask=m2 & (n_idx < MIX))
    tl.store(part_sq_ptr + sd.to(tl.int64) * M + r64, sq, mask=rmask)

    if SPLIT_D == 1:
        rstd = tl.math.rsqrt(ysq / D + norm_eps)
        tl.debug_barrier()
        for d_off in range(0, D, BLOCK_D):
            offs_d = d_off + tl.arange(0, BLOCK_D)
            yf = tl.load(
                y_row + offs_d[None, :],
                mask=m2,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            wn = tl.load(wn_ptr + offs_d).to(tl.float32)
            tl.store(
                y_row + offs_d[None, :],
                ((yf * rstd[:, None]) * wn[None, :]).to(tl.bfloat16),
                mask=m2,
            )
    else:
        tl.store(part_ysq_ptr + sd.to(tl.int64) * M + r64, ysq, mask=rmask)


@triton.jit
def _rmsnorm_finalize_split_d_kernel(
    y_ptr,
    part_ysq_ptr,
    wn_ptr,
    M,
    norm_eps,
    D: tl.constexpr,
    SPLIT_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    d_block = tl.program_id(1)
    rmask = rows < M
    r64 = rows.to(tl.int64)
    m2 = rmask[:, None]

    ysq = tl.zeros([BLOCK_M], dtype=tl.float32)
    for sd in tl.static_range(SPLIT_D):
        ysq += tl.load(part_ysq_ptr + sd * M + r64, mask=rmask, other=0.0)
    rstd = tl.math.rsqrt(ysq / D + norm_eps)

    offs_d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = offs_d < D
    wn = tl.load(wn_ptr + offs_d, mask=dmask, other=0.0).to(tl.float32)
    y_row = y_ptr + r64[:, None] * D + offs_d[None, :]
    yf = tl.load(y_row, mask=m2 & dmask[None, :], other=0.0).to(tl.float32)
    out = ((yf * rstd[:, None]) * wn[None, :]).to(tl.bfloat16)
    tl.store(y_row, out, mask=m2 & dmask[None, :])


def select_sm120_split_d_config(t: int, d: int) -> Tuple[int, int, int, int, int]:
    """Return (split_d, block_m, block_d, num_warps, num_stages) tuned for PRO 6000 (188 SMs)."""
    # Empirically tuned on PRO 6000 (SM120) for D=5120 (80 x 64-elem tiles):
    # T<=128 -> sd=20, T<=512 -> sd=10, T<=1536 -> sd=8, T>1536 -> sd=2.
    if t <= 128:
        split_d, block_m, block_d, num_warps, num_stages = 20, 16, 64, 4, 3
    elif t <= 512:
        split_d, block_m, block_d, num_warps, num_stages = 10, 16, 64, 4, 3
    elif t <= 1536:
        split_d, block_m, block_d, num_warps, num_stages = 8, 16, 64, 4, 3
    else:
        split_d, block_m, block_d, num_warps, num_stages = 2, 16, 64, 4, 3

    # Fallback to largest valid divisor <= split_d if D is not divisible by split_d * block_d.
    if d % (split_d * block_d) != 0:
        max_slices = max(1, d // block_d)
        chosen = 1
        for cand in range(min(split_d, max_slices), 0, -1):
            if max_slices % cand == 0:
                chosen = cand
                break
        split_d = chosen
    return split_d, block_m, block_d, num_warps, num_stages


def fused_hc_boundary_sm120(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_prev: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
    *,
    weight_rounding: str = "tf32",
    split_d: Optional[int] = None,
    block_m: Optional[int] = None,
    block_d: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    h_store_cache: str = "",
    use_jit_sinkhorn: bool = True,
    norm_block_m: int = 8,
    norm_block_d: int = 512,
) -> Tuple[torch.Tensor, ...]:
    """SM120 Split-D fused_hc_boundary + JIT register-resident Sinkhorn."""
    t, d = x.shape
    hc, mix = residual.shape[1], hc_fn.shape[0]
    assert (
        hc == 4
        and hc_mult == 4
        and mix == 24
        and residual.shape == (t, hc, d)
        and comb.shape == (t, hc, hc)
    )
    assert (
        post.numel() == t * hc
        and pre_prev.shape == (t, hc)
        and hc_fn.shape[1] == hc * d
    )
    assert x.dtype == residual.dtype == torch.bfloat16
    assert post.dtype == comb.dtype == pre_prev.dtype == torch.float32

    cfg = select_sm120_split_d_config(t, d)
    sd = cfg[0] if split_d is None else split_d
    bm = cfg[1] if block_m is None else block_m
    bd = cfg[2] if block_d is None else block_d
    nw = cfg[3] if num_warps is None else num_warps
    ns = cfg[4] if num_stages is None else num_stages
    assert d % (sd * bd) == 0, f"D={d} must be divisible by split_d*block_d={sd * bd}"

    x = x if x.stride(1) == 1 else x.contiguous()
    residual = residual if residual.stride(2) == 1 else residual.contiguous()
    post = post.reshape(t, hc)
    wn = norm_weight.contiguous()
    w2 = split_mix_weight(hc_fn, weight_rounding)
    dev = x.device

    h = torch.empty((t, hc, d), dtype=torch.bfloat16, device=dev)
    y = torch.empty((t, d), dtype=torch.bfloat16, device=dev)
    part_mix = torch.empty((sd, t, mix), dtype=torch.float32, device=dev)
    part_sq = torch.empty((sd, t), dtype=torch.float32, device=dev)
    part_ysq = (
        torch.empty((sd, t), dtype=torch.float32, device=dev)
        if sd > 1
        else part_sq
    )
    pre = torch.empty((t, hc_mult), dtype=torch.float32, device=dev)
    post_next = torch.empty((t, hc_mult), dtype=torch.float32, device=dev)
    comb_next = torch.empty((t, hc_mult, hc_mult), dtype=torch.float32, device=dev)

    if t == 0:
        return h, y, pre, post_next, comb_next

    _fused_hc_boundary_split_d_kernel[(triton.cdiv(t, bm), sd)](
        x,
        residual,
        post,
        comb,
        pre_prev,
        wn,
        w2,
        h,
        y,
        part_mix,
        part_sq,
        part_ysq,
        t,
        float(norm_eps),
        x.stride(0),
        residual.stride(0),
        residual.stride(1),
        post.stride(0),
        post.stride(1),
        comb.stride(0),
        comb.stride(1),
        comb.stride(2),
        pre_prev.stride(0),
        pre_prev.stride(1),
        D=d,
        MIX=mix,
        MIX_PAD=max(16, triton.next_power_of_2(mix)),
        BLOCK_M=bm,
        BLOCK_D=bd,
        SPLIT_D=sd,
        H_STORE_CACHE=h_store_cache,
        COMPUTE_MIX=True,
        num_warps=nw,
        num_stages=ns,
    )

    if sd > 1:
        _rmsnorm_finalize_split_d_kernel[
            (triton.cdiv(t, norm_block_m), triton.cdiv(d, norm_block_d))
        ](
            y,
            part_ysq,
            wn,
            t,
            float(norm_eps),
            D=d,
            SPLIT_D=sd,
            BLOCK_M=norm_block_m,
            BLOCK_D=norm_block_d,
            num_warps=4,
        )

    scale_f32 = hc_scale.float().contiguous()
    base_f32 = hc_base.float().contiguous()
    ran_jit = False
    if use_jit_sinkhorn:
        from sglang.kernels.ops.layernorm.hc_mix_reduce_sinkhorn_jit import (
            hc_mix_reduce_sinkhorn_jit,
            is_jit_hc_mix_reduce_sinkhorn_supported,
        )

        if is_jit_hc_mix_reduce_sinkhorn_supported(
            part_mix,
            part_sq,
            scale_f32,
            base_f32,
            pre,
            post_next,
            comb_next,
            hc_mult,
            sinkhorn_iters,
        ):
            hc_mix_reduce_sinkhorn_jit(
                part_mix,
                part_sq,
                scale_f32,
                base_f32,
                pre,
                post_next,
                comb_next,
                1.0 / hc_fn.shape[1],
                rms_eps,
                sinkhorn_iters,
                hc_eps,
            )
            ran_jit = True

    if not ran_jit:
        from sglang.kernels.ops.layernorm.mhc import _hc_mix_reduce_sinkhorn_kernel

        _hc_mix_reduce_sinkhorn_kernel[(t,)](
            part_mix,
            part_sq,
            scale_f32,
            base_f32,
            pre,
            post_next,
            comb_next,
            t,
            1.0 / hc_fn.shape[1],
            rms_eps,
            MIX=mix,
            HC=hc_mult,
            NUM_SLICES=sd,
            ITERS=sinkhorn_iters,
            EPS=hc_eps,
            num_warps=1,
        )

    return h, y, pre, post_next, comb_next
