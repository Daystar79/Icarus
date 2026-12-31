#!/usr/bin/env python3
"""
triton_attn.py — Memory-efficient causal GQA FlashAttention-2 in Triton.

Designed for AMD RDNA2 (RX 6800 XT / gfx1030) where PyTorch's built-in ROCm
Flash/Efficient SDPA kernels are not compiled and fall back to slow unfused math.

Supports:
  - Causal self-attention (arbitrary sequence lengths, non-multiple of block size)
  - Grouped Query Attention (GQA) with zero K/V expansion in HBM
  - Exact fp32 online softmax accumulation (safe for fp16 and bf16 inputs)
  - Full autograd backward pass (dQ, dK, dV) with zero atomic adds
"""

from __future__ import annotations

import math
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _flash_attn_fwd_kernel(
        Q, K, V, Out, Lse,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_lb, stride_lh, stride_lm,
        seq_len,
        sm_scale,
        H_Q: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hk = hq // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n_base = tl.arange(0, BLOCK_N)

        q_ptrs = Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        mask_m = offs_m < seq_len
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        qk_scale = sm_scale * 1.4426950408889634  # 1 / ln(2) for exp2

        hi = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        k_base = K + b * stride_kb + hk * stride_kh
        v_base = V + b * stride_vb + hk * stride_vh

        for start_n in range(0, hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < seq_len

            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale

            # Causal mask on the diagonal tile and bounds mask on tail
            if start_n + BLOCK_N > pid_m * BLOCK_M or start_n + BLOCK_N > seq_len:
                causal_mask = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
                qk = tl.where(causal_mask, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            # Avoid NaN from (-inf - -inf) on padded rows
            m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            p = tl.math.exp2(qk - m_ij_safe[:, None])
            alpha = tl.math.exp2(m_i - m_ij_safe)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        acc = acc / l_safe[:, None]
        lse = tl.where(mask_m, m_i + tl.math.log2(l_safe), 0.0)

        o_ptrs = Out + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=mask_m[:, None])

        l_ptrs = Lse + b * stride_lb + hq * stride_lh + offs_m * stride_lm
        tl.store(l_ptrs, lse, mask=mask_m)

    @triton.jit
    def _flash_attn_bwd_preprocess(
        Out, DO, Delta,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_db, stride_dh, stride_dm,
        seq_len,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < seq_len

        o_ptrs = Out + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        do_ptrs = DO + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        o = tl.load(o_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        delta = tl.sum(o * do, axis=1)

        d_ptrs = Delta + b * stride_db + hq * stride_dh + offs_m * stride_dm
        tl.store(d_ptrs, delta, mask=mask_m)

    @triton.jit
    def _flash_attn_bwd_dq_kernel(
        Q, K, V, DO, Lse, Delta, DQ,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_lb, stride_lh, stride_lm,
        seq_len,
        sm_scale,
        H_Q: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hk = hq // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n_base = tl.arange(0, BLOCK_N)
        mask_m = offs_m < seq_len

        q_ptrs = Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        do_ptrs = DO + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        l_ptrs = Lse + b * stride_lb + hq * stride_lh + offs_m * stride_lm
        d_ptrs = Delta + b * stride_lb + hq * stride_lh + offs_m * stride_lm

        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
        lse = tl.load(l_ptrs, mask=mask_m, other=0.0)
        delta = tl.load(d_ptrs, mask=mask_m, other=0.0)

        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        qk_scale = sm_scale * 1.4426950408889634

        hi = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        k_base = K + b * stride_kb + hk * stride_kh
        v_base = V + b * stride_vb + hk * stride_vh

        for start_n in range(0, hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            mask_n = offs_n < seq_len

            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale
            p = tl.math.exp2(qk - lse[:, None])
            if start_n + BLOCK_N > pid_m * BLOCK_M or start_n + BLOCK_N > seq_len:
                causal_mask = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
                p = tl.where(causal_mask, p, 0.0)

            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)

        dq = dq * sm_scale
        dq_ptrs = DQ + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        tl.store(dq_ptrs, dq.to(DQ.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _flash_attn_bwd_dkv_kernel(
        Q, K, V, DO, Lse, Delta, DK, DV,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_lb, stride_lh, stride_lm,
        seq_len,
        sm_scale,
        H_KV: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bhk = tl.program_id(1)
        b = pid_bhk // H_KV
        hk = pid_bhk % H_KV

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_m_base = tl.arange(0, BLOCK_M)
        mask_n = offs_n < seq_len

        k_ptrs = K + b * stride_kb + hk * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V + b * stride_vb + hk * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        qk_scale = sm_scale * 1.4426950408889634

        # Loop over the Q heads that share this KV head (eliminates atomics for GQA)
        lo = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
        for g in range(0, GROUP_SIZE, 1):
            hq = hk * GROUP_SIZE + g
            q_base = Q + b * stride_qb + hq * stride_qh
            do_base = DO + b * stride_ob + hq * stride_oh
            l_base = Lse + b * stride_lb + hq * stride_lh
            d_base = Delta + b * stride_lb + hq * stride_lh

            for start_m in range(lo, seq_len, BLOCK_M):
                offs_m = start_m + offs_m_base
                mask_m = offs_m < seq_len

                q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
                do_ptrs = do_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
                l_ptrs = l_base + offs_m * stride_lm
                d_ptrs = d_base + offs_m * stride_lm

                q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
                lse = tl.load(l_ptrs, mask=mask_m, other=0.0)
                delta = tl.load(d_ptrs, mask=mask_m, other=0.0)

                qk_t = tl.dot(k, tl.trans(q)).to(tl.float32) * qk_scale
                p_t = tl.math.exp2(qk_t - lse[None, :])
                if start_m < (pid_n + 1) * BLOCK_N or start_m + BLOCK_M > seq_len:
                    causal_mask = (offs_m[None, :] >= offs_n[:, None]) & mask_m[None, :]
                    p_t = tl.where(causal_mask, p_t, 0.0)

                dv += tl.dot(p_t.to(do.dtype), do)
                dp_t = tl.dot(v, tl.trans(do)).to(tl.float32)
                ds_t = p_t * (dp_t - delta[None, :])
                dk += tl.dot(ds_t.to(q.dtype), q)

        dk = dk * sm_scale
        dk_ptrs = DK + b * stride_kb + hk * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        dv_ptrs = DV + b * stride_vb + hk * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        tl.store(dk_ptrs, dk.to(DK.dtype.element_ty), mask=mask_n[:, None])
        tl.store(dv_ptrs, dv.to(DV.dtype.element_ty), mask=mask_n[:, None])


class _TritonFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float):
        B, H_Q, M, D = q.shape
        _, H_KV, N, _ = k.shape
        assert M == N, "Only self-attention (q_len == k_len) is supported"
        assert H_Q % H_KV == 0, f"H_Q ({H_Q}) must be divisible by H_KV ({H_KV})"
        assert D in (32, 64, 128), f"Unsupported head_dim {D}"
        group_size = H_Q // H_KV

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        out = torch.empty_like(q)
        lse = torch.empty((B, H_Q, M), device=q.device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), B * H_Q)

        _flash_attn_fwd_kernel[grid](
            q, k, v, out, lse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            M,
            sm_scale,
            H_Q=H_Q,
            GROUP_SIZE=group_size,
            HEAD_DIM=D,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
        )

        ctx.save_for_backward(q, k, v, out, lse)
        ctx.sm_scale = sm_scale
        ctx.group_size = group_size
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        B, H_Q, M, D = q.shape
        H_KV = k.shape[1]
        sm_scale = ctx.sm_scale
        group_size = ctx.group_size

        do = do.contiguous()
        delta = torch.empty_like(lse)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        BLOCK_M = 64
        BLOCK_N = 64

        grid_q = (triton.cdiv(M, BLOCK_M), B * H_Q)
        _flash_attn_bwd_preprocess[grid_q](
            out, do, delta,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            delta.stride(0), delta.stride(1), delta.stride(2),
            M,
            H_Q=H_Q,
            HEAD_DIM=D,
            BLOCK_M=BLOCK_M,
            num_warps=4,
        )

        _flash_attn_bwd_dq_kernel[grid_q](
            q, k, v, do, lse, delta, dq,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            M,
            sm_scale,
            H_Q=H_Q,
            GROUP_SIZE=group_size,
            HEAD_DIM=D,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
        )

        grid_kv = (triton.cdiv(M, BLOCK_N), B * H_KV)
        _flash_attn_bwd_dkv_kernel[grid_kv](
            q, k, v, do, lse, delta, dk, dv,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            M,
            sm_scale,
            H_KV=H_KV,
            GROUP_SIZE=group_size,
            HEAD_DIM=D,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
        )

        return dq, dk, dv, None


def triton_flash_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float | None = None) -> torch.Tensor:
    """Apply causal GQA FlashAttention-2 via Triton."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    sm_scale = (1.0 / math.sqrt(q.shape[-1])) if scaling is None else scaling
    return _TritonFlashAttention.apply(q, k, v, sm_scale)
