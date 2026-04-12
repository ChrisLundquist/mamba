"""Triton depthwise causal conv1d — drop-in replacement for the causal_conv1d CUDA package.

Targets AMD RDNA4 (gfx1201) via ROCm, but works on any Triton-supported GPU.
Implements forward + backward for depthwise causal conv1d with optional fused SiLU,
matching the causal_conv1d_fn interface used by Mamba-2/3.

Convention matches PyTorch's Conv1d (cross-correlation with left padding):
  y[b,d,t] = bias[d] + sum_{k=0}^{K-1} w[d,k] * x[b,d, t + k - (K-1)]
  where x[b,d,i] = 0 for i < 0 (causal / left-pad).
"""

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Forward kernel
# ---------------------------------------------------------------------------

@triton.jit
def _causal_conv1d_fwd_kernel(
    X_ptr, W_ptr, Bias_ptr, Y_ptr,
    batch, dim, seq_len, kernel_size,
    stride_xb, stride_xd, stride_xl,
    stride_yb, stride_yd, stride_yl,
    HAS_BIAS: tl.constexpr,
    ACTIVATION: tl.constexpr,  # 0=none, 1=silu
    BLOCK_L: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
):
    pid_bd = tl.program_id(0)
    b = pid_bd // dim
    d = pid_bd % dim

    bias_val = tl.load(Bias_ptr + d) if HAS_BIAS else 0.0

    x_base = X_ptr + b * stride_xb + d * stride_xd
    y_base = Y_ptr + b * stride_yb + d * stride_yd

    for l_start in range(0, seq_len, BLOCK_L):
        l_offs = l_start + tl.arange(0, BLOCK_L)
        mask = l_offs < seq_len

        acc = tl.zeros([BLOCK_L], dtype=tl.float32)
        for k in range(KERNEL_SIZE):
            # Cross-correlation with left padding: x at position t + k - (K-1)
            x_pos = l_offs + k - (kernel_size - 1)
            x_mask = mask & (x_pos >= 0) & (x_pos < seq_len)
            x_val = tl.load(x_base + x_pos * stride_xl, mask=x_mask, other=0.0)
            w_val = tl.load(W_ptr + d * KERNEL_SIZE + k)
            acc += w_val.to(tl.float32) * x_val.to(tl.float32)

        acc += bias_val

        if ACTIVATION == 1:  # SiLU
            sig = tl.sigmoid(acc)
            acc = acc * sig

        tl.store(y_base + l_offs * stride_yl, acc, mask=mask)


# ---------------------------------------------------------------------------
# Backward kernel for dX
# ---------------------------------------------------------------------------

@triton.jit
def _causal_conv1d_bwd_dx_kernel(
    DY_ptr, W_ptr, X_ptr, Bias_ptr, DX_ptr,
    batch, dim, seq_len, kernel_size,
    stride_dyb, stride_dyd, stride_dyl,
    stride_xb, stride_xd, stride_xl,
    stride_dxb, stride_dxd, stride_dxl,
    HAS_BIAS: tl.constexpr,
    ACTIVATION: tl.constexpr,
    BLOCK_L: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
):
    """dX[b,d,t] = sum_{k where t appears as x_pos} w[d,k] * dy_adj[b,d,output_t]

    From y[t] = sum_k w[k] * x[t+k-(K-1)], x at position t feeds into
    output positions t-(K-1)+k for k=0..K-1 with weight w[K-1-k].
    Equivalently: dX[t] = sum_{j=0}^{K-1} w[K-1-j] * dy_adj[t+j]
    where dy_adj[t+j] has t+j < seq_len.
    """
    pid_bd = tl.program_id(0)
    b = pid_bd // dim
    d = pid_bd % dim

    bias_val = tl.load(Bias_ptr + d) if HAS_BIAS else 0.0

    dy_base = DY_ptr + b * stride_dyb + d * stride_dyd
    x_base = X_ptr + b * stride_xb + d * stride_xd
    dx_base = DX_ptr + b * stride_dxb + d * stride_dxd

    for l_start in range(0, seq_len, BLOCK_L):
        l_offs = l_start + tl.arange(0, BLOCK_L)
        mask = l_offs < seq_len

        dx_acc = tl.zeros([BLOCK_L], dtype=tl.float32)

        # dX[t] = sum_{j=0}^{K-1} w[K-1-j] * dy_adj[t+j]
        for j in range(KERNEL_SIZE):
            out_pos = l_offs + j  # output position that used x[t] with weight w[K-1-j]
            out_mask = mask & (out_pos < seq_len)

            if ACTIVATION == 1:
                # Load raw dy and recompute pre-activation at out_pos
                dy_raw = tl.load(dy_base + out_pos * stride_dyl, mask=out_mask, other=0.0).to(tl.float32)
                acc_pre = tl.zeros([BLOCK_L], dtype=tl.float32)
                for kk in range(KERNEL_SIZE):
                    xp = out_pos + kk - (kernel_size - 1)
                    xm = out_mask & (xp >= 0) & (xp < seq_len)
                    xv = tl.load(x_base + xp * stride_xl, mask=xm, other=0.0).to(tl.float32)
                    acc_pre += tl.load(W_ptr + d * KERNEL_SIZE + kk).to(tl.float32) * xv
                acc_pre += bias_val
                sig = tl.sigmoid(acc_pre)
                dy_adj = dy_raw * sig * (1.0 + acc_pre * (1.0 - sig))
            else:
                dy_adj = tl.load(dy_base + out_pos * stride_dyl, mask=out_mask, other=0.0).to(tl.float32)

            w_val = tl.load(W_ptr + d * KERNEL_SIZE + (kernel_size - 1 - j)).to(tl.float32)
            dx_acc += w_val * dy_adj

        tl.store(dx_base + l_offs * stride_dxl, dx_acc, mask=mask)


# ---------------------------------------------------------------------------
# Backward kernel for dW (and dBias) — reduce over batch and seq
# ---------------------------------------------------------------------------

@triton.jit
def _causal_conv1d_bwd_dw_partial_kernel(
    DY_ptr, X_ptr, W_ptr, Bias_ptr, DW_partial_ptr, DBias_partial_ptr,
    batch, dim, seq_len, kernel_size,
    stride_dyb, stride_dyd, stride_dyl,
    stride_xb, stride_xd, stride_xl,
    HAS_BIAS: tl.constexpr,
    ACTIVATION: tl.constexpr,
    BLOCK_L: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
):
    """Phase 1: one program per (b, d). Reduces dW over seq_len only.
    Stores partial results to DW_partial[b, d, k] for later summation over b."""
    pid_bd = tl.program_id(0)
    b = pid_bd // dim
    d = pid_bd % dim

    bias_val = tl.load(Bias_ptr + d) if HAS_BIAS else 0.0

    dy_base = DY_ptr + b * stride_dyb + d * stride_dyd
    x_base = X_ptr + b * stride_xb + d * stride_xd

    dw_acc = tl.zeros([KERNEL_SIZE], dtype=tl.float32)
    dbias_acc = 0.0

    for l_start in range(0, seq_len, BLOCK_L):
        l_offs = l_start + tl.arange(0, BLOCK_L)
        mask = l_offs < seq_len

        dy_val = tl.load(dy_base + l_offs * stride_dyl, mask=mask, other=0.0).to(tl.float32)

        if ACTIVATION == 1:
            acc_pre = tl.zeros([BLOCK_L], dtype=tl.float32)
            for kk in range(KERNEL_SIZE):
                x_pos = l_offs + kk - (kernel_size - 1)
                x_mask = mask & (x_pos >= 0) & (x_pos < seq_len)
                x_val = tl.load(x_base + x_pos * stride_xl, mask=x_mask, other=0.0).to(tl.float32)
                acc_pre += tl.load(W_ptr + d * KERNEL_SIZE + kk).to(tl.float32) * x_val
            acc_pre += bias_val
            sig = tl.sigmoid(acc_pre)
            dy_val = dy_val * sig * (1.0 + acc_pre * (1.0 - sig))

        if HAS_BIAS:
            dbias_acc += tl.sum(dy_val, axis=0)

        for k in range(KERNEL_SIZE):
            x_pos = l_offs + k - (kernel_size - 1)
            x_mask = mask & (x_pos >= 0) & (x_pos < seq_len)
            x_val = tl.load(x_base + x_pos * stride_xl, mask=x_mask, other=0.0).to(tl.float32)
            dw_acc = tl.where(
                tl.arange(0, KERNEL_SIZE) == k,
                dw_acc + tl.sum(dy_val * x_val, axis=0),
                dw_acc,
            )

    # Store partial [b, d, :] — layout is (B, D, KERNEL_SIZE) contiguous
    partial_offset = (b * dim + d) * KERNEL_SIZE
    tl.store(DW_partial_ptr + partial_offset + tl.arange(0, KERNEL_SIZE), dw_acc)
    if HAS_BIAS:
        tl.store(DBias_partial_ptr + b * dim + d, dbias_acc)


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------

def _get_block_l(seq_len):
    if seq_len <= 256:
        return 256
    elif seq_len <= 512:
        return 512
    elif seq_len <= 1024:
        return 1024
    else:
        return 2048


class CausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None, activation=None):
        """
        x: (B, D, L)
        weight: (D, K) — depthwise kernel
        bias: (D,) or None
        activation: None or "silu"/"swish"
        returns: (B, D, L)
        """
        B, D, L = x.shape
        K = weight.shape[1]
        assert weight.shape[0] == D

        y = torch.empty_like(x)
        act_flag = 1 if activation in ("silu", "swish") else 0

        BLOCK_L = _get_block_l(L)
        KERNEL_SIZE = triton.next_power_of_2(K)
        if K < KERNEL_SIZE:
            weight_padded = torch.nn.functional.pad(weight, (0, KERNEL_SIZE - K))
        else:
            weight_padded = weight

        grid = (B * D,)
        _causal_conv1d_fwd_kernel[grid](
            x, weight_padded, bias if bias is not None else x,
            y,
            B, D, L, K,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            HAS_BIAS=bias is not None,
            ACTIVATION=act_flag,
            BLOCK_L=BLOCK_L,
            KERNEL_SIZE=KERNEL_SIZE,
        )

        ctx.save_for_backward(x, weight_padded, bias)
        ctx.activation = act_flag
        ctx.K = K
        ctx.KERNEL_SIZE = KERNEL_SIZE
        ctx.BLOCK_L = BLOCK_L
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias = ctx.saved_tensors
        B, D, L = x.shape
        act_flag = ctx.activation
        K = ctx.K
        KERNEL_SIZE = ctx.KERNEL_SIZE
        BLOCK_L = ctx.BLOCK_L

        dx = torch.empty_like(x)
        dw = torch.zeros(D, KERNEL_SIZE, dtype=torch.float32, device=x.device)
        dbias = torch.zeros(D, dtype=torch.float32, device=x.device) if bias is not None else None

        grid_dx = (B * D,)
        _causal_conv1d_bwd_dx_kernel[grid_dx](
            dy, weight, x, bias if bias is not None else x,
            dx,
            B, D, L, K,
            dy.stride(0), dy.stride(1), dy.stride(2),
            x.stride(0), x.stride(1), x.stride(2),
            dx.stride(0), dx.stride(1), dx.stride(2),
            HAS_BIAS=bias is not None,
            ACTIVATION=act_flag,
            BLOCK_L=BLOCK_L,
            KERNEL_SIZE=KERNEL_SIZE,
        )

        # Two-pass dW: Phase 1 — per-(b,d) partial sums over seq_len
        dw_partial = torch.empty(B, D, KERNEL_SIZE, dtype=torch.float32, device=x.device)
        dbias_partial = torch.empty(B, D, dtype=torch.float32, device=x.device) if bias is not None else None

        grid_dw = (B * D,)
        _causal_conv1d_bwd_dw_partial_kernel[grid_dw](
            dy, x, weight, bias if bias is not None else x,
            dw_partial, dbias_partial if dbias_partial is not None else dw_partial,
            B, D, L, K,
            dy.stride(0), dy.stride(1), dy.stride(2),
            x.stride(0), x.stride(1), x.stride(2),
            HAS_BIAS=bias is not None,
            ACTIVATION=act_flag,
            BLOCK_L=BLOCK_L,
            KERNEL_SIZE=KERNEL_SIZE,
        )

        # Phase 2 — sum over batch in PyTorch (B is small, no kernel needed)
        dw = dw_partial.sum(dim=0)[:, :K]
        dbias = dbias_partial.sum(dim=0) if dbias_partial is not None else None

        return dx, dw.to(x.dtype), dbias.to(x.dtype) if dbias is not None else None, None


def causal_conv1d_fn(x, weight, bias=None, activation=None):
    """Drop-in replacement for causal_conv1d.causal_conv1d_fn.

    Args:
        x: (B, D, L) input tensor
        weight: (D, K) depthwise conv kernel weights
        bias: (D,) optional bias
        activation: None or "silu"/"swish"

    Returns:
        (B, D, L) output tensor
    """
    return CausalConv1dFn.apply(x, weight, bias, activation)
