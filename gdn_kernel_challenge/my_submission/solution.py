"""Optimized Gated DeltaNet kernels and Backbone for Qwen3.5-0.8B."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from gdnbench import reference


# ---------------------------------------------------------------------------
# 1. gated_rmsnorm
# ---------------------------------------------------------------------------
@triton.jit
def _gated_rmsnorm_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    y_ptr,
    N,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D

    w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

    for r in tl.static_range(ROWS_PER_BLOCK):
        row = row_start + r
        if row < N:
            off = row * D + cols
            x = tl.load(x_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) / D
            rstd = tl.rsqrt(mean_sq + eps)
            silu_z = z * tl.sigmoid(z)
            y = x * rstd * w * silu_z
            tl.store(y_ptr + off, y.to(tl.bfloat16), mask=col_mask)


def gated_rmsnorm(x, z, weight, eps):
    """x, z [N, D] bf16, weight [D] fp32, eps float -> y [N, D] bf16."""
    N, D = x.shape
    y = torch.empty_like(x)
    BLOCK_D = triton.next_power_of_2(D)
    ROWS_PER_BLOCK = 4 if N >= 256 else 1
    grid = (triton.cdiv(N, ROWS_PER_BLOCK),)
    _gated_rmsnorm_kernel[grid](
        x, z, weight, y, N, float(eps),
        D=D, BLOCK_D=BLOCK_D, ROWS_PER_BLOCK=ROWS_PER_BLOCK,
        num_warps=4,
    )
    return y


@triton.jit
def _gated_rmsnorm_strided_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    y_ptr,
    N,
    z_tok_stride,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D

    w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

    for r in tl.static_range(ROWS_PER_BLOCK):
        row = row_start + r
        if row < N:
            x_off = row * D + cols
            z_off = (row // H) * z_tok_stride + (row % H) * D + cols
            x = tl.load(x_ptr + x_off, mask=col_mask, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + z_off, mask=col_mask, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) / D
            rstd = tl.rsqrt(mean_sq + eps)
            silu_z = z * tl.sigmoid(z)
            y = x * rstd * w * silu_z
            tl.store(y_ptr + x_off, y.to(tl.bfloat16), mask=col_mask)


def gated_rmsnorm_strided(x, z_3d, weight, eps):
    """x [N, D] contiguous bf16, z_3d [N_tok, H, D] strided bf16 -> y [N, D] bf16."""
    N, D = x.shape
    H = z_3d.shape[1]
    y = torch.empty_like(x)
    BLOCK_D = triton.next_power_of_2(D)
    ROWS_PER_BLOCK = 4 if N >= 256 else 1
    grid = (triton.cdiv(N, ROWS_PER_BLOCK),)
    _gated_rmsnorm_strided_kernel[grid](
        x, z_3d, weight, y, N, z_3d.stride(0), float(eps),
        H=H, D=D, BLOCK_D=BLOCK_D, ROWS_PER_BLOCK=ROWS_PER_BLOCK,
        num_warps=4,
    )
    return y


# ---------------------------------------------------------------------------
# 2. conv1d_decode
# ---------------------------------------------------------------------------
@triton.jit
def _conv1d_decode_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    y_ptr,
    C,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C

    state_base = state_ptr + b * C * K + c * K
    w_base = w_ptr + c * K

    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(K - 1):
        s_next = tl.load(state_base + j + 1, mask=mask, other=0.0)
        tl.store(state_base + j, s_next, mask=mask)
        wj = tl.load(w_base + j, mask=mask, other=0.0).to(tl.float32)
        acc += s_next.to(tl.float32) * wj

    x_val = tl.load(x_ptr + b * C + c, mask=mask, other=0.0)
    tl.store(state_base + (K - 1), x_val, mask=mask)
    w_last = tl.load(w_base + (K - 1), mask=mask, other=0.0).to(tl.float32)
    acc += x_val.to(tl.float32) * w_last

    y = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b * C + c, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _conv1d_decode_k4_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    y_ptr,
    C,
    x_stride_b,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    k_offs = tl.arange(0, 4)
    c_mask = c < C
    mask_2d = c_mask[:, None]

    state_ptrs = state_ptr + b * C * 4 + c[:, None] * 4 + k_offs[None, :]
    w_ptrs = w_ptr + c[:, None] * 4 + k_offs[None, :]

    w = tl.load(w_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
    x_val = tl.load(x_ptr + b * x_stride_b + c, mask=c_mask, other=0.0)

    # Shift left by 1 along K=4 and append x_val at k=3, preserving exact bf16 bits
    s_next = tl.load(state_ptr + b * C * 4 + c[:, None] * 4 + (k_offs[None, :] + 1), mask=mask_2d & (k_offs[None, :] < 3), other=0.0)
    s_new = tl.where(k_offs[None, :] < 3, s_next, x_val[:, None])
    tl.store(state_ptrs, s_new, mask=mask_2d)

    acc = tl.sum(s_new.to(tl.float32) * w, axis=1)
    y = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b * C + c, y.to(tl.bfloat16), mask=c_mask)


def conv1d_decode(x, conv_state, weight):
    """x [B, C] bf16, conv_state [B, C, K] bf16 (updated in place), weight [C, K] bf16 -> y [B, C] bf16."""
    B, C = x.shape
    K = weight.shape[1]
    y = torch.empty((B, C), device=x.device, dtype=x.dtype)
    if K == 4 and x.stride(1) == 1:
        BLOCK_C = 128 if B >= 32 else 256
        grid = (B, triton.cdiv(C, BLOCK_C))
        _conv1d_decode_k4_kernel[grid](
            x, conv_state, weight, y, C, x.stride(0), BLOCK_C=BLOCK_C, num_warps=4
        )
        return y
    BLOCK_C = 256 if B >= 32 else 512
    grid = (B, triton.cdiv(C, BLOCK_C))
    _conv1d_decode_kernel[grid](
        x, conv_state, weight, y, C, K=K, BLOCK_C=BLOCK_C, num_warps=4
    )
    return y


# ---------------------------------------------------------------------------
# 3. conv1d_prefill (K=4 specialized sliding window + fallback)
# ---------------------------------------------------------------------------
@triton.jit
def _conv1d_prefill_k4_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    state_ptr,
    T,
    C,
    x_stride_b,
    x_stride_t,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    t_pid = tl.program_id(1)
    c_pid = tl.program_id(2)

    c = c_pid * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < C

    t_start = t_pid * BLOCK_T
    x_batch = x_ptr + b * x_stride_b + c
    y_batch = y_ptr + b * T * C + c
    state_batch = state_ptr + b * C * 4 + c * 4

    w0 = tl.load(w_ptr + c * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    x_m3 = tl.load(x_batch + (t_start - 3) * x_stride_t, mask=c_mask & (t_start >= 3), other=0.0).to(tl.float32)
    x_m2 = tl.load(x_batch + (t_start - 2) * x_stride_t, mask=c_mask & (t_start >= 2), other=0.0).to(tl.float32)
    x_m1 = tl.load(x_batch + (t_start - 1) * x_stride_t, mask=c_mask & (t_start >= 1), other=0.0).to(tl.float32)

    if t_start == 0:
        if T < 4:
            zeros = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
            for j in tl.static_range(4):
                if j < 4 - T:
                    tl.store(state_batch + j, zeros, mask=c_mask)

    for dt in tl.static_range(BLOCK_T):
        t = t_start + dt
        if t < T:
            x_cur_bf16 = tl.load(x_batch + t * x_stride_t, mask=c_mask, other=0.0)
            x_cur = x_cur_bf16.to(tl.float32)
            acc = w0 * x_m3 + w1 * x_m2 + w2 * x_m1 + w3 * x_cur
            y = acc * tl.sigmoid(acc)
            tl.store(y_batch + t * C, y.to(tl.bfloat16), mask=c_mask)

            if t >= T - 4:
                j = t - (T - 4)
                tl.store(state_batch + j, x_cur_bf16, mask=c_mask)

            x_m3 = x_m2
            x_m2 = x_m1
            x_m1 = x_cur


def conv1d_prefill(x, weight):
    """x [B, T, C] bf16, weight [C, K] bf16 -> (y [B, T, C] bf16, conv_state [B, C, K] bf16)."""
    B, T, C = x.shape
    K = weight.shape[1]
    if K != 4 or x.stride(2) != 1:
        return reference.conv1d_prefill(x.contiguous(), weight)

    y = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
    conv_state = torch.empty((B, C, K), device=x.device, dtype=x.dtype)
    BLOCK_T = 16
    BLOCK_C = 128
    grid = (B, triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))
    _conv1d_prefill_k4_kernel[grid](
        x, weight, y, conv_state, T, C, x.stride(0), x.stride(1),
        BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return y, conv_state


# ---------------------------------------------------------------------------
# 4. gdn_decode (single-pass fused state update + output)
# ---------------------------------------------------------------------------
@triton.jit
def _gdn_decode_kernel(
    qkv_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    o_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    bh = tl.program_id(0)
    v_pid = tl.program_id(1)
    b = bh // H
    h = bh % H

    k_offs = tl.arange(0, D)
    v_offs = v_pid * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < D

    qkv_base = qkv_ptr + b * C
    q_raw = tl.load(qkv_base + h * D + k_offs).to(tl.float32)
    k_raw = tl.load(qkv_base + H * D + h * D + k_offs).to(tl.float32)
    v_raw = tl.load(qkv_base + 2 * H * D + h * D + v_offs, mask=v_mask, other=0.0).to(tl.float32)

    q_hat = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6) * (1.0 / tl.sqrt(float(D)))
    k_hat = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)

    a_val = tl.load(a_ptr + bh).to(tl.float32)
    b_val = tl.load(b_ptr + bh).to(tl.float32)
    a_log_val = tl.load(A_log_ptr + h).to(tl.float32)
    dt_val = tl.load(dt_bias_ptr + h).to(tl.float32)

    xa = a_val + dt_val
    sp = tl.where(xa > 20.0, xa, tl.log(1.0 + tl.exp(xa)))
    decay = tl.exp(-tl.exp(a_log_val) * sp)
    beta = tl.sigmoid(b_val)

    s_ptrs = state_ptr + bh * (D * D) + k_offs[:, None] * D + v_offs[None, :]
    s_mask = v_mask[None, :]
    S = tl.load(s_ptrs, mask=s_mask, other=0.0)

    S = S * decay
    kv = tl.sum(S * k_hat[:, None], axis=0)
    delta = (v_raw - kv) * beta
    S = S + k_hat[:, None] * delta[None, :]
    o = tl.sum(S * q_hat[:, None], axis=0)

    tl.store(s_ptrs, S, mask=s_mask)
    tl.store(o_ptr + bh * D + v_offs, o.to(tl.bfloat16), mask=v_mask)


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (update in place) -> o [B,H,D] bf16."""
    B, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    if D != 128:
        return reference.gdn_decode(qkv, a, b, A_log, dt_bias, state)

    o = torch.empty((B, H, D), device=qkv.device, dtype=qkv.dtype)
    BLOCK_V = 16 if B <= 8 else 32
    grid = (B * H, triton.cdiv(D, BLOCK_V))
    _gdn_decode_kernel[grid](
        qkv, a, b, A_log, dt_bias, state, o,
        H=H, D=D, C=C, BLOCK_V=BLOCK_V, num_warps=4,
    )
    return o


# ---------------------------------------------------------------------------
# 5. gdn_prefill (3-stage fused Triton chunkwise WY/UT + Tensor Cores)
# ---------------------------------------------------------------------------
@triton.jit
def _gdn_prefill_prep_intra_kernel(
    qkv_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    q_out_ptr,
    k_out_ptr,
    gc_out_ptr,
    u_ptr,
    w_ptr,
    attn_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    n_chunks,
    CHUNK: tl.constexpr,
):
    bh = tl.program_id(0)
    c_idx = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H
    chunk_id = bh * n_chunks + c_idx

    t_offs = c_idx * CHUNK + tl.arange(0, CHUNK)
    t_mask = t_offs < T
    d_offs = tl.arange(0, D)

    qkv_base = qkv_ptr + b_idx * T * C + t_offs[:, None] * C + d_offs[None, :]
    mask_2d = t_mask[:, None]

    q_raw = tl.load(qkv_base + h_idx * D, mask=mask_2d, other=0.0).to(tl.float32)
    k_raw = tl.load(qkv_base + H * D + h_idx * D, mask=mask_2d, other=0.0).to(tl.float32)
    v_raw = tl.load(qkv_base + 2 * H * D + h_idx * D, mask=mask_2d, other=0.0).to(tl.float32)

    q_hat = tl.where(mask_2d, q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=1)[:, None] + 1e-6) * (1.0 / tl.sqrt(float(D))), 0.0)
    k_hat = tl.where(mask_2d, k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=1)[:, None] + 1e-6), 0.0)
    v_clean = tl.where(mask_2d, v_raw, 0.0)

    q_bf16 = q_hat.to(tl.bfloat16)
    k_bf16 = k_hat.to(tl.bfloat16)

    off_mat = chunk_id * (CHUNK * D) + tl.arange(0, CHUNK)[:, None] * D + d_offs[None, :]
    tl.store(q_out_ptr + off_mat, q_bf16)
    tl.store(k_out_ptr + off_mat, k_bf16)

    ab_off = b_idx * T * H + t_offs * H + h_idx
    a_val = tl.load(a_ptr + ab_off, mask=t_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + ab_off, mask=t_mask, other=0.0).to(tl.float32)
    a_log_val = tl.load(A_log_ptr + h_idx).to(tl.float32)
    dt_val = tl.load(dt_bias_ptr + h_idx).to(tl.float32)

    xa = a_val + dt_val
    sp = tl.where(xa > 20.0, xa, tl.log(1.0 + tl.exp(xa)))
    g = tl.where(t_mask, -tl.exp(a_log_val) * sp, 0.0)
    beta = tl.where(t_mask, tl.sigmoid(b_val), 0.0)
    gc = tl.cumsum(g, axis=0)
    tl.store(gc_out_ptr + chunk_id * CHUNK + tl.arange(0, CHUNK), gc)

    idx = tl.arange(0, CHUNK)
    row = idx[:, None]
    col = idx[None, :]
    tril_mask = row >= col
    strict_tril = row > col

    diff = gc[:, None] - gc[None, :]
    decay = tl.where(tril_mask, tl.exp(tl.where(tril_mask, diff, 0.0)), 0.0)

    kb = (k_hat * beta[:, None]).to(tl.bfloat16)
    A = tl.dot(kb, tl.trans(k_bf16)) * decay
    attn = tl.dot(q_bf16, tl.trans(k_bf16)) * decay
    off_64 = chunk_id * (CHUNK * CHUNK) + row * CHUNK + col
    tl.store(attn_ptr + off_64, attn.to(tl.bfloat16))

    L = tl.where(strict_tril, A, 0.0)
    Inv = tl.where(row == col, 1.0, 0.0)

    m1 = ((row // 1) % 2 == 1) & ((col // 1) == (row // 1) - 1)
    Inv = Inv - tl.where(m1, L, 0.0)

    for step in tl.static_range(5):
        s = 2 << step
        ms = ((row // s) % 2 == 1) & ((col // s) == (row // s) - 1)
        C_blk = tl.where(ms, L, 0.0)
        T_blk = tl.dot(Inv.to(tl.bfloat16), C_blk.to(tl.bfloat16))
        U_blk = tl.dot(T_blk.to(tl.bfloat16), Inv.to(tl.bfloat16))
        Inv = Inv - tl.where(ms, U_blk, 0.0)

    vb = (v_clean * beta[:, None]).to(tl.bfloat16)
    exp_gc = tl.exp(gc)
    kb_exp = (k_hat * (beta * exp_gc)[:, None]).to(tl.bfloat16)

    Inv_bf16 = Inv.to(tl.bfloat16)
    u = tl.dot(Inv_bf16, vb)
    w = tl.dot(Inv_bf16, kb_exp)

    tl.store(u_ptr + off_mat, u.to(tl.bfloat16))
    tl.store(w_ptr + off_mat, w.to(tl.bfloat16))


@triton.jit
def _gdn_prefill_recurrence_kernel(
    q_ptr,
    k_ptr,
    u_ptr,
    w_ptr,
    attn_ptr,
    gc_ptr,
    o_ptr,
    state_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    n_chunks,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    bh = tl.program_id(0)
    v_pid = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    v_offs = v_pid * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < D
    d_offs = tl.arange(0, D)
    c_offs = tl.arange(0, CHUNK)

    S = tl.zeros([D, BLOCK_V], dtype=tl.float32)

    for c_idx in range(n_chunks):
        chunk_id = bh * n_chunks + c_idx
        off_cv = chunk_id * (CHUNK * D) + c_offs[:, None] * D + v_offs[None, :]
        off_cd = chunk_id * (CHUNK * D) + c_offs[:, None] * D + d_offs[None, :]
        off_64 = chunk_id * (CHUNK * CHUNK) + c_offs[:, None] * CHUNK + c_offs[None, :]

        u_i = tl.load(u_ptr + off_cv, mask=v_mask[None, :], other=0.0)
        w_i = tl.load(w_ptr + off_cd)
        q_i = tl.load(q_ptr + off_cd)
        k_i = tl.load(k_ptr + off_cd)
        attn_i = tl.load(attn_ptr + off_64)
        gc_i = tl.load(gc_ptr + chunk_id * CHUNK + c_offs)
        gc_last = tl.load(gc_ptr + chunk_id * CHUNK + (CHUNK - 1))

        qd_i = (q_i.to(tl.float32) * tl.exp(gc_i)[:, None]).to(tl.bfloat16)
        kd_i = (k_i.to(tl.float32) * tl.exp(gc_last - gc_i)[:, None]).to(tl.bfloat16)

        S_bf16 = S.to(tl.bfloat16)
        vn = u_i.to(tl.float32) - tl.dot(w_i, S_bf16)
        o_i = tl.dot(qd_i, S_bf16) + tl.dot(attn_i, vn.to(tl.bfloat16))

        t_offs = c_idx * CHUNK + c_offs
        o_ptrs = o_ptr + ((b_idx * T + t_offs[:, None]) * H + h_idx) * D + v_offs[None, :]
        o_mask = (t_offs[:, None] < T) & v_mask[None, :]
        tl.store(o_ptrs, o_i.to(tl.bfloat16), mask=o_mask)

        S = S * tl.exp(gc_last) + tl.dot(tl.trans(kd_i), vn.to(tl.bfloat16))

    s_ptrs = state_ptr + bh * (D * D) + d_offs[:, None] * D + v_offs[None, :]
    tl.store(s_ptrs, S, mask=v_mask[None, :])


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    if D != 128:
        return reference.gdn_prefill(qkv, a, b, A_log, dt_bias)

    CHUNK = 64
    n_chunks = triton.cdiv(T, CHUNK)
    BH = B * H
    dev = qkv.device

    q_buf = torch.empty((BH, n_chunks, CHUNK, D), device=dev, dtype=torch.bfloat16)
    k_buf = torch.empty_like(q_buf)
    u_buf = torch.empty_like(q_buf)
    w_buf = torch.empty_like(q_buf)
    gc_buf = torch.empty((BH, n_chunks, CHUNK), device=dev, dtype=torch.float32)
    attn_buf = torch.empty((BH, n_chunks, CHUNK, CHUNK), device=dev, dtype=torch.bfloat16)

    _gdn_prefill_prep_intra_kernel[(BH, n_chunks)](
        qkv, a, b, A_log, dt_bias,
        q_buf, k_buf, gc_buf, u_buf, w_buf, attn_buf,
        T, H=H, D=D, C=C, n_chunks=n_chunks, CHUNK=CHUNK,
        num_warps=4,
    )

    o = torch.empty((B, T, H, D), device=dev, dtype=qkv.dtype)
    state = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
    BLOCK_V = 32
    _gdn_prefill_recurrence_kernel[(BH, triton.cdiv(D, BLOCK_V))](
        q_buf, k_buf, u_buf, w_buf, attn_buf, gc_buf,
        o, state, T, H=H, D=D, n_chunks=n_chunks, CHUNK=CHUNK, BLOCK_V=BLOCK_V,
        num_warps=4, num_stages=2,
    )
    return o, state


# ---------------------------------------------------------------------------
# Part 2: Backbone Triton helpers & CUDA-Graphed Backbone
# ---------------------------------------------------------------------------
@triton.jit
def _rmsnorm_zc_kernel(x_ptr, w_ptr, y_ptr, N, eps, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    off = row * D + cols
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = x * rstd * (1.0 + w)
    tl.store(y_ptr + off, y.to(tl.bfloat16), mask=mask)


def rmsnorm_zc_fast(x, w, eps):
    shape = x.shape
    D = shape[-1]
    N = x.numel() // D
    y = torch.empty_like(x)
    _rmsnorm_zc_kernel[(N,)](x.reshape(N, D), w, y.reshape(N, D), N, float(eps), D=D, BLOCK_D=triton.next_power_of_2(D), num_warps=4)
    return y


@triton.jit
def _add_rmsnorm_zc_kernel(h_ptr, x_ptr, w_ptr, out_ptr, eps, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    off = row * D + cols
    h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    h_new = h + x
    tl.store(h_ptr + off, h_new.to(tl.bfloat16), mask=mask)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(h_new * h_new, axis=0) / D + eps)
    y = h_new * rstd * (1.0 + w)
    tl.store(out_ptr + off, y.to(tl.bfloat16), mask=mask)


def add_rmsnorm_zc_fast(h, x, w, eps):
    D = h.shape[-1]
    N = h.numel() // D
    out = torch.empty_like(h)
    _add_rmsnorm_zc_kernel[(N,)](h.reshape(N, D), x.reshape(N, D), w, out.reshape(N, D), float(eps), D=D, BLOCK_D=triton.next_power_of_2(D), num_warps=4)
    return out


@triton.jit
def _swiglu_kernel(gu_ptr, y_ptr, total, M: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    row = offs // M
    col = offs % M
    g = tl.load(gu_ptr + row * (2 * M) + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * (2 * M) + M + col, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(y_ptr + offs, y.to(tl.bfloat16), mask=mask)


def swiglu_fast(gu):
    M = gu.shape[-1] // 2
    out_shape = gu.shape[:-1] + (M,)
    y = torch.empty(out_shape, device=gu.device, dtype=gu.dtype)
    total = y.numel()
    BLOCK = 512
    _swiglu_kernel[(triton.cdiv(total, BLOCK),)](gu, y, total, M=M, BLOCK=BLOCK, num_warps=4)
    return y


@triton.jit
def _rope_kv_write_prefill_kernel(
    q_ptr, k_ptr, v_ptr,
    cos_ptr, sin_ptr,
    k_cache_ptr, v_cache_ptr,
    T,
    n_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rd: tl.constexpr,
    max_len,
):
    b = tl.program_id(0)
    t = tl.program_id(1)
    half_rd = rd // 2
    d_offs = tl.arange(0, head_dim)
    r_offs = tl.arange(0, rd // 2)

    cos_v = tl.load(cos_ptr + t * half_rd + r_offs).to(tl.float32)
    sin_v = tl.load(sin_ptr + t * half_rd + r_offs).to(tl.float32)

    for h in range(n_heads):
        q_off = ((b * T + t) * n_heads + h) * head_dim
        q1 = tl.load(q_ptr + q_off + r_offs).to(tl.float32)
        q2 = tl.load(q_ptr + q_off + half_rd + r_offs).to(tl.float32)
        tl.store(q_ptr + q_off + r_offs, (q1 * cos_v - q2 * sin_v).to(tl.bfloat16))
        tl.store(q_ptr + q_off + half_rd + r_offs, (q2 * cos_v + q1 * sin_v).to(tl.bfloat16))

    for kh in range(n_kv_heads):
        k_off = ((b * T + t) * n_kv_heads + kh) * head_dim
        k1 = tl.load(k_ptr + k_off + r_offs).to(tl.float32)
        k2 = tl.load(k_ptr + k_off + half_rd + r_offs).to(tl.float32)
        kc_base = k_cache_ptr + ((b * n_kv_heads + kh) * max_len + t) * head_dim
        if head_dim > rd:
            tail_mask = d_offs >= rd
            tl.store(kc_base + d_offs, tl.load(k_ptr + k_off + d_offs, mask=tail_mask, other=0.0), mask=tail_mask)
        tl.store(kc_base + r_offs, (k1 * cos_v - k2 * sin_v).to(tl.bfloat16))
        tl.store(kc_base + half_rd + r_offs, (k2 * cos_v + k1 * sin_v).to(tl.bfloat16))
        vc_base = v_cache_ptr + ((b * n_kv_heads + kh) * max_len + t) * head_dim
        tl.store(vc_base + d_offs, tl.load(v_ptr + k_off + d_offs))


@triton.jit
def _flash_attn_prefill_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, gate_ptr, out_ptr,
    T,
    n_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    max_len,
    scale_log2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bh = tl.program_id(0)
    m_pid = tl.program_id(1)
    b = bh // n_heads
    h = bh % n_heads
    kv_h = h // (n_heads // n_kv_heads)

    m_offs = m_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < T
    d_offs = tl.arange(0, head_dim)

    q_ptrs = q_ptr + ((b * T + m_offs[:, None]) * n_heads + h) * head_dim + d_offs[None, :]
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

    k_base = k_cache_ptr + (b * n_kv_heads + kv_h) * max_len * head_dim
    v_base = v_cache_ptr + (b * n_kv_heads + kv_h) * max_len * head_dim

    m_i = tl.full([BLOCK_M], -1e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, head_dim], dtype=tl.float32)

    hi = tl.minimum(T, (m_pid + 1) * BLOCK_M)
    for start_n in range(0, hi, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        n_mask = n_offs < T
        k_blk = tl.load(k_base + n_offs[:, None] * head_dim + d_offs[None, :], mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k_blk)) * scale_log2
        causal_mask = (m_offs[:, None] >= n_offs[None, :]) & n_mask[None, :]
        qk = tl.where(causal_mask, qk, -1e30)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_ij)
        p = tl.exp2(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_blk = tl.load(v_base + n_offs[:, None] * head_dim + d_offs[None, :], mask=n_mask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_blk)
        m_i = m_ij

    out = acc / l_i[:, None]
    g_ptrs = gate_ptr + ((b * T + m_offs[:, None]) * n_heads + h) * head_dim + d_offs[None, :]
    g = tl.load(g_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
    out = out * tl.sigmoid(g)
    out_ptrs = out_ptr + ((b * T + m_offs[:, None]) * n_heads + h) * head_dim + d_offs[None, :]
    tl.store(out_ptrs, out.to(tl.bfloat16), mask=m_mask[:, None])


@triton.jit
def _rope_kv_write_decode_kernel(
    q_ptr, k_ptr, v_ptr,
    cos_ptr, sin_ptr, pos_ptr,
    k_cache_ptr, v_cache_ptr,
    n_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rd: tl.constexpr,
    max_len,
):
    b = tl.program_id(0)
    pos = tl.load(pos_ptr)
    half_rd = rd // 2
    d_offs = tl.arange(0, head_dim)
    r_offs = tl.arange(0, rd // 2)
    cos_v = tl.load(cos_ptr + pos * half_rd + r_offs).to(tl.float32)
    sin_v = tl.load(sin_ptr + pos * half_rd + r_offs).to(tl.float32)

    for h in range(n_heads):
        q_off = (b * n_heads + h) * head_dim
        q1 = tl.load(q_ptr + q_off + r_offs).to(tl.float32)
        q2 = tl.load(q_ptr + q_off + half_rd + r_offs).to(tl.float32)
        tl.store(q_ptr + q_off + r_offs, (q1 * cos_v - q2 * sin_v).to(tl.bfloat16))
        tl.store(q_ptr + q_off + half_rd + r_offs, (q2 * cos_v + q1 * sin_v).to(tl.bfloat16))

    for kh in range(n_kv_heads):
        k_off = (b * n_kv_heads + kh) * head_dim
        k1 = tl.load(k_ptr + k_off + r_offs).to(tl.float32)
        k2 = tl.load(k_ptr + k_off + half_rd + r_offs).to(tl.float32)
        kc_base = k_cache_ptr + ((b * n_kv_heads + kh) * max_len + pos) * head_dim
        if head_dim > rd:
            tail_mask = d_offs >= rd
            tl.store(kc_base + d_offs, tl.load(k_ptr + k_off + d_offs, mask=tail_mask, other=0.0), mask=tail_mask)
        tl.store(kc_base + r_offs, (k1 * cos_v - k2 * sin_v).to(tl.bfloat16))
        tl.store(kc_base + half_rd + r_offs, (k2 * cos_v + k1 * sin_v).to(tl.bfloat16))
        vc_base = v_cache_ptr + ((b * n_kv_heads + kh) * max_len + pos) * head_dim
        tl.store(vc_base + d_offs, tl.load(v_ptr + k_off + d_offs))


@triton.jit
def _gqa_decode_attn_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, gate_ptr, out_ptr, pos_ptr,
    n_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    max_len,
    scale,
    BLOCK_N: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // n_heads
    h = bh % n_heads
    kv_h = h // (n_heads // n_kv_heads)

    pos = tl.load(pos_ptr)
    kv_len = pos + 1

    d_offs = tl.arange(0, head_dim)
    q = tl.load(q_ptr + bh * head_dim + d_offs).to(tl.float32) * scale

    m_i = -1e30
    l_i = 0.0
    acc = tl.zeros([head_dim], dtype=tl.float32)

    k_base = k_cache_ptr + (b * n_kv_heads + kv_h) * max_len * head_dim
    v_base = v_cache_ptr + (b * n_kv_heads + kv_h) * max_len * head_dim

    for start_n in range(0, kv_len, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        n_mask = n_offs < kv_len
        k_blk = tl.load(k_base + n_offs[:, None] * head_dim + d_offs[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(k_blk * q[None, :], axis=1)
        qk = tl.where(n_mask, qk, -1e30)
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v_blk = tl.load(v_base + n_offs[:, None] * head_dim + d_offs[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
        m_i = m_new

    out = acc / l_i
    g = tl.load(gate_ptr + bh * head_dim + d_offs).to(tl.float32)
    out = out * tl.sigmoid(g)
    tl.store(out_ptr + bh * head_dim + d_offs, out.to(tl.bfloat16))


@triton.jit
def _int8_gemv_kernel(
    x_ptr, w_ptr, scale_ptr, y_ptr,
    K, N, n_groups,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    n_pid = tl.program_id(1)
    n_offs = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    x_base = x_ptr + b * K
    for g in range(n_groups):
        k_offs = g * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        x_k = tl.load(x_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        w_nk = tl.load(
            w_ptr + n_offs[:, None] * K + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        ).to(tl.float32)
        gs = tl.load(scale_ptr + n_offs * n_groups + g, mask=n_mask, other=0.0)
        acc += tl.sum(w_nk * x_k[None, :], axis=1) * gs

    tl.store(y_ptr + b * N + n_offs, acc.to(tl.bfloat16), mask=n_mask)


@triton.jit
def _int8_gemm_kernel(
    x_ptr, w_ptr, scale_ptr, y_ptr,
    M, N, K, n_groups,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m_pid = tl.program_id(0)
    n_pid = tl.program_id(1)
    m_offs = m_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for g in range(n_groups):
        k_offs = g * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        x_blk = tl.load(
            x_ptr + m_offs[:, None] * K + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_blk = tl.load(
            w_ptr + n_offs[:, None] * K + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        ).to(tl.bfloat16)
        gs = tl.load(scale_ptr + n_offs * n_groups + g, mask=n_mask, other=0.0)
        acc += tl.dot(x_blk, tl.trans(w_blk)) * gs[None, :]

    tl.store(
        y_ptr + m_offs[:, None] * N + n_offs[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def _quantize_int8(w: torch.Tensor, group_size: int = 128):
    N, K = w.shape
    assert K % group_size == 0
    n_groups = K // group_size
    wg = w.float().view(N, n_groups, group_size)
    scale = wg.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    w_q = (wg / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).view(N, K).contiguous()
    return w_q, scale.contiguous()


def int8_linear(x: torch.Tensor, w_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    B, K = x.shape
    N = w_q.shape[0]
    n_groups = scale.shape[1]
    group_size = K // n_groups
    y = torch.empty((B, N), device=x.device, dtype=x.dtype)
    if B < 16:
        BLOCK_N = 4
        _int8_gemv_kernel[(B, triton.cdiv(N, BLOCK_N))](
            x, w_q, scale, y, K, N, n_groups,
            BLOCK_N=BLOCK_N, BLOCK_K=group_size, num_warps=4,
        )
    else:
        BLOCK_M = 16 if B <= 16 else 32
        BLOCK_N = 64
        _int8_gemm_kernel[(triton.cdiv(B, BLOCK_M), triton.cdiv(N, BLOCK_N))](
            x, w_q, scale, y, B, N, K, n_groups,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=group_size, num_warps=4, num_stages=2,
        )
    return y


class Backbone:
    def __init__(self, weights: dict, dims):
        self.dims = dims
        W = weights
        self.device = W["embed_tokens.weight"].device
        self.dtype = W["embed_tokens.weight"].dtype
        self.embed = W["embed_tokens.weight"]
        self.embed_q, self.embed_s = _quantize_int8(self.embed, group_size=64)
        self.final_norm = W["norm.weight"]

        self.layers = []
        for i, t in enumerate(dims.layer_types):
            p = f"layers.{i}."
            W_gu = torch.cat([W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"]], dim=0).contiguous()
            W_gu_q, W_gu_s = _quantize_int8(W_gu)
            down_q, down_s = _quantize_int8(W[p + "mlp.down_proj.weight"], group_size=64)
            L = {
                "type": t,
                "in_norm": W[p + "input_layernorm.weight"],
                "post_norm": W[p + "post_attention_layernorm.weight"],
                "W_gu": W_gu, "W_gu_q": W_gu_q, "W_gu_s": W_gu_s,
                "down": W[p + "mlp.down_proj.weight"], "down_q": down_q, "down_s": down_s,
            }
            if t == "linear_attention":
                q = p + "linear_attn."
                W_qzba = torch.cat([
                    W[q + "in_proj_qkv.weight"],
                    W[q + "in_proj_z.weight"],
                    W[q + "in_proj_b.weight"],
                    W[q + "in_proj_a.weight"],
                ], dim=0).contiguous()
                W_qzba_q, W_qzba_s = _quantize_int8(W_qzba)
                out_q, out_s = _quantize_int8(W[q + "out_proj.weight"])
                L.update(
                    W_qzba=W_qzba, W_qzba_q=W_qzba_q, W_qzba_s=W_qzba_s,
                    out=W[q + "out_proj.weight"], out_q=out_q, out_s=out_s,
                    conv_w=W[q + "conv1d.weight"].squeeze(1).contiguous(),
                    A_log=W[q + "A_log"].float().contiguous(),
                    dt_bias=W[q + "dt_bias"].float().contiguous(),
                    norm_w=W[q + "norm.weight"].float().contiguous(),
                )
            else:
                q = p + "self_attn."
                W_qkv = torch.cat([
                    W[q + "q_proj.weight"],
                    W[q + "k_proj.weight"],
                    W[q + "v_proj.weight"],
                ], dim=0).contiguous()
                W_qkv_q, W_qkv_s = _quantize_int8(W_qkv)
                o_q, o_s = _quantize_int8(W[q + "o_proj.weight"])
                L.update(
                    W_qkv=W_qkv, W_qkv_q=W_qkv_q, W_qkv_s=W_qkv_s,
                    q_out_dim=W[q + "q_proj.weight"].shape[0],
                    kv_out_dim=W[q + "k_proj.weight"].shape[0],
                    o=W[q + "o_proj.weight"], o_q=o_q, o_s=o_s,
                    q_norm=W[q + "q_norm.weight"],
                    k_norm=W[q + "k_norm.weight"],
                )
            self.layers.append(L)

        # Precompute RoPE cos/sin table up to 4352 (4096 + 256)
        max_pos_table = 4608
        inv_freq = 1.0 / (
            dims.rope_theta
            ** (torch.arange(0, dims.rotary_dim, 2, dtype=torch.float32, device=self.device) / dims.rotary_dim)
        )
        pos = torch.arange(0, max_pos_table, device=self.device, dtype=torch.float32)
        freqs = pos[:, None] * inv_freq[None, :]
        self.cos_half = freqs.cos().to(self.dtype).contiguous()
        self.sin_half = freqs.sin().to(self.dtype).contiguous()
        self.cos_full = torch.cat((self.cos_half, self.cos_half), dim=-1).contiguous()
        self.sin_full = torch.cat((self.sin_half, self.sin_half), dim=-1).contiguous()

        self.conv_cache = {}
        self.ssm_cache = {}
        self.k_cache = {}
        self.v_cache = {}
        self.pos = 0
        self.batch = 0
        self.max_len = 0

        self._graph = None
        self._graph_key = None
        self._static_ids = None
        self._static_pos = None
        self._static_logits = None

    def _alloc_caches(self, B: int, max_len: int):
        d = self.dims
        if self.batch == B and self.max_len == max_len:
            return
        self._graph = None
        self._graph_key = None
        self.conv_cache = {}
        self.ssm_cache = {}
        self.k_cache = {}
        self.v_cache = {}
        for i in d.gdn_layers:
            self.conv_cache[i] = torch.zeros(B, d.conv_dim, d.conv_k, device=self.device, dtype=self.dtype)
            self.ssm_cache[i] = torch.zeros(B, d.lin_heads, d.lin_dk, d.lin_dv, device=self.device, dtype=torch.float32)
        for i in d.attn_layers:
            self.k_cache[i] = torch.zeros(B, d.n_kv_heads, max_len, d.head_dim, device=self.device, dtype=self.dtype)
            self.v_cache[i] = torch.zeros(B, d.n_kv_heads, max_len, d.head_dim, device=self.device, dtype=self.dtype)
        self.batch = B
        self.max_len = max_len

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
        d = self.dims
        B, T = input_ids.shape
        self._alloc_caches(B, max_len)
        self.pos = T

        h = F.embedding(input_ids, self.embed)
        rd = d.rotary_dim

        qkv_size = d.conv_dim
        z_size = d.lin_heads * d.lin_dv
        h_size = d.lin_heads

        scale_log2 = (d.head_dim ** -0.5) * 1.4426950408889634
        BLOCK_M, BLOCK_N = 32, 32

        x = rmsnorm_zc_fast(h, self.layers[0]["in_norm"], d.eps)
        for i, L in enumerate(self.layers):
            if L["type"] == "linear_attention":
                qzba = F.linear(x, L["W_qzba"])
                qkv = qzba[..., :qkv_size]
                z = qzba[..., qkv_size:qkv_size + z_size]
                b_proj = qzba[..., qkv_size + z_size:qkv_size + z_size + h_size].contiguous()
                a_proj = qzba[..., qkv_size + z_size + h_size:].contiguous()

                qkv, cs = conv1d_prefill(qkv, L["conv_w"])
                self.conv_cache[i].copy_(cs)
                o, ss = gdn_prefill(qkv, a_proj, b_proj, L["A_log"], L["dt_bias"])
                self.ssm_cache[i].copy_(ss)
                y = gated_rmsnorm_strided(o.reshape(-1, d.lin_dv), z.view(-1, d.lin_heads, d.lin_dv), L["norm_w"], d.eps)
                attn_out = F.linear(y.reshape(B, T, -1), L["out"])
            else:
                qkv = F.linear(x, L["W_qkv"])
                q_end = L["q_out_dim"]
                k_end = q_end + L["kv_out_dim"]
                qg = qkv[..., :q_end].view(B, T, d.n_heads, 2 * d.head_dim)
                q = rmsnorm_zc_fast(qg[..., :d.head_dim].contiguous(), L["q_norm"], d.eps)
                gate = qg[..., d.head_dim:].contiguous()
                k = rmsnorm_zc_fast(qkv[..., q_end:k_end].view(B, T, d.n_kv_heads, d.head_dim).contiguous(), L["k_norm"], d.eps)
                v = qkv[..., k_end:].view(B, T, d.n_kv_heads, d.head_dim).contiguous()

                _rope_kv_write_prefill_kernel[(B, T)](
                    q, k, v,
                    self.cos_half, self.sin_half,
                    self.k_cache[i], self.v_cache[i],
                    T, n_heads=d.n_heads, n_kv_heads=d.n_kv_heads,
                    head_dim=d.head_dim, rd=rd, max_len=self.max_len,
                    num_warps=4,
                )
                out = torch.empty((B, T, d.n_heads * d.head_dim), device=self.device, dtype=self.dtype)
                _flash_attn_prefill_kernel[(B * d.n_heads, triton.cdiv(T, BLOCK_M))](
                    q, self.k_cache[i], self.v_cache[i], gate, out,
                    T, n_heads=d.n_heads, n_kv_heads=d.n_kv_heads,
                    head_dim=d.head_dim, max_len=self.max_len, scale_log2=scale_log2,
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                    num_warps=4, num_stages=2,
                )
                attn_out = F.linear(out, L["o"])

            x_mlp = add_rmsnorm_zc_fast(h, attn_out, L["post_norm"], d.eps)
            mlp_out = F.linear(swiglu_fast(F.linear(x_mlp, L["W_gu"])), L["down"])

            if i + 1 < len(self.layers):
                x = add_rmsnorm_zc_fast(h, mlp_out, self.layers[i + 1]["in_norm"], d.eps)
            else:
                x = add_rmsnorm_zc_fast(h, mlp_out, self.final_norm, d.eps)

        return F.linear(x[:, -1], self.embed)

    def _decode_step_impl(self, input_ids: torch.Tensor, pos_t: torch.Tensor) -> torch.Tensor:
        d = self.dims
        B = input_ids.shape[0]
        h = F.embedding(input_ids, self.embed)

        qkv_size = d.conv_dim
        z_size = d.lin_heads * d.lin_dv
        h_size = d.lin_heads
        scale = d.head_dim ** -0.5

        x = rmsnorm_zc_fast(h, self.layers[0]["in_norm"], d.eps)
        for i, L in enumerate(self.layers):
            if L["type"] == "linear_attention":
                qzba = int8_linear(x, L["W_qzba_q"], L["W_qzba_s"])
                qkv = qzba[:, :qkv_size]
                z = qzba[:, qkv_size:qkv_size + z_size]
                b_proj = qzba[:, qkv_size + z_size:qkv_size + z_size + h_size].contiguous()
                a_proj = qzba[:, qkv_size + z_size + h_size:].contiguous()

                q1 = conv1d_decode(qkv, self.conv_cache[i], L["conv_w"])
                o = gdn_decode(q1, a_proj, b_proj, L["A_log"], L["dt_bias"], self.ssm_cache[i])
                y = gated_rmsnorm_strided(o.reshape(-1, d.lin_dv), z.view(-1, d.lin_heads, d.lin_dv), L["norm_w"], d.eps)
                attn_out = int8_linear(y.reshape(B, -1), L["out_q"], L["out_s"])
            else:
                qkv = int8_linear(x, L["W_qkv_q"], L["W_qkv_s"])
                q_end = L["q_out_dim"]
                k_end = q_end + L["kv_out_dim"]
                qg = qkv[:, :q_end].view(B, d.n_heads, 2 * d.head_dim)
                q = qg[:, :, :d.head_dim].contiguous()
                gate = qg[:, :, d.head_dim:].reshape(B, -1).contiguous()
                q = rmsnorm_zc_fast(q, L["q_norm"], d.eps)
                k = rmsnorm_zc_fast(qkv[:, q_end:k_end].view(B, d.n_kv_heads, d.head_dim).contiguous(), L["k_norm"], d.eps)
                v = qkv[:, k_end:].view(B, d.n_kv_heads, d.head_dim).contiguous()

                _rope_kv_write_decode_kernel[(B,)](
                    q, k, v,
                    self.cos_half, self.sin_half, pos_t,
                    self.k_cache[i], self.v_cache[i],
                    n_heads=d.n_heads, n_kv_heads=d.n_kv_heads,
                    head_dim=d.head_dim, rd=d.rotary_dim, max_len=self.max_len,
                    num_warps=4,
                )
                out = torch.empty((B, d.n_heads * d.head_dim), device=self.device, dtype=self.dtype)
                _gqa_decode_attn_kernel[(B * d.n_heads,)](
                    q, self.k_cache[i], self.v_cache[i], gate, out, pos_t,
                    n_heads=d.n_heads, n_kv_heads=d.n_kv_heads,
                    head_dim=d.head_dim, max_len=self.max_len, scale=scale,
                    BLOCK_N=64, num_warps=4,
                )
                attn_out = int8_linear(out, L["o_q"], L["o_s"])

            x_mlp = add_rmsnorm_zc_fast(h, attn_out, L["post_norm"], d.eps)
            mlp_out = int8_linear(swiglu_fast(int8_linear(x_mlp, L["W_gu_q"], L["W_gu_s"])), L["down_q"], L["down_s"])

            if i + 1 < len(self.layers):
                x = add_rmsnorm_zc_fast(h, mlp_out, self.layers[i + 1]["in_norm"], d.eps)
            else:
                x = add_rmsnorm_zc_fast(h, mlp_out, self.final_norm, d.eps)

        return int8_linear(x, self.embed_q, self.embed_s)

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        key = (self.batch, self.max_len)
        if self._graph is None or self._graph_key != key:
            # Save conv & ssm state before warmup+capture so step 0 is exact
            saved_conv = {i: c.clone() for i, c in self.conv_cache.items()}
            saved_ssm = {i: s.clone() for i, s in self.ssm_cache.items()}

            self._static_ids = torch.empty_like(input_ids)
            self._static_pos = torch.tensor([self.pos], device=self.device, dtype=torch.int32)
            self._static_ids.copy_(input_ids)

            # Warmup on side stream
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _ = self._decode_step_impl(self._static_ids, self._static_pos)
            torch.cuda.current_stream().wait_stream(s)

            # Capture graph
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._static_logits = self._decode_step_impl(self._static_ids, self._static_pos)
            self._graph = g
            self._graph_key = key

            # Restore real state before replaying step 0
            for i, c in saved_conv.items():
                self.conv_cache[i].copy_(c)
            for i, s_t in saved_ssm.items():
                self.ssm_cache[i].copy_(s_t)

        self._static_ids.copy_(input_ids)
        self._static_pos.fill_(self.pos)
        self._graph.replay()
        self.pos += 1
        return self._static_logits
