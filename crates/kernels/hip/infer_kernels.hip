#include "arch_compat.h"
#include "iq_tables.h"

__device__ __forceinline__ void scoria_get_scale_min_k4(int j,
                                                        const unsigned char* q,
                                                        unsigned char* d_out,
                                                        unsigned char* m_out) {
    if (j < 4) {
        *d_out = q[j] & 63u;
        *m_out = q[j + 4] & 63u;
    } else {
        *d_out = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        *m_out = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

extern "C" __global__ void embed_lookup_f32(const unsigned char* __restrict__ table,
                                            const unsigned* __restrict__ token_ids,
                                            float* __restrict__ out,
                                            unsigned n_tokens,
                                            unsigned n_embd) {
    unsigned tok = blockIdx.x;
    if (tok >= n_tokens) return;
    unsigned tid = threadIdx.x;
    const float* row = (const float*)table + (size_t)token_ids[tok] * n_embd;
    float* dst = out + (size_t)tok * n_embd;
    for (unsigned i = tid; i < n_embd; i += blockDim.x) {
        dst[i] = row[i];
    }
}

extern "C" __global__ void embed_lookup_f16(const unsigned char* __restrict__ table,
                                            const unsigned* __restrict__ token_ids,
                                            float* __restrict__ out,
                                            unsigned n_tokens,
                                            unsigned n_embd) {
    unsigned tok = blockIdx.x;
    if (tok >= n_tokens) return;
    unsigned tid = threadIdx.x;
    const unsigned char* row = table + (size_t)token_ids[tok] * n_embd * 2u;
    float* dst = out + (size_t)tok * n_embd;
    for (unsigned i = tid; i < n_embd; i += blockDim.x) {
        dst[i] = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(row + (size_t)i * 2u));
    }
}

extern "C" __global__ void embed_lookup_q8_0(const unsigned char* __restrict__ table,
                                             const unsigned* __restrict__ token_ids,
                                             float* __restrict__ out,
                                             unsigned n_tokens,
                                             unsigned n_embd) {
    unsigned tok = blockIdx.x;
    if (tok >= n_tokens) return;
    unsigned tid = threadIdx.x;
    unsigned nb = n_embd / 32u;
    const unsigned char* row = table + (size_t)token_ids[tok] * nb * 34u;
    float* dst = out + (size_t)tok * n_embd;
    for (unsigned idx = tid; idx < n_embd; idx += blockDim.x) {
        unsigned b = idx >> 5;
        unsigned j = idx & 31u;
        const unsigned char* blk = row + (size_t)b * 34u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        signed char q = (signed char)blk[2u + j];
        dst[idx] = d * (float)q;
    }
}

extern "C" __global__ void embed_lookup_q4_k(const unsigned char* __restrict__ table,
                                             const unsigned* __restrict__ token_ids,
                                             float* __restrict__ out,
                                             unsigned n_tokens,
                                             unsigned n_embd) {
    unsigned tok = blockIdx.x;
    if (tok >= n_tokens) return;
    unsigned tid = threadIdx.x;
    unsigned nb = n_embd / 256u;
    const unsigned char* row = table + (size_t)token_ids[tok] * nb * 144u;
    float* dst = out + (size_t)tok * n_embd;
    for (unsigned b = tid; b < nb; b += blockDim.x) {
        const unsigned char* blk = row + (size_t)b * 144u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        float dmin = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk + 2));
        const unsigned char* scales = blk + 4;
        const unsigned char* qs = blk + 16;
        float* y = dst + (size_t)b * 256u;
        int is = 0;
        for (int c = 0; c < 4; ++c) {
            unsigned char sc1, m1, sc2, m2;
            scoria_get_scale_min_k4(is, scales, &sc1, &m1);
            scoria_get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;
            const unsigned char* q = qs + c * 32;
            for (int l = 0; l < 32; ++l) {
                y[c * 64 + l] = d1 * (float)(q[l] & 0x0Fu) - min1;
                y[c * 64 + 32 + l] = d2 * (float)(q[l] >> 4) - min2;
            }
            is += 2;
        }
    }
}

// Q5_K (176 bytes per 256 elements): d, dmin, 12 packed scale/min bytes, a 32-byte high-bit
// plane and 128 nibble bytes. `token_embd` in this checkpoint is Q5_K, so a captured decode
// needs this lookup to produce its input row without a host dequantisation.
extern "C" __global__ void embed_lookup_q5_k(const unsigned char* __restrict__ table,
                                             const unsigned* __restrict__ token_ids,
                                             float* __restrict__ out,
                                             unsigned n_tokens,
                                             unsigned n_embd) {
    unsigned tok = blockIdx.x;
    if (tok >= n_tokens) return;
    unsigned tid = threadIdx.x;
    unsigned nb = n_embd / 256u;
    const unsigned char* row = table + (size_t)token_ids[tok] * nb * 176u;
    float* dst = out + (size_t)tok * n_embd;
    for (unsigned b = tid; b < nb; b += blockDim.x) {
        const unsigned char* blk = row + (size_t)b * 176u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        float dmin = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk + 2u));
        const unsigned char* scales = blk + 4u;
        const unsigned char* qh = blk + 16u;
        const unsigned char* qs = blk + 48u;
        float* y = dst + (size_t)b * 256u;
        int is = 0;
        unsigned u1 = 1u;
        unsigned u2 = 2u;
        for (int c = 0; c < 4; ++c) {
            unsigned char sc1, m1, sc2, m2;
            scoria_get_scale_min_k4(is, scales, &sc1, &m1);
            scoria_get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;
            const unsigned char* q = qs + c * 32;
            for (int l = 0; l < 32; ++l) {
                float hi1 = (qh[l] & u1) ? 16.0f : 0.0f;
                float hi2 = (qh[l] & u2) ? 16.0f : 0.0f;
                y[c * 64 + l] = d1 * ((float)(q[l] & 0x0Fu) + hi1) - min1;
                y[c * 64 + 32 + l] = d2 * ((float)(q[l] >> 4) + hi2) - min2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

extern "C" __global__ void embed_lookup_q6_k(const unsigned char* __restrict__ table,
                                             const unsigned* __restrict__ token_ids,
                                             float* __restrict__ out,
                                             unsigned n_tokens,
                                             unsigned n_embd) {
    unsigned tok = blockIdx.x;
    if (tok >= n_tokens) return;
    unsigned tid = threadIdx.x;
    unsigned nb = n_embd / 256u;
    const unsigned char* row = table + (size_t)token_ids[tok] * nb * 210u;
    float* dst = out + (size_t)tok * n_embd;
    for (unsigned b = tid; b < nb; b += blockDim.x) {
        const unsigned char* blk = row + (size_t)b * 210u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk + 208u));
        const signed char* sc = (const signed char*)(blk + 192u);
        float* y = dst + (size_t)b * 256u;
        for (unsigned half = 0; half < 2u; ++half) {
            const unsigned char* ql = blk + (size_t)half * 64u;
            const unsigned char* qh = blk + 128u + (size_t)half * 32u;
            const signed char* s = sc + (size_t)half * 8u;
            float* yy = y + (size_t)half * 128u;
            for (unsigned l = 0; l < 32u; ++l) {
                unsigned is = l >> 4;
                int q1 = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                yy[l] = d * (float)s[is + 0u] * (float)q1;
                yy[l + 32u] = d * (float)s[is + 2u] * (float)q2;
                yy[l + 64u] = d * (float)s[is + 4u] * (float)q3;
                yy[l + 96u] = d * (float)s[is + 6u] * (float)q4;
            }
        }
    }
}

extern "C" __global__ void rmsnorm_f32(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       float* __restrict__ out,
                                       unsigned n_tokens,
                                       unsigned n_embd,
                                       float eps) {
    unsigned tok = blockIdx.x;
    if (tok >= n_tokens) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;

    const float* x_row = x + (size_t)tok * n_embd;
    float* out_row = out + (size_t)tok * n_embd;

    float ss = 0.0f;
    if ((n_embd & 3u) == 0u) {
        unsigned n4 = n_embd >> 2;
        const float4* x4 = (const float4*)x_row;
        for (unsigned i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (unsigned i = tid; i < n_embd; i += blockDim.x) {
            float v = x_row[i];
            ss += v * v;
        }
    }
    float wsum = scoria_wave_sum(ss);
    __shared__ float s_sums[32];
    __shared__ float s_inv;
    if (lane == 0) {
        s_sums[wave_id] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (unsigned k = 0; k < n_waves; ++k) {
            total += s_sums[k];
        }
        s_inv = rsqrtf(total / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = s_inv;
    if ((n_embd & 3u) == 0u) {
        unsigned n4 = n_embd >> 2;
        const float4* x4 = (const float4*)x_row;
        const float4* w4 = (const float4*)w;
        float4* out4 = (float4*)out_row;
        for (unsigned i = tid; i < n4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 wv = w4[i];
            float4 ov = {xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w};
            out4[i] = ov;
        }
    } else {
        for (unsigned i = tid; i < n_embd; i += blockDim.x) {
            out_row[i] = x_row[i] * inv * w[i];
        }
    }
}

// Qwen3 per-head RMSNorm over `head_dim` for Q and K, applied before RoPE.
// One wave per (token, head); head_dim is typically 128 so each lane owns one float4.
extern "C" __global__ void qk_rmsnorm_f32(float* __restrict__ q,
                                          float* __restrict__ k,
                                          const float* __restrict__ q_w,
                                          const float* __restrict__ k_w,
                                          unsigned m,
                                          unsigned n_heads,
                                          unsigned n_kv_heads,
                                          unsigned head_dim,
                                          float eps) {
    unsigned tok = blockIdx.x;
    unsigned h = blockIdx.y;
    if (tok >= m || h >= (n_heads + n_kv_heads)) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;

    float* vec;
    const float* w;
    if (h < n_heads) {
        vec = q + ((size_t)tok * n_heads + h) * head_dim;
        w = q_w;
    } else {
        vec = k + ((size_t)tok * n_kv_heads + (h - n_heads)) * head_dim;
        w = k_w;
    }

    float ss = 0.0f;
    if ((head_dim & 3u) == 0u) {
        unsigned n4 = head_dim >> 2;
        const float4* v4 = (const float4*)vec;
        for (unsigned i = lane; i < n4; i += SCORIA_WAVE_SIZE) {
            float4 v = v4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float total = scoria_wave_sum(ss);
        float inv = rsqrtf(total / (float)head_dim + eps);
        float4* o4 = (float4*)vec;
        const float4* w4 = (const float4*)w;
        for (unsigned i = lane; i < n4; i += SCORIA_WAVE_SIZE) {
            float4 v = o4[i];
            float4 wv = w4[i];
            float4 ov = {v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w};
            o4[i] = ov;
        }
    } else {
        for (unsigned i = lane; i < head_dim; i += SCORIA_WAVE_SIZE) {
            float v = vec[i];
            ss += v * v;
        }
        float total = scoria_wave_sum(ss);
        float inv = rsqrtf(total / (float)head_dim + eps);
        for (unsigned i = lane; i < head_dim; i += SCORIA_WAVE_SIZE) {
            vec[i] = vec[i] * inv * w[i];
        }
    }
}

extern "C" __global__ void linear_f32(const unsigned char* __restrict__ weight,
                                      const float* __restrict__ x,
                                      const float* __restrict__ bias,
                                      float* __restrict__ y,
                                      unsigned m,
                                      unsigned n,
                                      unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    const float* w_row = (const float*)weight + (size_t)row * k;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned i = lane; i < k; i += SCORIA_WAVE_SIZE) {
        acc += w_row[i] * x_row[i];
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_f16(const unsigned char* __restrict__ weight,
                                      const float* __restrict__ x,
                                      const float* __restrict__ bias,
                                      float* __restrict__ y,
                                      unsigned m,
                                      unsigned n,
                                      unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    const unsigned char* w_row = weight + (size_t)row * k * 2u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned i = lane; i < k; i += SCORIA_WAVE_SIZE) {
        float w = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(w_row + (size_t)i * 2u));
        acc += w * x_row[i];
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_q5_0(const unsigned char* __restrict__ weight,
                                       const float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       float* __restrict__ y,
                                       unsigned m,
                                       unsigned n,
                                       unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 32u;
    const unsigned char* w_row = weight + (size_t)row * nb * 22u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 22u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        unsigned qh = scoria_read_u32_unaligned(blk + 2);
        const unsigned char* qs = blk + 6;
        const float* xp = x_row + (size_t)b * 32u;
        float blk_sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            unsigned xh_0 = ((qh >> j) << 4) & 0x10u;
            unsigned xh_1 = (qh >> (j + 12)) & 0x10u;
            int x0 = (int)((qs[j] & 0x0Fu) | xh_0) - 16;
            int x1 = (int)((qs[j] >> 4) | xh_1) - 16;
            blk_sum += (float)x0 * xp[j] + (float)x1 * xp[j + 16];
        }
        acc += d * blk_sum;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

// Q5_K (GGML type 13): 176 bytes per 256 elements -- `d` and `dmin` as f16, 12 bytes of
// packed 6-bit scale/min pairs, a 32-byte high-bit plane, then 128 bytes of nibbles.
//
// A super-block is eight 32-element sub-blocks, each with its own (scale, min). The lane
// mapping here is **lane -> sub-block**, not lane -> super-block: `k = 2304` is only nine
// super-blocks, so the obvious mapping leaves 23 of 32 lanes idle on every iteration and
// measured a third of this kernel's bandwidth. With sub-blocks all 32 lanes are busy, and
// the whole row is covered in `ceil(k/32/32)` passes.
extern "C" __global__ void linear_q5_k(const unsigned char* __restrict__ weight,
                                       const float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       float* __restrict__ y,
                                       unsigned m,
                                       unsigned n,
                                       unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m || k < 256u || (k & 255u) != 0u) return;

    unsigned nsub = k >> 5;  // 32-element sub-blocks in the row
    const unsigned char* w_row = weight + (size_t)row * (k >> 8) * 176u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned s0 = 0u; s0 < nsub; s0 += SCORIA_WAVE_SIZE) {
        unsigned sb = s0 + lane;
        bool active = sb < nsub;
        unsigned sidx = active ? sb : 0u;
        unsigned blk_i = sidx >> 3;      // super-block within the row
        unsigned j = (sidx & 7u) >> 1;   // 64-element group inside the super-block
        unsigned hi = sidx & 1u;         // low or high nibble plane
        const unsigned char* blk = w_row + (size_t)blk_i * 176u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        float dmin = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk + 2u));
        unsigned char sc, mn;
        scoria_get_scale_min_k4(2u * j + hi, blk + 4u, &sc, &mn);
        float d1 = d * (float)sc;
        float m1 = dmin * (float)mn;
        const unsigned char* qh = blk + 16u;
        const unsigned char* q = blk + 48u + j * 32u;
        unsigned bit = (hi ? 2u : 1u) << (2u * j);
        unsigned shift = hi ? 4u : 0u;
        const float* xp = x_row + (size_t)sidx * 32u;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float4 xv = *(const float4*)(xp + e * 4);
            unsigned qv = scoria_read_u32_unaligned(q + e * 4);
            unsigned hv = scoria_read_u32_unaligned(qh + e * 4);
            float w0 = d1 * (float)((qv >> shift) & 0x0Fu) - m1;
            float w1 = d1 * (float)((qv >> (8u + shift)) & 0x0Fu) - m1;
            float w2 = d1 * (float)((qv >> (16u + shift)) & 0x0Fu) - m1;
            float w3 = d1 * (float)((qv >> (24u + shift)) & 0x0Fu) - m1;
            // The high-bit plane is one byte per element, so the mask has to be tested in
            // its own byte. Testing `hv & bit` once tests the lowest byte four times, which
            // silently adds 16*d1 to the wrong elements.
            float sixteen = 16.0f * d1;
            if (hv & bit) w0 += sixteen;
            if (hv & (bit << 8)) w1 += sixteen;
            if (hv & (bit << 16)) w2 += sixteen;
            if (hv & (bit << 24)) w3 += sixteen;
            dot += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
        if (active) acc += dot;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

// BF16: the same shape as `linear_f16` with the exponent reinterpreted, one wave per row.
// `inkling2_loop` stores `attn_sink_proj` and the K/V convolution projections this way.
extern "C" __global__ void linear_bf16(const unsigned char* __restrict__ weight,
                                       const float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       float* __restrict__ y,
                                       unsigned m,
                                       unsigned n,
                                       unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    const unsigned char* w_row = weight + (size_t)row * k * 2u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned i = lane; i < k; i += SCORIA_WAVE_SIZE) {
        unsigned bits = (unsigned)scoria_read_u16_unaligned(w_row + (size_t)i * 2u) << 16;
        acc += __uint_as_float(bits) * x_row[i];
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_q8_0(const unsigned char* __restrict__ weight,
                                       const float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       float* __restrict__ y,
                                       unsigned m,
                                       unsigned n,
                                       unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 32u;
    const unsigned char* w_row = weight + (size_t)row * nb * 34u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 34u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        const signed char* qs = (const signed char*)(blk + 2);
        const float* xp = x_row + (size_t)b * 32u;
        float blk_sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            blk_sum += (float)qs[j] * xp[j];
        }
        acc += d * blk_sum;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

// NVFP4 (GGML type 40) single-token GEMV: 36 bytes per 64 elements -- four unsigned
// E4M3 scales (one per 16-element sub-block) followed by 32 bytes of packed E2M1 nibbles.
// Transcribed from `crates/gguf/src/dequant.rs::dequant_row_nvfp4`, including the halving
// of the scale (the E2M1 table is doubled) and the low-nibble-first ordering within a
// sub-block: element `s*16 + j` is `qs[j] & 0xF`, element `s*16 + 8 + j` is `qs[j] >> 4`.
//
// One lane takes one 64-element block, reading its 36 contiguous bytes, so the wave reads
// a row in order and no lane re-reads a scale.
__device__ __forceinline__ float scoria_e2m1(unsigned code) {
    // 0..7 -> 0,1,2,3,4,6,8,12; 8..15 -> the same magnitudes negated.
    unsigned mag = code & 7u;
    float v;
    switch (mag) {
        case 0: v = 0.0f; break;
        case 1: v = 1.0f; break;
        case 2: v = 2.0f; break;
        case 3: v = 3.0f; break;
        case 4: v = 4.0f; break;
        case 5: v = 6.0f; break;
        case 6: v = 8.0f; break;
        default: v = 12.0f; break;
    }
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float scoria_ue4m3(unsigned x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    unsigned exp = (x >> 3) & 0xFu;
    float man = (float)(x & 0x7u);
    float raw = (exp == 0u) ? man * 0.001953125f            // 2^-9
                            : (1.0f + man * 0.125f) * exp2f((float)((int)exp - 7));
    return raw * 0.5f;
}

extern "C" __global__ void linear_nvfp4(const unsigned char* __restrict__ weight,
                                        const float* __restrict__ x,
                                        const float* __restrict__ bias,
                                        float* __restrict__ y,
                                        unsigned m,
                                        unsigned n,
                                        unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m || k < 64u) return;

    unsigned e2m1_lut = __float_as_uint(scoria_e2m1(lane & 15u));
    unsigned nb = k / 64u;
    const unsigned char* w_row = weight + (size_t)row * nb * 36u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    // Iterate by wave-sized chunks so all 32 lanes stay active across scoria_lut16 even when nb < 16.
    for (unsigned b0 = 0u; b0 < nb; b0 += SCORIA_WAVE_SIZE) {
        bool active = (b0 + lane) < nb;
        unsigned b = active ? (b0 + lane) : 0u;
        const unsigned char* blk = w_row + (size_t)b * 36u;
        const float* xp = x_row + (size_t)b * 64u;
        float blk_acc = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            float d = scoria_ue4m3((unsigned)blk[s]);
            const unsigned char* qs = blk + 4 + s * 8;
            float sub = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned char byte = qs[j];
                float w0 = __uint_as_float(scoria_lut16(e2m1_lut, (unsigned)(byte & 0x0Fu)));
                float w1 = __uint_as_float(scoria_lut16(e2m1_lut, (unsigned)(byte >> 4)));
                sub += w0 * xp[s * 16 + j];
                sub += w1 * xp[s * 16 + 8 + j];
            }
            blk_acc += d * sub;
        }
        if (active) {
            acc += blk_acc;
        }
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

// IQ4_NL (GGML type 20): 18 bytes per 32 elements -- an f16 scale and 16 bytes of packed
// nibbles indexing a 16-level codebook. Low nibble of byte j is element j, high nibble is
// element j+16. Transcribed from `dequant_row_iq4_nl`; the codebook is non-uniform
// ([-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113]), so it uses scoria_lut16
// (`v_permlane16_var_b32` on RDNA 4, `ds_bpermute` on CDNA).
__device__ __forceinline__ float scoria_iq4nl(unsigned code) {
    switch (code & 15u) {
        case 0: return -127.0f;
        case 1: return -104.0f;
        case 2: return -83.0f;
        case 3: return -65.0f;
        case 4: return -49.0f;
        case 5: return -35.0f;
        case 6: return -22.0f;
        case 7: return -10.0f;
        case 8: return 1.0f;
        case 9: return 13.0f;
        case 10: return 25.0f;
        case 11: return 38.0f;
        case 12: return 53.0f;
        case 13: return 69.0f;
        case 14: return 89.0f;
        default: return 113.0f;
    }
}

extern "C" __global__ void linear_iq4nl(const unsigned char* __restrict__ weight,
                                        const float* __restrict__ x,
                                        const float* __restrict__ bias,
                                        float* __restrict__ y,
                                        unsigned m,
                                        unsigned n,
                                        unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m || k < 32u) return;

    unsigned iq4nl_lut = __float_as_uint(scoria_iq4nl(lane & 15u));
    unsigned nb = k / 32u;
    const unsigned char* w_row = weight + (size_t)row * nb * 18u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b0 = 0u; b0 < nb; b0 += SCORIA_WAVE_SIZE) {
        bool active = (b0 + lane) < nb;
        unsigned b = active ? (b0 + lane) : 0u;
        const unsigned char* blk = w_row + (size_t)b * 18u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        const unsigned char* qs = blk + 2;
        const float* xp = x_row + (size_t)b * 32u;
        float blk_sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            unsigned char byte = qs[j];
            float w0 = __uint_as_float(scoria_lut16(iq4nl_lut, (unsigned)(byte & 0x0Fu)));
            float w1 = __uint_as_float(scoria_lut16(iq4nl_lut, (unsigned)(byte >> 4)));
            blk_sum += w0 * xp[j];
            blk_sum += w1 * xp[j + 16];
        }
        if (active) {
            acc += d * blk_sum;
        }
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

// IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S grids and sign tables live in `iq_tables.h`,
// generated from `crates/gguf/src/iq_tables.rs`.
__device__ __forceinline__ float scoria_iq_sign(unsigned signs, unsigned j) {
    return (signs & (1u << j)) ? -1.0f : 1.0f;
}

extern "C" __global__ void linear_iq2_xs(const unsigned char* __restrict__ weight,
                                         const float* __restrict__ x,
                                         const float* __restrict__ bias,
                                         float* __restrict__ y,
                                         unsigned m,
                                         unsigned n,
                                         unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 256u;
    const unsigned char* w_row = weight + (size_t)row * nb * 74u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 74u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        const unsigned char* scales = blk + 66u;
        const float* xp = x_row + (size_t)b * 256u;
        float blk_sum = 0.0f;
        for (unsigned ib32 = 0u; ib32 < 8u; ++ib32) {
            unsigned char sc_byte = scales[ib32];
            float db0 = d * (0.5f + (float)(sc_byte & 0x0Fu)) * 0.25f;
            float db1 = d * (0.5f + (float)(sc_byte >> 4)) * 0.25f;
            for (unsigned l = 0u; l < 4u; ++l) {
                unsigned short code = scoria_read_u16_unaligned(blk + 2u + 2u * (4u * ib32 + l));
                unsigned long long grid = SCORIA_IQ2XS_GRID[code & 511u];
                unsigned signs = (unsigned)SCORIA_KSIGNS_IQ2XS[code >> 9];
                float scale = (l < 2u) ? db0 : db1;
                const float* xg = xp + ib32 * 32u + l * 8u;
                float g_sum = 0.0f;
                #pragma unroll
                for (unsigned j = 0u; j < 8u; ++j) {
                    float w = (float)((unsigned)((grid >> (j * 8u)) & 0xFFull));
                    g_sum += w * scoria_iq_sign(signs, j) * xg[j];
                }
                blk_sum += scale * g_sum;
            }
        }
        acc += blk_sum;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_iq2_s(const unsigned char* __restrict__ weight,
                                        const float* __restrict__ x,
                                        const float* __restrict__ bias,
                                        float* __restrict__ y,
                                        unsigned m,
                                        unsigned n,
                                        unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 256u;
    const unsigned char* w_row = weight + (size_t)row * nb * 82u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 82u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        const unsigned char* qs = blk + 2u;
        const unsigned char* qh = blk + 66u;
        const unsigned char* scales = blk + 74u;
        const float* xp = x_row + (size_t)b * 256u;
        float blk_sum = 0.0f;
        for (unsigned ib32 = 0u; ib32 < 8u; ++ib32) {
            unsigned char sc_byte = scales[ib32];
            unsigned char qh_byte = qh[ib32];
            float db0 = d * (0.5f + (float)(sc_byte & 0x0Fu)) * 0.25f;
            float db1 = d * (0.5f + (float)(sc_byte >> 4)) * 0.25f;
            for (unsigned l = 0u; l < 4u; ++l) {
                unsigned hi = ((unsigned)(qh_byte >> (2u * l)) & 0x03u) << 8;
                unsigned index = (unsigned)qs[4u * ib32 + l] | hi;
                unsigned long long grid = SCORIA_IQ2S_GRID[index];
                unsigned signs = (unsigned)qs[32u + 4u * ib32 + l];
                float scale = (l < 2u) ? db0 : db1;
                const float* xg = xp + ib32 * 32u + l * 8u;
                float g_sum = 0.0f;
                #pragma unroll
                for (unsigned j = 0u; j < 8u; ++j) {
                    float w = (float)((unsigned)((grid >> (j * 8u)) & 0xFFull));
                    g_sum += w * scoria_iq_sign(signs, j) * xg[j];
                }
                blk_sum += scale * g_sum;
            }
        }
        acc += blk_sum;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_iq3_xxs(const unsigned char* __restrict__ weight,
                                          const float* __restrict__ x,
                                          const float* __restrict__ bias,
                                          float* __restrict__ y,
                                          unsigned m,
                                          unsigned n,
                                          unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 256u;
    const unsigned char* w_row = weight + (size_t)row * nb * 98u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 98u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        const unsigned char* qs = blk + 2;
        const float* xp = x_row + (size_t)b * 256u;
        float blk_sum = 0.0f;
        for (unsigned ib32 = 0; ib32 < 8u; ++ib32) {
            unsigned aux = (unsigned)qs[64 + 4 * ib32]
                         | ((unsigned)qs[65 + 4 * ib32] << 8)
                         | ((unsigned)qs[66 + 4 * ib32] << 16)
                         | ((unsigned)qs[67 + 4 * ib32] << 24);
            float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (unsigned l = 0; l < 4u; ++l) {
                unsigned signs = (unsigned)SCORIA_KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
                unsigned g1 = SCORIA_IQ3XXS_GRID[(unsigned)qs[8u * ib32 + 2u * l]];
                unsigned g2 = SCORIA_IQ3XXS_GRID[(unsigned)qs[8u * ib32 + 2u * l + 1u]];
                const float* xg = xp + ib32 * 32u + l * 8u;
                float g_sum = 0.0f;
                #pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) {
                    g_sum += (float)((g1 >> (j * 8u)) & 0xFFu) * scoria_iq_sign(signs, j) * xg[j];
                    g_sum += (float)((g2 >> (j * 8u)) & 0xFFu) * scoria_iq_sign(signs, j + 4u) * xg[j + 4u];
                }
                blk_sum += db * g_sum;
            }
        }
        acc += blk_sum;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_iq3_s(const unsigned char* __restrict__ weight,
                                        const float* __restrict__ x,
                                        const float* __restrict__ bias,
                                        float* __restrict__ y,
                                        unsigned m,
                                        unsigned n,
                                        unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 256u;
    const unsigned char* w_row = weight + (size_t)row * nb * 110u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 110u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        const unsigned char* qs = blk + 2u;
        const unsigned char* qh = blk + 66u;
        const unsigned char* signs = blk + 74u;
        const unsigned char* scales = blk + 106u;
        const float* xp = x_row + (size_t)b * 256u;
        float blk_sum = 0.0f;
        for (unsigned pair = 0u; pair < 4u; ++pair) {
            unsigned char sc_byte = scales[pair];
            float db0 = d * (1.0f + 2.0f * (float)(sc_byte & 0x0Fu));
            float db1 = d * (1.0f + 2.0f * (float)(sc_byte >> 4));
            for (unsigned half = 0u; half < 2u; ++half) {
                float db = (half == 0u) ? db0 : db1;
                unsigned qs_base = 16u * pair + 8u * half;
                unsigned sign_base = 8u * pair + 4u * half;
                unsigned char hi = qh[2u * pair + half];
                const float* xh = xp + pair * 64u + half * 32u;
                float half_sum = 0.0f;
                for (unsigned l = 0u; l < 4u; ++l) {
                    unsigned bit1 = (hi >> (2u * l)) & 1u;
                    unsigned bit2 = (hi >> (2u * l + 1u)) & 1u;
                    unsigned i1 = (unsigned)qs[qs_base + 2u * l] | (bit1 << 8);
                    unsigned i2 = (unsigned)qs[qs_base + 2u * l + 1u] | (bit2 << 8);
                    unsigned g1 = SCORIA_IQ3S_GRID[i1];
                    unsigned g2 = SCORIA_IQ3S_GRID[i2];
                    unsigned sign = (unsigned)signs[sign_base + l];
                    const float* xg = xh + l * 8u;
                    #pragma unroll
                    for (unsigned j = 0u; j < 4u; ++j) {
                        half_sum += (float)((g1 >> (j * 8u)) & 0xFFu) * scoria_iq_sign(sign, j) * xg[j];
                        half_sum += (float)((g2 >> (j * 8u)) & 0xFFu) * scoria_iq_sign(sign, j + 4u) * xg[j + 4u];
                    }
                }
                blk_sum += db * half_sum;
            }
        }
        acc += blk_sum;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_q3_k(const unsigned char* __restrict__ weight,
                                       const float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       float* __restrict__ y,
                                       unsigned m,
                                       unsigned n,
                                       unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 256u;
    const unsigned char* w_row = weight + (size_t)row * nb * 110u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 110u;
        const unsigned char* hmask = blk;
        const unsigned char* qsrc = blk + 32u;
        float d_all = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk + 108u));
        const float* xp = x_row + (size_t)b * 256u;

        unsigned a0 = scoria_read_u32_unaligned(blk + 96u);
        unsigned a1 = scoria_read_u32_unaligned(blk + 100u);
        unsigned tmp = scoria_read_u32_unaligned(blk + 104u);
        const unsigned kmask1 = 0x03030303u;
        const unsigned kmask2 = 0x0f0f0f0fu;
        unsigned sc_words[4];
        sc_words[0] = (a0 & kmask2) | ((tmp & kmask1) << 4);
        sc_words[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
        sc_words[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        sc_words[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);

        float blk_sum = 0.0f;
        unsigned is = 0u;
        for (unsigned half = 0u; half < 2u; ++half) {
            for (unsigned it = 0u; it < 4u; ++it) {
                unsigned shift = it * 2u;
                unsigned m_bit = 1u << it;

                unsigned sc_raw0 = (sc_words[is >> 2] >> ((is & 3u) * 8u)) & 0xFFu;
                float dl0 = d_all * ((float)(signed char)sc_raw0 - 32.0f);
                ++is;
                const float* xp0 = xp + half * 128u + it * 32u;
                float s0 = 0.0f;
                #pragma unroll
                for (unsigned l = 0u; l < 16u; ++l) {
                    int qv = (int)((qsrc[half * 32u + l] >> shift) & 3u);
                    int sub = (hmask[l] & m_bit) ? 0 : 4;
                    s0 += (float)(qv - sub) * xp0[l];
                }
                blk_sum += dl0 * s0;

                unsigned sc_raw1 = (sc_words[is >> 2] >> ((is & 3u) * 8u)) & 0xFFu;
                float dl1 = d_all * ((float)(signed char)sc_raw1 - 32.0f);
                ++is;
                const float* xp1 = xp0 + 16u;
                float s1 = 0.0f;
                #pragma unroll
                for (unsigned l = 0u; l < 16u; ++l) {
                    int qv = (int)((qsrc[half * 32u + 16u + l] >> shift) & 3u);
                    int sub = (hmask[16u + l] & m_bit) ? 0 : 4;
                    s1 += (float)(qv - sub) * xp1[l];
                }
                blk_sum += dl1 * s1;
            }
        }
        acc += blk_sum;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_q4_k(const unsigned char* __restrict__ weight,
                                       const float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       float* __restrict__ y,
                                       unsigned m,
                                       unsigned n,
                                       unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 256u;
    const unsigned char* w_row = weight + (size_t)row * nb * 144u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 144u;
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
        float dmin = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk + 2));
        const unsigned char* scales = blk + 4;
        const unsigned char* qs = blk + 16;
        const float* xp = x_row + (size_t)b * 256u;
        int is = 0;
        for (int c = 0; c < 4; ++c) {
            unsigned char sc1, m1, sc2, m2;
            scoria_get_scale_min_k4(is, scales, &sc1, &m1);
            scoria_get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;
            const unsigned char* q = qs + c * 32;
            const float* x_c = xp + c * 64;
            float s1 = 0.0f, s2 = 0.0f;
            float xs1 = 0.0f, xs2 = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float xl1 = x_c[l];
                float xl2 = x_c[l + 32];
                s1 += (float)(q[l] & 0x0Fu) * xl1;
                s2 += (float)(q[l] >> 4) * xl2;
                xs1 += xl1;
                xs2 += xl2;
            }
            acc += (d1 * s1 - min1 * xs1) + (d2 * s2 - min2 * xs2);
            is += 2;
        }
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void linear_q6_k(const unsigned char* __restrict__ weight,
                                       const float* __restrict__ x,
                                       const float* __restrict__ bias,
                                       float* __restrict__ y,
                                       unsigned m,
                                       unsigned n,
                                       unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    unsigned tok = blockIdx.y;
    if (row >= n || tok >= m) return;

    unsigned nb = k / 256u;
    const unsigned char* w_row = weight + (size_t)row * nb * 210u;
    const float* x_row = x + (size_t)tok * k;
    float acc = 0.0f;
    for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
        const unsigned char* blk = w_row + (size_t)b * 210u;
        const unsigned char* ql_all = blk;
        const unsigned char* qh_all = blk + 128;
        const signed char* sc_all = (const signed char*)(blk + 192);
        float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk + 208));
        const float* xp = x_row + (size_t)b * 256u;

        float blk_acc = 0.0f;
        for (int h = 0; h < 2; ++h) {
            const unsigned char* ql = ql_all + h * 64;
            const unsigned char* qh = qh_all + h * 32;
            const signed char* sc = sc_all + h * 8;
            const float* xh = xp + h * 128;
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                int q1 = (int)((ql[l] & 0x0Fu) | ((qh[l] & 0x03u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 0x03u) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 0x03u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03u) << 4)) - 32;
                blk_acc += (float)sc[is + 0] * (float)q1 * xh[l + 0]
                         + (float)sc[is + 2] * (float)q2 * xh[l + 32]
                         + (float)sc[is + 4] * (float)q3 * xh[l + 64]
                         + (float)sc[is + 6] * (float)q4 * xh[l + 96];
            }
        }
        acc += d * blk_acc;
    }
    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[(size_t)tok * n + row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void rope_neox_f32(float* __restrict__ q,
                                         float* __restrict__ k,
                                         const unsigned* __restrict__ pos_ptr,
                                         unsigned m,
                                         unsigned n_heads,
                                         unsigned n_kv_heads,
                                         unsigned head_dim,
                                         float freq_base) {
    unsigned tok = blockIdx.x;
    unsigned h = blockIdx.y;
    if (tok >= m || h >= (n_heads + n_kv_heads)) return;
    unsigned start_pos = *pos_ptr;

    unsigned half_dim = head_dim >> 1;
    unsigned i = threadIdx.x;
    if (i >= half_dim) return;

    float* vec;
    if (h < n_heads) {
        vec = q + ((size_t)tok * n_heads + h) * head_dim;
    } else {
        unsigned kvh = h - n_heads;
        vec = k + ((size_t)tok * n_kv_heads + kvh) * head_dim;
    }

    float inv_freq = exp2f((-2.0f / (float)head_dim) * (float)i * log2f(freq_base));
    float theta = (float)(start_pos + tok) * inv_freq;
    float s, c;
    sincosf(theta, &s, &c);

    float x0 = vec[i];
    float x1 = vec[i + half_dim];
    vec[i] = x0 * c - x1 * s;
    vec[i + half_dim] = x0 * s + x1 * c;
}

extern "C" __global__ void kv_cache_append_f32(const float* __restrict__ k_in,
                                               const float* __restrict__ v_in,
                                               float* __restrict__ k_cache,
                                               float* __restrict__ v_cache,
                                               const unsigned* __restrict__ pos_ptr,
                                               unsigned m,
                                               unsigned kv_dim) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned total = m * kv_dim;
    if (idx >= total) return;
    size_t dst_idx = (size_t)(*pos_ptr) * kv_dim + idx;
    k_cache[dst_idx] = k_in[idx];
    v_cache[dst_idx] = v_in[idx];
}

// Fused optional per-head Q/K RMSNorm + NeoX RoPE + KV cache append.
// Uses float2 vectorized loads and warp reductions on Wave32 when head_dim == 128.
// Stores two adjacent cache elements, keeping the 64-bit `float2` store on the FP32
// path and letting the compiler merge the two half stores on the FP16 path.
template <typename KV>
__device__ __forceinline__ void scoria_store2(KV* p, float2 v) {
    if constexpr (sizeof(KV) == 4) {
        *(float2*)p = v;
    } else {
        p[0] = (KV)v.x;
        p[1] = (KV)v.y;
    }
}

template <typename KV>
__device__ __forceinline__ void qk_norm_rope_kv_impl(float* __restrict__ q,
                                                     const float* __restrict__ k_in,
                                                     const float* __restrict__ v_in,
                                                     const float* __restrict__ q_norm_w,
                                                     const float* __restrict__ k_norm_w,
                                                     KV* __restrict__ k_cache,
                                                     KV* __restrict__ v_cache,
                                               const unsigned* __restrict__ pos_ptr,
                                               unsigned m,
                                               unsigned n_heads,
                                               unsigned n_kv_heads,
                                               unsigned head_dim,
                                               float freq_base,
                                               float eps) {
    unsigned tok = blockIdx.x;
    unsigned h = blockIdx.y;
    if (tok >= m || h >= (n_heads + n_kv_heads)) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;

    unsigned pos = *pos_ptr + tok;
    bool is_q = h < n_heads;

#ifdef SCORIA_RDNA4
    if (head_dim == 128u) {
        unsigned i0 = lane * 2u;
        float log2_base = log2f(freq_base);
        float inv_f0 = exp2f((-2.0f / 128.0f) * (float)i0 * log2_base);
        float inv_f1 = exp2f((-2.0f / 128.0f) * (float)(i0 + 1u) * log2_base);
        float s0, c0, s1, c1;
        sincosf((float)pos * inv_f0, &s0, &c0);
        sincosf((float)pos * inv_f1, &s1, &c1);

        if (is_q) {
            float* qv = q + ((size_t)tok * n_heads + h) * 128u;
            float2 lo = *(const float2*)(qv + i0);
            float2 hi = *(const float2*)(qv + 64u + i0);
            if (q_norm_w != nullptr) {
                float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
                float inv = rsqrtf(scoria_wave_sum(ss) * (1.0f / 128.0f) + eps);
                float2 wlo = *(const float2*)(q_norm_w + i0);
                float2 whi = *(const float2*)(q_norm_w + 64u + i0);
                lo.x *= inv * wlo.x;
                lo.y *= inv * wlo.y;
                hi.x *= inv * whi.x;
                hi.y *= inv * whi.y;
            }
            float2 out_lo = {lo.x * c0 - hi.x * s0, lo.y * c1 - hi.y * s1};
            float2 out_hi = {lo.x * s0 + hi.x * c0, lo.y * s1 + hi.y * c1};
            *(float2*)(qv + i0) = out_lo;
            *(float2*)(qv + 64u + i0) = out_hi;
        } else {
            unsigned kvh = h - n_heads;
            const float* kv = k_in + ((size_t)tok * n_kv_heads + kvh) * 128u;
            const float* vv = v_in + ((size_t)tok * n_kv_heads + kvh) * 128u;
            KV* kc = k_cache + ((size_t)pos * n_kv_heads + kvh) * 128u;
            KV* vc = v_cache + ((size_t)pos * n_kv_heads + kvh) * 128u;

            float2 lo = *(const float2*)(kv + i0);
            float2 hi = *(const float2*)(kv + 64u + i0);
            float2 vlo = *(const float2*)(vv + i0);
            float2 vhi = *(const float2*)(vv + 64u + i0);
            scoria_store2(vc + i0, vlo);
            scoria_store2(vc + 64u + i0, vhi);

            if (k_norm_w != nullptr) {
                float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
                float inv = rsqrtf(scoria_wave_sum(ss) * (1.0f / 128.0f) + eps);
                float2 wlo = *(const float2*)(k_norm_w + i0);
                float2 whi = *(const float2*)(k_norm_w + 64u + i0);
                lo.x *= inv * wlo.x;
                lo.y *= inv * wlo.y;
                hi.x *= inv * whi.x;
                hi.y *= inv * whi.y;
            }
            float2 out_lo = {lo.x * c0 - hi.x * s0, lo.y * c1 - hi.y * s1};
            float2 out_hi = {lo.x * s0 + hi.x * c0, lo.y * s1 + hi.y * c1};
            scoria_store2(kc + i0, out_lo);
            scoria_store2(kc + 64u + i0, out_hi);
        }
        return;
    }
#endif

    unsigned half_dim = head_dim >> 1;
    const float* src = is_q
        ? (q + ((size_t)tok * n_heads + h) * head_dim)
        : (k_in + ((size_t)tok * n_kv_heads + (h - n_heads)) * head_dim);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    float* q_dst = is_q ? (q + ((size_t)tok * n_heads + h) * head_dim) : nullptr;
    KV* kv_dst = is_q
        ? nullptr
        : (k_cache + ((size_t)pos * n_kv_heads + (h - n_heads)) * head_dim);

    float inv = 1.0f;
    if (norm_w != nullptr) {
        float ss = 0.0f;
        for (unsigned i = lane; i < half_dim; i += SCORIA_WAVE_SIZE) {
            float x0 = src[i];
            float x1 = src[i + half_dim];
            ss += x0 * x0 + x1 * x1;
        }
        inv = rsqrtf(scoria_wave_sum(ss) / (float)head_dim + eps);
    }

    float log2_base = log2f(freq_base);
    float inv_step = -2.0f / (float)head_dim;
    for (unsigned i = lane; i < half_dim; i += SCORIA_WAVE_SIZE) {
        float x0 = src[i];
        float x1 = src[i + half_dim];
        if (norm_w != nullptr) {
            x0 *= inv * norm_w[i];
            x1 *= inv * norm_w[i + half_dim];
        }
        float inv_freq = exp2f(inv_step * (float)i * log2_base);
        float theta = (float)pos * inv_freq;
        float s, c;
        sincosf(theta, &s, &c);
        float o0 = x0 * c - x1 * s;
        float o1 = x0 * s + x1 * c;
        if (is_q) {
            q_dst[i] = o0;
            q_dst[i + half_dim] = o1;
        } else {
            kv_dst[i] = (KV)o0;
            kv_dst[i + half_dim] = (KV)o1;
        }
    }

    if (!is_q) {
        unsigned kvh = h - n_heads;
        const float* vv = v_in + ((size_t)tok * n_kv_heads + kvh) * head_dim;
        KV* vc = v_cache + ((size_t)pos * n_kv_heads + kvh) * head_dim;
        for (unsigned i = lane; i < head_dim; i += SCORIA_WAVE_SIZE) {
            vc[i] = (KV)vv[i];
        }
    }
}

extern "C" __global__ void gqa_attn_f32(const float* __restrict__ q,
                                        const float* __restrict__ k_cache,
                                        const float* __restrict__ v_cache,
                                        float* __restrict__ out,
                                        const unsigned* __restrict__ pos_ptr,
                                        unsigned m,
                                        unsigned n_heads,
                                        unsigned n_kv_heads,
                                        unsigned head_dim) {
    unsigned q_head = blockIdx.x;
    unsigned tok = blockIdx.y;
    if (q_head >= n_heads || tok >= m) return;
    unsigned start_pos = *pos_ptr;

    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;

    unsigned kv_group = n_heads / n_kv_heads;
    unsigned kv_head = q_head / kv_group;
    unsigned kv_len = start_pos + tok + 1u;
    float scale_log2 = rsqrtf((float)head_dim) * 1.4426950408889634f;

    const float* q_base = q + ((size_t)tok * n_heads + q_head) * head_dim;
    float* out_base = out + ((size_t)tok * n_heads + q_head) * head_dim;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];

    float m_i = -1e38f;
    float l_i = 0.0f;

#ifdef SCORIA_RDNA4
    if (head_dim == 128u) {
        unsigned d = lane * 4u;
        float4 qv = *(const float4*)(q_base + d);
        float4 av = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned t = wave_id; t < kv_len; t += n_waves) {
            const float* k_ptr = k_cache + ((size_t)t * n_kv_heads + kv_head) * 128u;
            const float* v_ptr = v_cache + ((size_t)t * n_kv_heads + kv_head) * 128u;
            float4 kv = *(const float4*)(k_ptr + d);
            float p = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            float score = scoria_wave_sum(p) * scale_log2;
            float m_new = fmaxf(m_i, score);
            float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
            float beta = exp2f(score - m_new);
            l_i = l_i * alpha + beta;
            float4 vv = *(const float4*)(v_ptr + d);
            av.x = av.x * alpha + beta * vv.x;
            av.y = av.y * alpha + beta * vv.y;
            av.z = av.z * alpha + beta * vv.z;
            av.w = av.w * alpha + beta * vv.w;
            m_i = m_new;
        }
        if (lane == 0) {
            s_m[wave_id] = m_i;
            s_l[wave_id] = l_i;
        }
        *(float4*)(&s_o[wave_id][d]) = av;
        __syncthreads();

        if (wave_id == 0) {
            float m_g = -1e38f;
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    m_g = fmaxf(m_g, s_m[w]);
                }
            }
            float l_g = 0.0f;
            float4 out_v = {0.0f, 0.0f, 0.0f, 0.0f};
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    float bw = exp2f(s_m[w] - m_g);
                    l_g += s_l[w] * bw;
                    float4 ov = *(const float4*)(&s_o[w][d]);
                    out_v.x += ov.x * bw;
                    out_v.y += ov.y * bw;
                    out_v.z += ov.z * bw;
                    out_v.w += ov.w * bw;
                }
            }
            float inv_l = 1.0f / l_g;
            out_v.x *= inv_l;
            out_v.y *= inv_l;
            out_v.z *= inv_l;
            out_v.w *= inv_l;
            *(float4*)(out_base + d) = out_v;
        }
        return;
    }

    if (head_dim == 64u) {
        unsigned d = lane * 2u;
        float2 qv = *(const float2*)(q_base + d);
        float2 av = {0.0f, 0.0f};
        for (unsigned t = wave_id; t < kv_len; t += n_waves) {
            const float* k_ptr = k_cache + ((size_t)t * n_kv_heads + kv_head) * 64u;
            const float* v_ptr = v_cache + ((size_t)t * n_kv_heads + kv_head) * 64u;
            float2 kv = *(const float2*)(k_ptr + d);
            float p = qv.x * kv.x + qv.y * kv.y;
            float score = scoria_wave_sum(p) * scale_log2;
            float m_new = fmaxf(m_i, score);
            float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
            float beta = exp2f(score - m_new);
            l_i = l_i * alpha + beta;
            float2 vv = *(const float2*)(v_ptr + d);
            av.x = av.x * alpha + beta * vv.x;
            av.y = av.y * alpha + beta * vv.y;
            m_i = m_new;
        }
        if (lane == 0) {
            s_m[wave_id] = m_i;
            s_l[wave_id] = l_i;
        }
        *(float2*)(&s_o[wave_id][d]) = av;
        __syncthreads();

        if (wave_id == 0) {
            float m_g = -1e38f;
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    m_g = fmaxf(m_g, s_m[w]);
                }
            }
            float l_g = 0.0f;
            float2 out_v = {0.0f, 0.0f};
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    float bw = exp2f(s_m[w] - m_g);
                    l_g += s_l[w] * bw;
                    float2 ov = *(const float2*)(&s_o[w][d]);
                    out_v.x += ov.x * bw;
                    out_v.y += ov.y * bw;
                }
            }
            float inv_l = 1.0f / l_g;
            out_v.x *= inv_l;
            out_v.y *= inv_l;
            *(float2*)(out_base + d) = out_v;
        }
        return;
    }
#endif

    float q_r[8];
    float a_r[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        q_r[e] = (d < head_dim) ? q_base[d] : 0.0f;
        a_r[e] = 0.0f;
    }
    for (unsigned t = wave_id; t < kv_len; t += n_waves) {
        const float* k_ptr = k_cache + ((size_t)t * n_kv_heads + kv_head) * head_dim;
        const float* v_ptr = v_cache + ((size_t)t * n_kv_heads + kv_head) * head_dim;
        float p = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) p += q_r[e] * k_ptr[d];
        }
        float score = scoria_wave_sum(p) * scale_log2;
        float m_new = fmaxf(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
        float beta = exp2f(score - m_new);
        l_i = l_i * alpha + beta;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) a_r[e] = a_r[e] * alpha + beta * v_ptr[d];
        }
        m_i = m_new;
    }
    if (lane == 0) {
        s_m[wave_id] = m_i;
        s_l[wave_id] = l_i;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) s_o[wave_id][d] = a_r[e];
    }
    __syncthreads();

    if (wave_id == 0) {
        float m_g = -1e38f;
        for (unsigned w = 0; w < n_waves; ++w) {
            if (s_l[w] > 0.0f) {
                m_g = fmaxf(m_g, s_m[w]);
            }
        }
        float l_g = 0.0f;
        float acc[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
        for (unsigned w = 0; w < n_waves; ++w) {
            if (s_l[w] > 0.0f) {
                float bw = exp2f(s_m[w] - m_g);
                l_g += s_l[w] * bw;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
                    if (d < head_dim) acc[e] += s_o[w][d] * bw;
                }
            }
        }
        float inv_l = 1.0f / l_g;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) out_base[d] = acc[e] * inv_l;
        }
    }
}

extern "C" __global__ void qk_norm_rope_kv_f32(float* __restrict__ q,
                                               const float* __restrict__ k_in,
                                               const float* __restrict__ v_in,
                                               const float* __restrict__ q_norm_w,
                                               const float* __restrict__ k_norm_w,
                                               float* __restrict__ k_cache,
                                               float* __restrict__ v_cache,
                                               const unsigned* __restrict__ pos_ptr,
                                               unsigned m,
                                               unsigned n_heads,
                                               unsigned n_kv_heads,
                                               unsigned head_dim,
                                               float freq_base,
                                               float eps) {
    qk_norm_rope_kv_impl<float>(q, k_in, v_in, q_norm_w, k_norm_w, k_cache, v_cache, pos_ptr, m,
                                n_heads, n_kv_heads, head_dim, freq_base, eps);
}

extern "C" __global__ void qk_norm_rope_kv_f16(float* __restrict__ q,
                                               const float* __restrict__ k_in,
                                               const float* __restrict__ v_in,
                                               const float* __restrict__ q_norm_w,
                                               const float* __restrict__ k_norm_w,
                                               _Float16* __restrict__ k_cache,
                                               _Float16* __restrict__ v_cache,
                                               const unsigned* __restrict__ pos_ptr,
                                               unsigned m,
                                               unsigned n_heads,
                                               unsigned n_kv_heads,
                                               unsigned head_dim,
                                               float freq_base,
                                               float eps) {
    qk_norm_rope_kv_impl<_Float16>(q, k_in, v_in, q_norm_w, k_norm_w, k_cache, v_cache, pos_ptr, m,
                                   n_heads, n_kv_heads, head_dim, freq_base, eps);
}



// inkling2_loop projection post-processing. Each kernel mirrors the corresponding helper in
// `inkling2_attn.rs`, which is the CPU oracle: a 4-tap causal depthwise convolution on K
// and V, a learned per-head-per-dim scale plus L2 clip on Q, an L2 clip on K, an
// unweighted RMSNorm on V, and a sigmoid gate on the attention output.
extern "C" __global__ void inkling2_conv4_f32(float* __restrict__ x,
                                              const float* __restrict__ weight,
                                              float* __restrict__ cache,
                                              unsigned channels) {
    unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    // PyTorch Conv1d cross-correlation: tap 0 multiplies the *oldest* input and tap 3 the
    // current one. Layout is weight[channel * 4 + tap]. The pre-conv value is added back
    // as a residual and the sum is divided by sqrt(kernel + 1) = sqrt(5).
    float current = x[c];
    float lag1 = cache[c];
    float lag2 = cache[channels + c];
    float lag3 = cache[2u * channels + c];
    const float* w = weight + c * 4u;
    float acc = w[0] * lag3 + w[1] * lag2 + w[2] * lag1 + w[3] * current;
    cache[2u * channels + c] = lag2;
    cache[channels + c] = lag1;
    cache[c] = current;
    x[c] = (acc + current) * 0.447213595499958f;  // 1/sqrt(5)
}

// Per-head `l2_clip(x * scale)` with an optional per-element scale (pass `scale == nullptr`
// for K). One wave per head.
extern "C" __global__ void inkling2_head_clip_f32(float* __restrict__ x,
                                                  const float* __restrict__ scale,
                                                  unsigned n_heads,
                                                  unsigned head_dim,
                                                  float threshold) {
    unsigned h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned lane = threadIdx.x;
    float* vec = x + (size_t)h * head_dim;
    float local[4];
    float ss = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        float v = (d < head_dim) ? vec[d] : 0.0f;
        if (d < head_dim && scale != nullptr) v *= scale[(size_t)h * head_dim + d];
        local[e] = v;
        ss += v * v;
    }
    float norm = sqrtf(scoria_wave_sum(ss));
    float factor = fminf(threshold / (norm + 1e-6f), 1.0f);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) vec[d] = local[e] * factor;
    }
}

// Per-head unweighted RMSNorm (V). One wave per head, eps keeps a zero head at zero.
extern "C" __global__ void inkling2_head_rmsnorm_f32(float* __restrict__ x,
                                                     unsigned n_heads,
                                                     unsigned head_dim,
                                                     float eps) {
    unsigned h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned lane = threadIdx.x;
    float* vec = x + (size_t)h * head_dim;
    float ss = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) {
            float v = vec[d];
            ss += v * v;
        }
    }
    float mean_sq = scoria_wave_sum(ss) / (float)head_dim;
    float inv = 1.0f / sqrtf(mean_sq + eps);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) vec[d] *= inv;
    }
}

// The input RMSNorm for the three q/k/v streams in one launch, one block per slot.
// `w_stride` is 0 when the layer shares one norm across the streams (sliding) and `n_embd`
// when it does not (full layers, whose three norm vectors are concatenated).
extern "C" __global__ void inkling2_rmsnorm_slots_f32(const float* __restrict__ x,
                                                      const float* __restrict__ w,
                                                      float* __restrict__ out,
                                                      unsigned n_slots,
                                                      unsigned n_embd,
                                                      unsigned w_stride,
                                                      float eps) {
    unsigned slot = blockIdx.x;
    if (slot >= n_slots) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;

    const float* x_row = x + (size_t)slot * n_embd;
    float* out_row = out + (size_t)slot * n_embd;
    const float* w_row = w + (size_t)slot * w_stride;

    float ss = 0.0f;
    if ((n_embd & 3u) == 0u) {
        unsigned n4 = n_embd >> 2;
        const float4* x4 = (const float4*)x_row;
        for (unsigned i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (unsigned i = tid; i < n_embd; i += blockDim.x) {
            float v = x_row[i];
            ss += v * v;
        }
    }
    float wsum = scoria_wave_sum(ss);
    __shared__ float s_sums[32];
    __shared__ float s_inv;
    if (lane == 0u) s_sums[wave_id] = wsum;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (unsigned i = 0; i < n_waves; ++i) total += s_sums[i];
        s_inv = rsqrtf(total / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = s_inv;
    for (unsigned i = tid; i < n_embd; i += blockDim.x) {
        out_row[i] = x_row[i] * inv * w_row[i];
    }
}

extern "C" __global__ void inkling2_sigmoid_f32(float* __restrict__ x, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = 1.0f / (1.0f + expf(-x[i]));
}

// `tanh(x / c) * c`, the final logit softcap, in place. Mirrors `inkling2_head::softcap`;
// a non-positive cap is the identity rather than a division by zero.
extern "C" __global__ void inkling2_softcap_f32(float* __restrict__ x, unsigned n, float c) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || c <= 0.0f) return;
    x[i] = tanhf(x[i] / c) * c;
}

// Linear-recurrent GatedDeltaNet state update for `MixerKind::LinearRecurrent`:
// for each step t in 0..m and head h in 0..n_heads:
//   S_hat = alpha_t * S
//   v_hat = k_t^T * S_hat
//   S_new = S_hat + outer(k_t, beta_t * (v_t - v_hat))
//   out_t = q_t^T * S_new
extern "C" __global__ void gated_delta_net_step_f32(const float* __restrict__ q,
                                                    const float* __restrict__ k,
                                                    const float* __restrict__ v,
                                                    const float* __restrict__ alpha,
                                                    const float* __restrict__ beta,
                                                    float* __restrict__ state,
                                                    float* __restrict__ out,
                                                    unsigned m,
                                                    unsigned n_heads,
                                                    unsigned d_k,
                                                    unsigned d_v) {
    unsigned h = blockIdx.x;
    if (h >= n_heads || m == 0u || d_k == 0u || d_k > 256u || d_v == 0u) return;
    unsigned tid = threadIdx.x;

    __shared__ float s_q[256];
    __shared__ float s_k[256];

    float* s_head = state + (size_t)h * d_k * d_v;
    for (unsigned t = 0u; t < m; ++t) {
        size_t kh_off = ((size_t)t * n_heads + h) * d_k;
        size_t vh_off = ((size_t)t * n_heads + h) * d_v;
        const float* q_t = q + kh_off;
        const float* k_t = k + kh_off;
        const float* v_t = v + vh_off;
        float* out_t = out + vh_off;

        for (unsigned i = tid; i < d_k; i += blockDim.x) {
            s_q[i] = q_t[i];
            s_k[i] = k_t[i];
        }
        __syncthreads();

        float a_t = alpha[(size_t)t * n_heads + h];
        float b_t = beta[(size_t)t * n_heads + h];

        for (unsigned j = tid; j < d_v; j += blockDim.x) {
            float v_hat = 0.0f;
            for (unsigned i = 0u; i < d_k; ++i) {
                v_hat += s_k[i] * (a_t * s_head[(size_t)i * d_v + j]);
            }
            float delta_v = b_t * (v_t[j] - v_hat);
            float o_j = 0.0f;
            for (unsigned i = 0u; i < d_k; ++i) {
                float s_new = a_t * s_head[(size_t)i * d_v + j] + s_k[i] * delta_v;
                s_head[(size_t)i * d_v + j] = s_new;
                o_j += s_q[i] * s_new;
            }
            out_t[j] = o_j;
        }
        __syncthreads();
    }
}

// inkling2_loop decode attention: one wave per query head, online softmax over the KV
// cache with a hidden-states-conditioned relative bias, a causal sliding-window mask, and
// a per-head sink logit that absorbs probability mass before normalisation.
//
// This mirrors `inkling2_attn::decode_head` exactly; that CPU reference is the oracle.
// There is no RoPE here: position enters only through `bias`, which the host computes as
// `gather((W_rel h) proj, q_pos - k_pos)` and zeroes outside the relative extent.
//
// `window == 0` hides every position (only the sink has mass), `window == UINT_MAX` is
// unbounded, and anything between keeps positions with `pos - t < window`.
extern "C" __global__ void inkling2_attn_decode_f32(const float* __restrict__ q,
                                                    const float* __restrict__ k_cache,
                                                    const float* __restrict__ v_cache,
                                                    const float* __restrict__ bias,
                                                    const float* __restrict__ sink,
                                                    float* __restrict__ out,
                                                    unsigned pos,
                                                    unsigned n_heads,
                                                    unsigned n_kv_heads,
                                                    unsigned head_dim,
                                                    unsigned window) {
    unsigned q_head = blockIdx.x;
    if (q_head >= n_heads) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;

    unsigned kv_group = n_heads / n_kv_heads;
    unsigned kv_head = q_head / kv_group;
    float scale = rsqrtf((float)head_dim);

    float q_r[4];
    float acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        q_r[e] = (d < head_dim) ? q[(size_t)q_head * head_dim + d] : 0.0f;
        acc[e] = 0.0f;
    }

    // Treat the sink as a virtual score: starting the online pass at m = sink with l = 1
    // is exactly `softmax([scores, sink])` with the sink column dropped, and leaves the
    // output at zero when every position is masked.
    float sink_v = sink[q_head];
    float m_i = sink_v;
    float l_i = 1.0f;
    const float* bias_row = bias + (size_t)q_head * (pos + 1u);

    for (unsigned t = 0; t <= pos; ++t) {
        if ((pos - t) >= window) continue;
        const float* k_ptr = k_cache + ((size_t)t * n_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) dot += q_r[e] * k_ptr[d];
        }
        float score = scoria_wave_sum(dot) * scale + bias_row[t];
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        const float* v_ptr = v_cache + ((size_t)t * n_kv_heads + kv_head) * head_dim;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) acc[e] = acc[e] * alpha + beta * v_ptr[d];
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? 1.0f / l_i : 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) out[(size_t)q_head * head_dim + d] = acc[e] * inv_l;
    }
}

// FP16 KV cache: vectorized 64-bit / 32-bit loads unpack four or two `_Float16` values.
__device__ __forceinline__ float4 scoria_load_f16x4(const _Float16* p) {
    union {
        uint2 u;
        _Float16 h[4];
    } cvt;
    cvt.u = *(const uint2*)p;
    return make_float4((float)cvt.h[0], (float)cvt.h[1], (float)cvt.h[2], (float)cvt.h[3]);
}

__device__ __forceinline__ float2 scoria_load_f16x2(const _Float16* p) {
    union {
        unsigned u;
        _Float16 h[2];
    } cvt;
    cvt.u = *(const unsigned*)p;
    return make_float2((float)cvt.h[0], (float)cvt.h[1]);
}

extern "C" __global__ void kv_cache_append_f16(const float* __restrict__ k_in,
                                               const float* __restrict__ v_in,
                                               _Float16* __restrict__ k_cache,
                                               _Float16* __restrict__ v_cache,
                                               const unsigned* __restrict__ pos_ptr,
                                               unsigned m,
                                               unsigned kv_dim) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned total = m * kv_dim;
    if (idx >= total) return;
    size_t dst_idx = (size_t)(*pos_ptr) * kv_dim + idx;
    k_cache[dst_idx] = (_Float16)k_in[idx];
    v_cache[dst_idx] = (_Float16)v_in[idx];
}

// Supports fast Wave32 paths for head_dim 128 and 64 on RDNA4, with a general
// fallback for arbitrary head_dim <= 256 (and Wave64 CDNA).
extern "C" __global__ void gqa_attn_f16(const float* __restrict__ q,
                                        const _Float16* __restrict__ k_cache,
                                        const _Float16* __restrict__ v_cache,
                                        float* __restrict__ out,
                                        const unsigned* __restrict__ pos_ptr,
                                        unsigned m,
                                        unsigned n_heads,
                                        unsigned n_kv_heads,
                                        unsigned head_dim) {
    unsigned q_head = blockIdx.x;
    unsigned tok = blockIdx.y;
    if (q_head >= n_heads || tok >= m || head_dim == 0u || head_dim > 256u) return;
    unsigned start_pos = *pos_ptr;

    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;

    unsigned kv_group = n_heads / n_kv_heads;
    unsigned kv_head = q_head / kv_group;
    unsigned kv_len = start_pos + tok + 1u;
    float scale_log2 = rsqrtf((float)head_dim) * 1.4426950408889634f;

    const float* q_base = q + ((size_t)tok * n_heads + q_head) * head_dim;
    float* out_base = out + ((size_t)tok * n_heads + q_head) * head_dim;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];

    float m_i = -1e38f;
    float l_i = 0.0f;

#ifdef SCORIA_RDNA4
    if (head_dim == 128u) {
        unsigned d = lane * 4u;
        float4 qv = *(const float4*)(q_base + d);
        float4 av = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned t = wave_id; t < kv_len; t += n_waves) {
            const _Float16* k_ptr = k_cache + ((size_t)t * n_kv_heads + kv_head) * 128u;
            const _Float16* v_ptr = v_cache + ((size_t)t * n_kv_heads + kv_head) * 128u;
            float4 kv = scoria_load_f16x4(k_ptr + d);
            float p = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            float score = scoria_wave_sum(p) * scale_log2;
            float m_new = fmaxf(m_i, score);
            float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
            float beta = exp2f(score - m_new);
            l_i = l_i * alpha + beta;
            float4 vv = scoria_load_f16x4(v_ptr + d);
            av.x = av.x * alpha + beta * vv.x;
            av.y = av.y * alpha + beta * vv.y;
            av.z = av.z * alpha + beta * vv.z;
            av.w = av.w * alpha + beta * vv.w;
            m_i = m_new;
        }
        if (lane == 0) {
            s_m[wave_id] = m_i;
            s_l[wave_id] = l_i;
        }
        *(float4*)(&s_o[wave_id][d]) = av;
        __syncthreads();
        if (wave_id == 0) {
            float m_g = -1e38f;
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
            }
            float l_g = 0.0f;
            float4 out_v = {0.0f, 0.0f, 0.0f, 0.0f};
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    float bw = exp2f(s_m[w] - m_g);
                    l_g += s_l[w] * bw;
                    float4 ov = *(const float4*)(&s_o[w][d]);
                    out_v.x += ov.x * bw;
                    out_v.y += ov.y * bw;
                    out_v.z += ov.z * bw;
                    out_v.w += ov.w * bw;
                }
            }
            float inv_l = 1.0f / l_g;
            out_v.x *= inv_l;
            out_v.y *= inv_l;
            out_v.z *= inv_l;
            out_v.w *= inv_l;
            *(float4*)(out_base + d) = out_v;
        }
        return;
    }

    if (head_dim == 64u) {
        unsigned d = lane * 2u;
        float2 qv = *(const float2*)(q_base + d);
        float2 av = {0.0f, 0.0f};
        for (unsigned t = wave_id; t < kv_len; t += n_waves) {
            const _Float16* k_ptr = k_cache + ((size_t)t * n_kv_heads + kv_head) * 64u;
            const _Float16* v_ptr = v_cache + ((size_t)t * n_kv_heads + kv_head) * 64u;
            float2 kv = scoria_load_f16x2(k_ptr + d);
            float p = qv.x * kv.x + qv.y * kv.y;
            float score = scoria_wave_sum(p) * scale_log2;
            float m_new = fmaxf(m_i, score);
            float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
            float beta = exp2f(score - m_new);
            l_i = l_i * alpha + beta;
            float2 vv = scoria_load_f16x2(v_ptr + d);
            av.x = av.x * alpha + beta * vv.x;
            av.y = av.y * alpha + beta * vv.y;
            m_i = m_new;
        }
        if (lane == 0) {
            s_m[wave_id] = m_i;
            s_l[wave_id] = l_i;
        }
        *(float2*)(&s_o[wave_id][d]) = av;
        __syncthreads();
        if (wave_id == 0) {
            float m_g = -1e38f;
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
            }
            float l_g = 0.0f;
            float2 out_v = {0.0f, 0.0f};
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    float bw = exp2f(s_m[w] - m_g);
                    l_g += s_l[w] * bw;
                    float2 ov = *(const float2*)(&s_o[w][d]);
                    out_v.x += ov.x * bw;
                    out_v.y += ov.y * bw;
                }
            }
            float inv_l = 1.0f / l_g;
            out_v.x *= inv_l;
            out_v.y *= inv_l;
            *(float2*)(out_base + d) = out_v;
        }
        return;
    }
#endif

    float q_r[8];
    float a_r[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        q_r[e] = (d < head_dim) ? q_base[d] : 0.0f;
        a_r[e] = 0.0f;
    }
    for (unsigned t = wave_id; t < kv_len; t += n_waves) {
        const _Float16* k_ptr = k_cache + ((size_t)t * n_kv_heads + kv_head) * head_dim;
        const _Float16* v_ptr = v_cache + ((size_t)t * n_kv_heads + kv_head) * head_dim;
        float p = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) p += q_r[e] * (float)k_ptr[d];
        }
        float score = scoria_wave_sum(p) * scale_log2;
        float m_new = fmaxf(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
        float beta = exp2f(score - m_new);
        l_i = l_i * alpha + beta;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) a_r[e] = a_r[e] * alpha + beta * (float)v_ptr[d];
        }
        m_i = m_new;
    }
    if (lane == 0) {
        s_m[wave_id] = m_i;
        s_l[wave_id] = l_i;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) s_o[wave_id][d] = a_r[e];
    }
    __syncthreads();

    if (wave_id == 0) {
        float m_g = -1e38f;
        for (unsigned w = 0; w < n_waves; ++w) {
            if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
        }
        float l_g = 0.0f;
        float acc[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
        for (unsigned w = 0; w < n_waves; ++w) {
            if (s_l[w] > 0.0f) {
                float bw = exp2f(s_m[w] - m_g);
                l_g += s_l[w] * bw;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
                    if (d < head_dim) acc[e] += s_o[w][d] * bw;
                }
            }
        }
        float inv_l = 1.0f / l_g;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) out_base[d] = acc[e] * inv_l;
        }
    }
}

// Dynamic per-head OCP E4M3 FP8 KV cache kernels (max magnitude ceiling 440.0f to leave
// rounding margin below OCP E4M3 finite max 448.0f).
__device__ __forceinline__ unsigned char scoria_pack_fp8(float a) {
    return (unsigned char)(scoria_pack_fp8x2(a, 0.0f) & 0xFFu);
}

__device__ __forceinline__ float scoria_unpack_fp8(unsigned char b) {
    return scoria_unpack_fp8x2((unsigned short)b).x;
}

extern "C" __global__ void kv_cache_append_fp8(const float* __restrict__ k_in,
                                               const float* __restrict__ v_in,
                                               unsigned char* __restrict__ k_cache,
                                               unsigned char* __restrict__ v_cache,
                                               float* __restrict__ k_scales,
                                               float* __restrict__ v_scales,
                                               const unsigned* __restrict__ pos_ptr,
                                               unsigned m,
                                               unsigned n_kv_heads,
                                               unsigned head_dim) {
    unsigned tok = blockIdx.x;
    unsigned kvh = blockIdx.y;
    if (tok >= m || kvh >= n_kv_heads || head_dim == 0u) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;

    unsigned pos = *pos_ptr + tok;
    size_t in_slot = (size_t)tok * n_kv_heads + kvh;
    size_t dst_slot = (size_t)pos * n_kv_heads + kvh;
    const float* kp = k_in + in_slot * head_dim;
    const float* vp = v_in + in_slot * head_dim;
    unsigned char* kc = k_cache + dst_slot * head_dim;
    unsigned char* vc = v_cache + dst_slot * head_dim;

#ifdef SCORIA_RDNA4
    if (head_dim == 128u) {
        unsigned d = lane * 4u;
        float4 kv = *(const float4*)(kp + d);
        float4 vv = *(const float4*)(vp + d);
        float k_amax = fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w)));
        float v_amax = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
        k_amax = scoria_wave_max(k_amax);
        v_amax = scoria_wave_max(v_amax);
        float k_inv = (k_amax > 0.0f) ? (440.0f / k_amax) : 0.0f;
        float v_inv = (v_amax > 0.0f) ? (440.0f / v_amax) : 0.0f;
        if (lane == 0u) {
            k_scales[dst_slot] = (k_amax > 0.0f) ? (k_amax * (1.0f / 440.0f)) : 0.0f;
            v_scales[dst_slot] = (v_amax > 0.0f) ? (v_amax * (1.0f / 440.0f)) : 0.0f;
        }
        *(unsigned*)(kc + d) =
            scoria_pack_fp8x4(kv.x * k_inv, kv.y * k_inv, kv.z * k_inv, kv.w * k_inv);
        *(unsigned*)(vc + d) =
            scoria_pack_fp8x4(vv.x * v_inv, vv.y * v_inv, vv.z * v_inv, vv.w * v_inv);
        return;
    }
#endif

    float k_amax = 0.0f;
    float v_amax = 0.0f;
    for (unsigned i = lane; i < head_dim; i += SCORIA_WAVE_SIZE) {
        k_amax = fmaxf(k_amax, fabsf(kp[i]));
        v_amax = fmaxf(v_amax, fabsf(vp[i]));
    }
    k_amax = scoria_wave_max(k_amax);
    v_amax = scoria_wave_max(v_amax);
    float k_inv = (k_amax > 0.0f) ? (440.0f / k_amax) : 0.0f;
    float v_inv = (v_amax > 0.0f) ? (440.0f / v_amax) : 0.0f;
    if (lane == 0u) {
        k_scales[dst_slot] = (k_amax > 0.0f) ? (k_amax * (1.0f / 440.0f)) : 0.0f;
        v_scales[dst_slot] = (v_amax > 0.0f) ? (v_amax * (1.0f / 440.0f)) : 0.0f;
    }
    for (unsigned i = lane; i < head_dim; i += SCORIA_WAVE_SIZE) {
        kc[i] = scoria_pack_fp8(kp[i] * k_inv);
        vc[i] = scoria_pack_fp8(vp[i] * v_inv);
    }
}

extern "C" __global__ void qk_norm_rope_kv_fp8(float* __restrict__ q,
                                               const float* __restrict__ k_in,
                                               const float* __restrict__ v_in,
                                               const float* __restrict__ q_norm_w,
                                               const float* __restrict__ k_norm_w,
                                               unsigned char* __restrict__ k_cache,
                                               unsigned char* __restrict__ v_cache,
                                               float* __restrict__ k_scales,
                                               float* __restrict__ v_scales,
                                               const unsigned* __restrict__ pos_ptr,
                                               unsigned m,
                                               unsigned n_heads,
                                               unsigned n_kv_heads,
                                               unsigned head_dim,
                                               float freq_base,
                                               float eps) {
    unsigned tok = blockIdx.x;
    unsigned h = blockIdx.y;
    if (tok >= m || h >= (n_heads + n_kv_heads) || head_dim == 0u) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;

    unsigned pos = *pos_ptr + tok;
    bool is_q = h < n_heads;

#ifdef SCORIA_RDNA4
    if (head_dim == 128u) {
        unsigned i0 = lane * 2u;
        float log2_base = log2f(freq_base);
        float inv_f0 = exp2f((-2.0f / 128.0f) * (float)i0 * log2_base);
        float inv_f1 = exp2f((-2.0f / 128.0f) * (float)(i0 + 1u) * log2_base);
        float s0, c0, s1, c1;
        sincosf((float)pos * inv_f0, &s0, &c0);
        sincosf((float)pos * inv_f1, &s1, &c1);

        if (is_q) {
            float* qv = q + ((size_t)tok * n_heads + h) * 128u;
            float2 lo = *(const float2*)(qv + i0);
            float2 hi = *(const float2*)(qv + 64u + i0);
            if (q_norm_w != nullptr) {
                float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
                float inv = rsqrtf(scoria_wave_sum(ss) * (1.0f / 128.0f) + eps);
                float2 wlo = *(const float2*)(q_norm_w + i0);
                float2 whi = *(const float2*)(q_norm_w + 64u + i0);
                lo.x *= inv * wlo.x;
                lo.y *= inv * wlo.y;
                hi.x *= inv * whi.x;
                hi.y *= inv * whi.y;
            }
            float2 out_lo = {lo.x * c0 - hi.x * s0, lo.y * c1 - hi.y * s1};
            float2 out_hi = {lo.x * s0 + hi.x * c0, lo.y * s1 + hi.y * c1};
            *(float2*)(qv + i0) = out_lo;
            *(float2*)(qv + 64u + i0) = out_hi;
        } else {
            unsigned kvh = h - n_heads;
            size_t slot = (size_t)pos * n_kv_heads + kvh;
            const float* kv = k_in + ((size_t)tok * n_kv_heads + kvh) * 128u;
            const float* vv = v_in + ((size_t)tok * n_kv_heads + kvh) * 128u;
            unsigned char* kc = k_cache + slot * 128u;
            unsigned char* vc = v_cache + slot * 128u;

            float2 lo = *(const float2*)(kv + i0);
            float2 hi = *(const float2*)(kv + 64u + i0);
            float2 vlo = *(const float2*)(vv + i0);
            float2 vhi = *(const float2*)(vv + 64u + i0);

            float v_amax = scoria_wave_max(
                fmaxf(fmaxf(fabsf(vlo.x), fabsf(vlo.y)), fmaxf(fabsf(vhi.x), fabsf(vhi.y))));
            float v_inv = (v_amax > 0.0f) ? (440.0f / v_amax) : 0.0f;
            if (lane == 0u) {
                v_scales[slot] = (v_amax > 0.0f) ? (v_amax * (1.0f / 440.0f)) : 0.0f;
            }
            *(unsigned short*)(vc + i0) = scoria_pack_fp8x2(vlo.x * v_inv, vlo.y * v_inv);
            *(unsigned short*)(vc + 64u + i0) = scoria_pack_fp8x2(vhi.x * v_inv, vhi.y * v_inv);

            if (k_norm_w != nullptr) {
                float ss = lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
                float inv = rsqrtf(scoria_wave_sum(ss) * (1.0f / 128.0f) + eps);
                float2 wlo = *(const float2*)(k_norm_w + i0);
                float2 whi = *(const float2*)(k_norm_w + 64u + i0);
                lo.x *= inv * wlo.x;
                lo.y *= inv * wlo.y;
                hi.x *= inv * whi.x;
                hi.y *= inv * whi.y;
            }
            float2 out_lo = {lo.x * c0 - hi.x * s0, lo.y * c1 - hi.y * s1};
            float2 out_hi = {lo.x * s0 + hi.x * c0, lo.y * s1 + hi.y * c1};
            float k_amax = scoria_wave_max(
                fmaxf(fmaxf(fabsf(out_lo.x), fabsf(out_lo.y)), fmaxf(fabsf(out_hi.x), fabsf(out_hi.y))));
            float k_inv = (k_amax > 0.0f) ? (440.0f / k_amax) : 0.0f;
            if (lane == 0u) {
                k_scales[slot] = (k_amax > 0.0f) ? (k_amax * (1.0f / 440.0f)) : 0.0f;
            }
            *(unsigned short*)(kc + i0) = scoria_pack_fp8x2(out_lo.x * k_inv, out_lo.y * k_inv);
            *(unsigned short*)(kc + 64u + i0) = scoria_pack_fp8x2(out_hi.x * k_inv, out_hi.y * k_inv);
        }
        return;
    }
#endif

    unsigned half_dim = head_dim >> 1;
    const float* src = is_q
        ? (q + ((size_t)tok * n_heads + h) * head_dim)
        : (k_in + ((size_t)tok * n_kv_heads + (h - n_heads)) * head_dim);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;

    float inv = 1.0f;
    if (norm_w != nullptr) {
        float ss = 0.0f;
        for (unsigned i = lane; i < half_dim; i += SCORIA_WAVE_SIZE) {
            float x0 = src[i];
            float x1 = src[i + half_dim];
            ss += x0 * x0 + x1 * x1;
        }
        inv = rsqrtf(scoria_wave_sum(ss) / (float)head_dim + eps);
    }

    float log2_base = log2f(freq_base);
    float inv_step = -2.0f / (float)head_dim;

    if (is_q) {
        float* q_dst = q + ((size_t)tok * n_heads + h) * head_dim;
        for (unsigned i = lane; i < half_dim; i += SCORIA_WAVE_SIZE) {
            float x0 = src[i];
            float x1 = src[i + half_dim];
            if (norm_w != nullptr) {
                x0 *= inv * norm_w[i];
                x1 *= inv * norm_w[i + half_dim];
            }
            float inv_freq = exp2f(inv_step * (float)i * log2_base);
            float s, c;
            sincosf((float)pos * inv_freq, &s, &c);
            q_dst[i] = x0 * c - x1 * s;
            q_dst[i + half_dim] = x0 * s + x1 * c;
        }
        return;
    }

    unsigned kvh = h - n_heads;
    size_t slot = (size_t)pos * n_kv_heads + kvh;
    unsigned char* kc = k_cache + slot * head_dim;
    unsigned char* vc = v_cache + slot * head_dim;
    const float* vv = v_in + ((size_t)tok * n_kv_heads + kvh) * head_dim;

    __shared__ float s_k_tmp[512];
    float k_amax = 0.0f;
    for (unsigned i = lane; i < half_dim; i += SCORIA_WAVE_SIZE) {
        float x0 = src[i];
        float x1 = src[i + half_dim];
        if (norm_w != nullptr) {
            x0 *= inv * norm_w[i];
            x1 *= inv * norm_w[i + half_dim];
        }
        float inv_freq = exp2f(inv_step * (float)i * log2_base);
        float s, c;
        sincosf((float)pos * inv_freq, &s, &c);
        float o0 = x0 * c - x1 * s;
        float o1 = x0 * s + x1 * c;
        k_amax = fmaxf(k_amax, fmaxf(fabsf(o0), fabsf(o1)));
        if (head_dim <= 512u) {
            s_k_tmp[i] = o0;
            s_k_tmp[i + half_dim] = o1;
        }
    }
    k_amax = scoria_wave_max(k_amax);
    float k_inv = (k_amax > 0.0f) ? (440.0f / k_amax) : 0.0f;
    if (lane == 0u) {
        k_scales[slot] = (k_amax > 0.0f) ? (k_amax * (1.0f / 440.0f)) : 0.0f;
    }
    if (head_dim <= 512u) {
        for (unsigned i = lane; i < half_dim; i += SCORIA_WAVE_SIZE) {
            kc[i] = scoria_pack_fp8(s_k_tmp[i] * k_inv);
            kc[i + half_dim] = scoria_pack_fp8(s_k_tmp[i + half_dim] * k_inv);
        }
    } else {
        for (unsigned i = lane; i < half_dim; i += SCORIA_WAVE_SIZE) {
            float x0 = src[i];
            float x1 = src[i + half_dim];
            if (norm_w != nullptr) {
                x0 *= inv * norm_w[i];
                x1 *= inv * norm_w[i + half_dim];
            }
            float inv_freq = exp2f(inv_step * (float)i * log2_base);
            float s, c;
            sincosf((float)pos * inv_freq, &s, &c);
            kc[i] = scoria_pack_fp8((x0 * c - x1 * s) * k_inv);
            kc[i + half_dim] = scoria_pack_fp8((x0 * s + x1 * c) * k_inv);
        }
    }

    float v_amax = 0.0f;
    for (unsigned i = lane; i < head_dim; i += SCORIA_WAVE_SIZE) {
        v_amax = fmaxf(v_amax, fabsf(vv[i]));
    }
    v_amax = scoria_wave_max(v_amax);
    float v_inv = (v_amax > 0.0f) ? (440.0f / v_amax) : 0.0f;
    if (lane == 0u) {
        v_scales[slot] = (v_amax > 0.0f) ? (v_amax * (1.0f / 440.0f)) : 0.0f;
    }
    for (unsigned i = lane; i < head_dim; i += SCORIA_WAVE_SIZE) {
        vc[i] = scoria_pack_fp8(vv[i] * v_inv);
    }
}

extern "C" __global__ void gqa_attn_fp8(const float* __restrict__ q,
                                        const unsigned char* __restrict__ k_cache,
                                        const unsigned char* __restrict__ v_cache,
                                        const float* __restrict__ k_scales,
                                        const float* __restrict__ v_scales,
                                        float* __restrict__ out,
                                        const unsigned* __restrict__ pos_ptr,
                                        unsigned m,
                                        unsigned n_heads,
                                        unsigned n_kv_heads,
                                        unsigned head_dim) {
    unsigned q_head = blockIdx.x;
    unsigned tok = blockIdx.y;
    if (q_head >= n_heads || tok >= m || head_dim == 0u || head_dim > 256u) return;
    unsigned start_pos = *pos_ptr;

    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;

    unsigned kv_group = n_heads / n_kv_heads;
    unsigned kv_head = q_head / kv_group;
    unsigned kv_len = start_pos + tok + 1u;
    float scale_log2 = rsqrtf((float)head_dim) * 1.4426950408889634f;

    const float* q_base = q + ((size_t)tok * n_heads + q_head) * head_dim;
    float* out_base = out + ((size_t)tok * n_heads + q_head) * head_dim;

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];

    float m_i = -1e38f;
    float l_i = 0.0f;

#ifdef SCORIA_RDNA4
    if (head_dim == 128u) {
        unsigned d = lane * 4u;
        float4 qv = *(const float4*)(q_base + d);
        float4 av = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned t = wave_id; t < kv_len; t += n_waves) {
            size_t kv_slot = (size_t)t * n_kv_heads + kv_head;
            const unsigned char* k_ptr = k_cache + kv_slot * 128u;
            const unsigned char* v_ptr = v_cache + kv_slot * 128u;
            float4 kv = scoria_unpack_fp8x4(*(const unsigned*)(k_ptr + d));
            float p = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            float score = scoria_wave_sum(p) * (k_scales[kv_slot] * scale_log2);
            float m_new = fmaxf(m_i, score);
            float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
            float beta = exp2f(score - m_new);
            l_i = l_i * alpha + beta;
            float4 vv = scoria_unpack_fp8x4(*(const unsigned*)(v_ptr + d));
            float beta_v = beta * v_scales[kv_slot];
            av.x = av.x * alpha + beta_v * vv.x;
            av.y = av.y * alpha + beta_v * vv.y;
            av.z = av.z * alpha + beta_v * vv.z;
            av.w = av.w * alpha + beta_v * vv.w;
            m_i = m_new;
        }
        if (lane == 0) {
            s_m[wave_id] = m_i;
            s_l[wave_id] = l_i;
        }
        *(float4*)(&s_o[wave_id][d]) = av;
        __syncthreads();
        if (wave_id == 0) {
            float m_g = -1e38f;
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
            }
            float l_g = 0.0f;
            float4 out_v = {0.0f, 0.0f, 0.0f, 0.0f};
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    float bw = exp2f(s_m[w] - m_g);
                    l_g += s_l[w] * bw;
                    float4 ov = *(const float4*)(&s_o[w][d]);
                    out_v.x += ov.x * bw;
                    out_v.y += ov.y * bw;
                    out_v.z += ov.z * bw;
                    out_v.w += ov.w * bw;
                }
            }
            float inv_l = 1.0f / l_g;
            out_v.x *= inv_l;
            out_v.y *= inv_l;
            out_v.z *= inv_l;
            out_v.w *= inv_l;
            *(float4*)(out_base + d) = out_v;
        }
        return;
    }

    if (head_dim == 64u) {
        unsigned d = lane * 2u;
        float2 qv = *(const float2*)(q_base + d);
        float2 av = {0.0f, 0.0f};
        for (unsigned t = wave_id; t < kv_len; t += n_waves) {
            size_t kv_slot = (size_t)t * n_kv_heads + kv_head;
            const unsigned char* k_ptr = k_cache + kv_slot * 64u;
            const unsigned char* v_ptr = v_cache + kv_slot * 64u;
            float2 kv = scoria_unpack_fp8x2(*(const unsigned short*)(k_ptr + d));
            float p = qv.x * kv.x + qv.y * kv.y;
            float score = scoria_wave_sum(p) * (k_scales[kv_slot] * scale_log2);
            float m_new = fmaxf(m_i, score);
            float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
            float beta = exp2f(score - m_new);
            l_i = l_i * alpha + beta;
            float2 vv = scoria_unpack_fp8x2(*(const unsigned short*)(v_ptr + d));
            float beta_v = beta * v_scales[kv_slot];
            av.x = av.x * alpha + beta_v * vv.x;
            av.y = av.y * alpha + beta_v * vv.y;
            m_i = m_new;
        }
        if (lane == 0) {
            s_m[wave_id] = m_i;
            s_l[wave_id] = l_i;
        }
        *(float2*)(&s_o[wave_id][d]) = av;
        __syncthreads();
        if (wave_id == 0) {
            float m_g = -1e38f;
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
            }
            float l_g = 0.0f;
            float2 out_v = {0.0f, 0.0f};
            for (unsigned w = 0; w < n_waves; ++w) {
                if (s_l[w] > 0.0f) {
                    float bw = exp2f(s_m[w] - m_g);
                    l_g += s_l[w] * bw;
                    float2 ov = *(const float2*)(&s_o[w][d]);
                    out_v.x += ov.x * bw;
                    out_v.y += ov.y * bw;
                }
            }
            float inv_l = 1.0f / l_g;
            out_v.x *= inv_l;
            out_v.y *= inv_l;
            *(float2*)(out_base + d) = out_v;
        }
        return;
    }
#endif

    float q_r[8];
    float a_r[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        q_r[e] = (d < head_dim) ? q_base[d] : 0.0f;
        a_r[e] = 0.0f;
    }
    for (unsigned t = wave_id; t < kv_len; t += n_waves) {
        size_t kv_slot = (size_t)t * n_kv_heads + kv_head;
        const unsigned char* k_ptr = k_cache + kv_slot * head_dim;
        const unsigned char* v_ptr = v_cache + kv_slot * head_dim;
        float p = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) p += q_r[e] * scoria_unpack_fp8(k_ptr[d]);
        }
        float score = scoria_wave_sum(p) * (k_scales[kv_slot] * scale_log2);
        float m_new = fmaxf(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : exp2f(m_i - m_new);
        float beta = exp2f(score - m_new);
        l_i = l_i * alpha + beta;
        float beta_v = beta * v_scales[kv_slot];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) a_r[e] = a_r[e] * alpha + beta_v * scoria_unpack_fp8(v_ptr[d]);
        }
        m_i = m_new;
    }
    if (lane == 0) {
        s_m[wave_id] = m_i;
        s_l[wave_id] = l_i;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) s_o[wave_id][d] = a_r[e];
    }
    __syncthreads();

    if (wave_id == 0) {
        float m_g = -1e38f;
        for (unsigned w = 0; w < n_waves; ++w) {
            if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
        }
        float l_g = 0.0f;
        float acc[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
        for (unsigned w = 0; w < n_waves; ++w) {
            if (s_l[w] > 0.0f) {
                float bw = exp2f(s_m[w] - m_g);
                l_g += s_l[w] * bw;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
                    if (d < head_dim) acc[e] += s_o[w][d] * bw;
                }
            }
        }
        float inv_l = 1.0f / l_g;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) out_base[d] = acc[e] * inv_l;
        }
    }
}

// Decode-loop epilogue: feed the sampled token back into the input slot and advance
// the position counter, so a captured HIP graph can be replayed unchanged.
extern "C" __global__ void decode_advance_u32(const unsigned* __restrict__ argmax,
                                              unsigned* __restrict__ token_ids,
                                              unsigned* __restrict__ pos) {
    token_ids[0] = argmax[0];
    pos[0] = pos[0] + 1u;
}

extern "C" __global__ void silu_mul_f32(const float* __restrict__ gate,
                                        const float* __restrict__ up,
                                        float* __restrict__ out,
                                        unsigned n) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u) {
        unsigned n4 = n >> 2;
        if (idx >= n4) return;
        float4 g = ((const float4*)gate)[idx];
        float4 u = ((const float4*)up)[idx];
        float4 o = {
            (g.x / (1.0f + expf(-g.x))) * u.x,
            (g.y / (1.0f + expf(-g.y))) * u.y,
            (g.z / (1.0f + expf(-g.z))) * u.z,
            (g.w / (1.0f + expf(-g.w))) * u.w,
        };
        ((float4*)out)[idx] = o;
        return;
    }
    if (idx >= n) return;
    float g = gate[idx];
    float silu = g / (1.0f + expf(-g));
    out[idx] = silu * up[idx];
}

extern "C" __global__ void add_inplace_f32(float* __restrict__ dst,
                                           const float* __restrict__ src,
                                           unsigned n) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += src[idx];
}

extern "C" __global__ void add_rmsnorm_f32(float* __restrict__ x,
                                           const float* __restrict__ residual,
                                           const float* __restrict__ w,
                                           float* __restrict__ normed_out,
                                           unsigned n_tokens,
                                           unsigned n_embd,
                                           float eps) {
    unsigned tok = blockIdx.x;
    if (tok >= n_tokens) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;

    float* x_row = x + (size_t)tok * n_embd;
    const float* r_row = residual + (size_t)tok * n_embd;
    float* out_row = normed_out + (size_t)tok * n_embd;

    float ss = 0.0f;
    if ((n_embd & 3u) == 0u) {
        unsigned n4 = n_embd >> 2;
        float4* x4 = (float4*)x_row;
        const float4* r4 = (const float4*)r_row;
        for (unsigned i = tid; i < n4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 rv = r4[i];
            float4 v = {xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w};
            x4[i] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (unsigned i = tid; i < n_embd; i += blockDim.x) {
            float v = x_row[i] + r_row[i];
            x_row[i] = v;
            ss += v * v;
        }
    }
    float wsum = scoria_wave_sum(ss);
    __shared__ float s_sums[32];
    __shared__ float s_inv;
    if (lane == 0) {
        s_sums[wave_id] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (unsigned k = 0; k < n_waves; ++k) {
            total += s_sums[k];
        }
        s_inv = rsqrtf(total / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = s_inv;
    if ((n_embd & 3u) == 0u) {
        unsigned n4 = n_embd >> 2;
        const float4* x4 = (const float4*)x_row;
        const float4* w4 = (const float4*)w;
        float4* out4 = (float4*)out_row;
        for (unsigned i = tid; i < n4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 wv = w4[i];
            float4 ov = {xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w};
            out4[i] = ov;
        }
    } else {
        for (unsigned i = tid; i < n_embd; i += blockDim.x) {
            out_row[i] = x_row[i] * inv * w[i];
        }
    }
}

extern "C" __global__ void argmax_stage1_f32(const float* __restrict__ vals,
                                             float* __restrict__ out_vals,
                                             unsigned* __restrict__ out_idxs,
                                             unsigned n) {
    if (n == 0u) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned stride = gridDim.x * blockDim.x;

    float best_v = -__builtin_huge_valf();
    unsigned best_i = 0xFFFFFFFFu;
    for (unsigned i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = vals[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    for (int off = SCORIA_WAVE_SIZE >> 1; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, SCORIA_WAVE_SIZE);
        unsigned oi = __shfl_xor(best_i, off, SCORIA_WAVE_SIZE);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[32];
    __shared__ unsigned s_i[32];
    if (lane == 0) {
        s_v[wave_id] = best_v;
        s_i[wave_id] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = s_v[0];
        unsigned fi = s_i[0];
        for (unsigned w = 1; w < n_waves; ++w) {
            float wv = s_v[w];
            unsigned wi = s_i[w];
            if (wv > fv || (wv == fv && wi < fi)) {
                fv = wv;
                fi = wi;
            }
        }
        out_vals[blockIdx.x] = fv;
        out_idxs[blockIdx.x] = fi;
    }
}

extern "C" __global__ void argmax_stage2_f32(const float* __restrict__ in_vals,
                                             const unsigned* __restrict__ in_idxs,
                                             unsigned* __restrict__ out_idx,
                                             unsigned count) {
    if (count == 0u) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;

    float best_v = -__builtin_huge_valf();
    unsigned best_i = 0xFFFFFFFFu;
    for (unsigned i = tid; i < count; i += blockDim.x) {
        float v = in_vals[i];
        unsigned idx = in_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    for (int off = SCORIA_WAVE_SIZE >> 1; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, SCORIA_WAVE_SIZE);
        unsigned oi = __shfl_xor(best_i, off, SCORIA_WAVE_SIZE);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[32];
    __shared__ unsigned s_i[32];
    if (lane == 0) {
        s_v[wave_id] = best_v;
        s_i[wave_id] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = s_v[0];
        unsigned fi = s_i[0];
        for (unsigned w = 1; w < n_waves; ++w) {
            float wv = s_v[w];
            unsigned wi = s_i[w];
            if (wv > fv || (wv == fv && wi < fi)) {
                fv = wv;
                fi = wi;
            }
        }
        *out_idx = fi;
    }
}

extern "C" __global__ void gemv_f16_f32(const unsigned char* __restrict__ weight,
                                        const float* __restrict__ x,
                                        const float* __restrict__ bias,
                                        float* __restrict__ y,
                                        unsigned n,
                                        unsigned k) {
    unsigned row = blockIdx.x;
    if (row >= n) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;

    const unsigned short* w_row = (const unsigned short*)(weight + (size_t)row * k * 2u);
    float acc = 0.0f;
    for (unsigned i = tid; i < k; i += blockDim.x) {
        acc += scoria_f16_bits_to_f32(w_row[i]) * x[i];
    }

    float wsum = scoria_wave_sum(acc);
    __shared__ float s_red[4];
    if (lane == 0) {
        s_red[wave_id] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (unsigned w = 0; w < n_waves; ++w) {
            sum += s_red[w];
        }
        y[row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void gemv_q5_0_f32(const unsigned char* __restrict__ weight,
                                         const float* __restrict__ x,
                                         const float* __restrict__ bias,
                                         float* __restrict__ y,
                                         unsigned n,
                                         unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned row = blockIdx.x * (blockDim.x / SCORIA_WAVE_SIZE) + wave_id;
    if (row >= n) return;

    unsigned sub_wave = lane >> 5;
    unsigned sub_lane = lane & 31u;
    unsigned sub_waves = SCORIA_WAVE_SIZE >> 5;
    unsigned j = sub_lane & 15u;
    unsigned hi_half = sub_lane >> 4;
    unsigned nb = k / 32u;

    const unsigned char* w_row = weight + (size_t)row * nb * 22u;
    float acc = 0.0f;
    for (unsigned b = sub_wave; b < nb; b += sub_waves) {
        const unsigned char* blk = w_row + (size_t)b * 22u;
        float d = scoria_f16_bits_to_f32(*(const unsigned short*)blk);
        unsigned qh = (unsigned)(*(const unsigned short*)(blk + 2))
                    | ((unsigned)(*(const unsigned short*)(blk + 4)) << 16);
        unsigned char qb = blk[6u + j];
        unsigned nib = hi_half ? (qb >> 4) : (qb & 0x0Fu);
        unsigned xh = hi_half ? ((qh >> (j + 12u)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        int q = (int)(nib | xh) - 16;
        acc += d * (float)q * x[(size_t)b * 32u + sub_lane];
    }

    float sum = scoria_wave_sum(acc);
    if (lane == 0) {
        y[row] = sum + (bias ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void gemv_q8_0_f32(const unsigned char* __restrict__ weight,
                                         const float* __restrict__ x,
                                         const float* __restrict__ bias,
                                         float* __restrict__ y,
                                         unsigned n,
                                         unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned row = blockIdx.x * (blockDim.x / SCORIA_WAVE_SIZE) + wave_id;
    if (row >= n) return;

    unsigned sub_wave = lane >> 5;
    unsigned sub_lane = lane & 31u;
    unsigned sub_waves = SCORIA_WAVE_SIZE >> 5;
    unsigned nb = k / 32u;

    const unsigned char* w_row = weight + (size_t)row * nb * 34u;
    // Four independent accumulate chains: one accumulator leaves the lane waiting on a single
    // load at a time, so a wave kept only 32 bytes in flight and a 7 MiB one-shot matrix
    // streamed at ~90 GB/s. Four chains put 128 bytes per wave in flight (eight measured
    // slower, 145 vs 199 GB/s, from the extra registers); the probe
    // `gemv_q8_0_one_shot_bandwidth` measures it.
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    unsigned b = sub_wave;
    for (; b + 3u * sub_waves < nb; b += 4u * sub_waves) {
        const unsigned char* p0 = w_row + (size_t)b * 34u;
        const unsigned char* p1 = w_row + (size_t)(b + sub_waves) * 34u;
        const unsigned char* p2 = w_row + (size_t)(b + 2u * sub_waves) * 34u;
        const unsigned char* p3 = w_row + (size_t)(b + 3u * sub_waves) * 34u;
        float d0 = scoria_f16_bits_to_f32(*(const unsigned short*)p0);
        float d1 = scoria_f16_bits_to_f32(*(const unsigned short*)p1);
        float d2 = scoria_f16_bits_to_f32(*(const unsigned short*)p2);
        float d3 = scoria_f16_bits_to_f32(*(const unsigned short*)p3);
        signed char q0 = (signed char)p0[2u + sub_lane];
        signed char q1 = (signed char)p1[2u + sub_lane];
        signed char q2 = (signed char)p2[2u + sub_lane];
        signed char q3 = (signed char)p3[2u + sub_lane];
        a0 += d0 * (float)q0 * x[(size_t)b * 32u + sub_lane];
        a1 += d1 * (float)q1 * x[(size_t)(b + sub_waves) * 32u + sub_lane];
        a2 += d2 * (float)q2 * x[(size_t)(b + 2u * sub_waves) * 32u + sub_lane];
        a3 += d3 * (float)q3 * x[(size_t)(b + 3u * sub_waves) * 32u + sub_lane];
    }
    for (; b < nb; b += sub_waves) {
        const unsigned char* blk = w_row + (size_t)b * 34u;
        float d = scoria_f16_bits_to_f32(*(const unsigned short*)blk);
        signed char q = (signed char)blk[2u + sub_lane];
        a0 += d * (float)q * x[(size_t)b * 32u + sub_lane];
    }

    float sum = scoria_wave_sum((a0 + a1) + (a2 + a3));
    if (lane == 0) {
        y[row] = sum + (bias ? bias[row] : 0.0f);
    }
}

__device__ __forceinline__ void scoria_q4k_unpack_scales(uint4 hdr,
                                                         unsigned chunk,
                                                         float* d1,
                                                         float* m1,
                                                         float* d2,
                                                         float* m2) {
    float d = scoria_f16_bits_to_f32((unsigned short)(hdr.x & 0xFFFFu));
    float dmin = scoria_f16_bits_to_f32((unsigned short)(hdr.x >> 16));
    unsigned s0 = hdr.y;
    unsigned s1 = hdr.z;
    unsigned s2 = hdr.w;
    unsigned sc1_u, min1_u, sc2_u, min2_u;
    if (chunk < 2u) {
        unsigned shift = chunk * 16u;
        sc1_u = (s0 >> shift) & 63u;
        min1_u = (s1 >> shift) & 63u;
        sc2_u = (s0 >> (shift + 8u)) & 63u;
        min2_u = (s1 >> (shift + 8u)) & 63u;
    } else {
        unsigned shift_s2 = (chunk - 2u) * 16u;
        unsigned shift_hi = shift_s2 + 6u;
        sc1_u = ((s2 >> shift_s2) & 0x0Fu) | (((s0 >> shift_hi) & 3u) << 4);
        min1_u = ((s2 >> (shift_s2 + 4u)) & 0x0Fu) | (((s1 >> shift_hi) & 3u) << 4);
        sc2_u = ((s2 >> (shift_s2 + 8u)) & 0x0Fu) | (((s0 >> (shift_hi + 8u)) & 3u) << 4);
        min2_u = ((s2 >> (shift_s2 + 12u)) & 0x0Fu) | (((s1 >> (shift_hi + 8u)) & 3u) << 4);
    }
    *d1 = d * (float)sc1_u;
    *m1 = dmin * (float)min1_u;
    *d2 = d * (float)sc2_u;
    *m2 = dmin * (float)min2_u;
}

__device__ __forceinline__ void scoria_q4k_dot_word(unsigned qw,
                                                    float4 x_lo,
                                                    float4 x_hi,
                                                    float* s_lo,
                                                    float* s_hi) {
    unsigned b0 = qw & 0xFFu;
    unsigned b1 = (qw >> 8) & 0xFFu;
    unsigned b2 = (qw >> 16) & 0xFFu;
    unsigned b3 = (qw >> 24) & 0xFFu;
    *s_lo += (float)(b0 & 0x0Fu) * x_lo.x
           + (float)(b1 & 0x0Fu) * x_lo.y
           + (float)(b2 & 0x0Fu) * x_lo.z
           + (float)(b3 & 0x0Fu) * x_lo.w;
    *s_hi += (float)(b0 >> 4) * x_hi.x
           + (float)(b1 >> 4) * x_hi.y
           + (float)(b2 >> 4) * x_hi.z
           + (float)(b3 >> 4) * x_hi.w;
}

// Q4_K decode GEMV.
//
// The workgroup is 128 threads = 4 waves = 16 groups of 8 lanes. Each group owns
// one 256-weight superblock: its 8 lanes split the 4 quant chunks x 2 nibble halves
// (32B of `qs` per lane pair) and the wave reduces the partial dots.
//
// A hard 16-group layout starves the block whenever `nb = k/256 < 16`
// (Qwen3-4B: nb=10 -> only 62.5% of groups had work, measured 342 GB/s vs the
// 7B model's 524 GB/s). `ROWS` rows per block are therefore chosen on the host so
// that `(ROWS/2) * nb >= 16`, i.e. every group gets at least one superblock per row
// pair, and rows per block grow as `k` shrinks.
template <unsigned ROWS>
__device__ __forceinline__ void gemv_q4_k_rows_impl(const unsigned char* __restrict__ weight,
                                                    const float* __restrict__ x,
                                                    const float* __restrict__ bias,
                                                    float* __restrict__ y,
                                                    unsigned n,
                                                    unsigned k) {
    unsigned row0 = blockIdx.x * ROWS;
    if (row0 >= n) return;

    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned grp = tid >> 3;
    unsigned lane_in_blk = tid & 7u;
    unsigned chunk = lane_in_blk >> 1;
    unsigned half_c = lane_in_blk & 1u;
    unsigned nb = k / 256u;
    size_t row_bytes = (size_t)nb * 144u;

    float acc[ROWS];
    #pragma unroll
    for (unsigned r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    #pragma unroll
    for (unsigned rp = 0; rp < ROWS / 2u; ++rp) {
        unsigned r0 = row0 + rp * 2u;
        if (r0 < n) {
            bool has_r1 = (r0 + 1u) < n;
            const unsigned char* w0 = weight + (size_t)r0 * row_bytes;
            const unsigned char* w1 = w0 + row_bytes;
            float a0 = 0.0f;
            float a1 = 0.0f;

            for (unsigned b = grp; b < nb; b += 16u) {
                const float* xp = x + (size_t)b * 256u + chunk * 64u + half_c * 16u;
                float4 x_lo0 = *(const float4*)(xp + 0u);
                float4 x_lo1 = *(const float4*)(xp + 4u);
                float4 x_lo2 = *(const float4*)(xp + 8u);
                float4 x_lo3 = *(const float4*)(xp + 12u);
                float4 x_hi0 = *(const float4*)(xp + 32u);
                float4 x_hi1 = *(const float4*)(xp + 36u);
                float4 x_hi2 = *(const float4*)(xp + 40u);
                float4 x_hi3 = *(const float4*)(xp + 44u);

                float xs_lo = (x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w)
                            + (x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w)
                            + (x_lo2.x + x_lo2.y + x_lo2.z + x_lo2.w)
                            + (x_lo3.x + x_lo3.y + x_lo3.z + x_lo3.w);
                float xs_hi = (x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w)
                            + (x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w)
                            + (x_hi2.x + x_hi2.y + x_hi2.z + x_hi2.w)
                            + (x_hi3.x + x_hi3.y + x_hi3.z + x_hi3.w);

                const unsigned char* blk0 = w0 + (size_t)b * 144u;
                uint4 hdr0 = *(const uint4*)blk0;
                uint4 q0 = *(const uint4*)(blk0 + 16u + (size_t)lane_in_blk * 16u);
                uint4 hdr1 = {0u, 0u, 0u, 0u};
                uint4 q1 = {0u, 0u, 0u, 0u};
                if (has_r1) {
                    const unsigned char* blk1 = w1 + (size_t)b * 144u;
                    hdr1 = *(const uint4*)blk1;
                    q1 = *(const uint4*)(blk1 + 16u + (size_t)lane_in_blk * 16u);
                }

                float d1_0, m1_0, d2_0, m2_0;
                scoria_q4k_unpack_scales(hdr0, chunk, &d1_0, &m1_0, &d2_0, &m2_0);
                float s_lo0 = 0.0f, s_hi0 = 0.0f;
                scoria_q4k_dot_word(q0.x, x_lo0, x_hi0, &s_lo0, &s_hi0);
                scoria_q4k_dot_word(q0.y, x_lo1, x_hi1, &s_lo0, &s_hi0);
                scoria_q4k_dot_word(q0.z, x_lo2, x_hi2, &s_lo0, &s_hi0);
                scoria_q4k_dot_word(q0.w, x_lo3, x_hi3, &s_lo0, &s_hi0);
                a0 += (d1_0 * s_lo0 - m1_0 * xs_lo) + (d2_0 * s_hi0 - m2_0 * xs_hi);

                if (has_r1) {
                    float d1_1, m1_1, d2_1, m2_1;
                    scoria_q4k_unpack_scales(hdr1, chunk, &d1_1, &m1_1, &d2_1, &m2_1);
                    float s_lo1 = 0.0f, s_hi1 = 0.0f;
                    scoria_q4k_dot_word(q1.x, x_lo0, x_hi0, &s_lo1, &s_hi1);
                    scoria_q4k_dot_word(q1.y, x_lo1, x_hi1, &s_lo1, &s_hi1);
                    scoria_q4k_dot_word(q1.z, x_lo2, x_hi2, &s_lo1, &s_hi1);
                    scoria_q4k_dot_word(q1.w, x_lo3, x_hi3, &s_lo1, &s_hi1);
                    a1 += (d1_1 * s_lo1 - m1_1 * xs_lo) + (d2_1 * s_hi1 - m2_1 * xs_hi);
                }
            }
            acc[rp * 2u] = a0;
            if (has_r1) acc[rp * 2u + 1u] = a1;
        }
    }

    __shared__ float s_red[ROWS][8];
    #pragma unroll
    for (unsigned r = 0; r < ROWS; ++r) {
        float s = scoria_wave_sum(acc[r]);
        if (lane == 0) s_red[r][wave_id] = s;
    }
    __syncthreads();
    if (tid < ROWS) {
        unsigned row = row0 + tid;
        if (row < n) {
            float sum = 0.0f;
            for (unsigned w = 0; w < n_waves; ++w) sum += s_red[tid][w];
            y[row] = sum + (bias ? bias[row] : 0.0f);
        }
    }
}

extern "C" __global__ void gemv_q4_k_f32(const unsigned char* __restrict__ weight,
                                         const float* __restrict__ x,
                                         const float* __restrict__ bias,
                                         float* __restrict__ y,
                                         unsigned n,
                                         unsigned k) {
    gemv_q4_k_rows_impl<2u>(weight, x, bias, y, n, k);
}

extern "C" __global__ void gemv_q4_k_r4_f32(const unsigned char* __restrict__ weight,
                                            const float* __restrict__ x,
                                            const float* __restrict__ bias,
                                            float* __restrict__ y,
                                            unsigned n,
                                            unsigned k) {
    gemv_q4_k_rows_impl<4u>(weight, x, bias, y, n, k);
}

extern "C" __global__ void gemv_q4_k_r8_f32(const unsigned char* __restrict__ weight,
                                            const float* __restrict__ x,
                                            const float* __restrict__ bias,
                                            float* __restrict__ y,
                                            unsigned n,
                                            unsigned k) {
    gemv_q4_k_rows_impl<8u>(weight, x, bias, y, n, k);
}

// Fused Q4_K gate + up GEMV + SiLU*up for m=1 decode.
// 4 waves/WG x 1 row/wave (4 rows/WG, zero LDS, zero barriers): each wave loads `x` once
// per superblock for gate+up while staying in gfx1201's 16-wave/SIMD32 register tier.
extern "C" __global__ void gemv_q4_k_gate_up_silu_f32(const unsigned char* __restrict__ w_gate,
                                                      const unsigned char* __restrict__ w_up,
                                                      const float* __restrict__ x,
                                                      float* __restrict__ y_out,
                                                      unsigned n,
                                                      unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    if (row >= n) return;

    unsigned grp = lane >> 3;
    unsigned lane_in_blk = lane & 7u;
    unsigned grp_stride = SCORIA_WAVE_SIZE >> 3;
    unsigned chunk = lane_in_blk >> 1;
    unsigned half_c = lane_in_blk & 1u;
    unsigned nb = k / 256u;
    size_t row_bytes = (size_t)nb * 144u;

    const unsigned char* wg = w_gate + (size_t)row * row_bytes;
    const unsigned char* wu = w_up + (size_t)row * row_bytes;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (unsigned b = grp; b < nb; b += grp_stride) {
        const unsigned char* bg = wg + (size_t)b * 144u;
        const unsigned char* bu = wu + (size_t)b * 144u;
        uint4 hdr_g = *(const uint4*)bg;
        uint4 q_g = *(const uint4*)(bg + 16u + (size_t)lane_in_blk * 16u);
        uint4 hdr_u = *(const uint4*)bu;
        uint4 q_u = *(const uint4*)(bu + 16u + (size_t)lane_in_blk * 16u);

        const float* xp = x + (size_t)b * 256u + chunk * 64u + half_c * 16u;
        float4 x_lo0 = *(const float4*)(xp + 0u);
        float4 x_lo1 = *(const float4*)(xp + 4u);
        float4 x_lo2 = *(const float4*)(xp + 8u);
        float4 x_lo3 = *(const float4*)(xp + 12u);
        float4 x_hi0 = *(const float4*)(xp + 32u);
        float4 x_hi1 = *(const float4*)(xp + 36u);
        float4 x_hi2 = *(const float4*)(xp + 40u);
        float4 x_hi3 = *(const float4*)(xp + 44u);

        float xs_lo = (x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w)
                    + (x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w)
                    + (x_lo2.x + x_lo2.y + x_lo2.z + x_lo2.w)
                    + (x_lo3.x + x_lo3.y + x_lo3.z + x_lo3.w);
        float xs_hi = (x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w)
                    + (x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w)
                    + (x_hi2.x + x_hi2.y + x_hi2.z + x_hi2.w)
                    + (x_hi3.x + x_hi3.y + x_hi3.z + x_hi3.w);

        float d1g, m1g, d2g, m2g;
        scoria_q4k_unpack_scales(hdr_g, chunk, &d1g, &m1g, &d2g, &m2g);
        float s_lo_g = 0.0f, s_hi_g = 0.0f;
        scoria_q4k_dot_word(q_g.x, x_lo0, x_hi0, &s_lo_g, &s_hi_g);
        scoria_q4k_dot_word(q_g.y, x_lo1, x_hi1, &s_lo_g, &s_hi_g);
        scoria_q4k_dot_word(q_g.z, x_lo2, x_hi2, &s_lo_g, &s_hi_g);
        scoria_q4k_dot_word(q_g.w, x_lo3, x_hi3, &s_lo_g, &s_hi_g);
        acc_g += (d1g * s_lo_g - m1g * xs_lo) + (d2g * s_hi_g - m2g * xs_hi);

        float d1u, m1u, d2u, m2u;
        scoria_q4k_unpack_scales(hdr_u, chunk, &d1u, &m1u, &d2u, &m2u);
        float s_lo_u = 0.0f, s_hi_u = 0.0f;
        scoria_q4k_dot_word(q_u.x, x_lo0, x_hi0, &s_lo_u, &s_hi_u);
        scoria_q4k_dot_word(q_u.y, x_lo1, x_hi1, &s_lo_u, &s_hi_u);
        scoria_q4k_dot_word(q_u.z, x_lo2, x_hi2, &s_lo_u, &s_hi_u);
        scoria_q4k_dot_word(q_u.w, x_lo3, x_hi3, &s_lo_u, &s_hi_u);
        acc_u += (d1u * s_lo_u - m1u * xs_lo) + (d2u * s_hi_u - m2u * xs_hi);
    }

    float sg = scoria_wave_sum(acc_g);
    float su = scoria_wave_sum(acc_u);
    if (lane == 0u) {
        y_out[row] = (sg / (1.0f + expf(-sg))) * su;
    }
}

// 48-byte 16B-aligned Q8_1 block per 32 floats:
// [0..31] int8 qs[32], [32..35] float d, [36..39] float s (d * sum(qs)), [40..47] pad.
extern "C" __global__ void quantize_q8_1_f32(const float* __restrict__ x,
                                             unsigned char* __restrict__ out_q8,
                                             unsigned k) {
    unsigned blk_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk_id * 32u >= k) return;
    unsigned lane = threadIdx.x & 31u;

    unsigned idx = blk_id * 32u + lane;
    float v = (idx < k) ? x[idx] : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = (int)rintf(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int q0 = q;
    int q1 = __shfl_xor(q, 1, 32);
    int q2 = __shfl_xor(q, 2, 32);
    int q3 = __shfl_xor(q, 3, 32);

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor(sum_q, off, 32);
    }

    unsigned char* dst = out_q8 + (size_t)blk_id * 48u;
    if ((lane & 3u) == 0u) {
        int packed = (q0 & 0xFF)
                   | ((q1 & 0xFF) << 8)
                   | ((q2 & 0xFF) << 16)
                   | ((q3 & 0xFF) << 24);
        ((int*)dst)[lane >> 2] = packed;
    }
    if (lane == 0u) {
        float2 hdr = {d, d * (float)sum_q};
        *(float2*)(dst + 32u) = hdr;
    }
}

extern "C" __global__ void gemv_q4_k_q8_1_f32(const unsigned char* __restrict__ weight,
                                              const unsigned char* __restrict__ x_q8,
                                              const float* __restrict__ bias,
                                              float* __restrict__ y,
                                              unsigned n,
                                              unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row0 = (blockIdx.x * waves_per_wg + wave_id) * 2u;
    if (row0 >= n) return;
    unsigned row1 = row0 + 1u;
    bool has_r1 = row1 < n;

    unsigned grp = lane >> 3;
    unsigned lane_in_blk = lane & 7u;
    unsigned grp_stride = SCORIA_WAVE_SIZE >> 3;
    unsigned chunk = lane_in_blk >> 1;
    unsigned half_c = lane_in_blk & 1u;
    unsigned nb = k / 256u;
    size_t row_bytes = (size_t)nb * 144u;

    const unsigned char* w0 = weight + (size_t)row0 * row_bytes;
    const unsigned char* w1 = has_r1 ? (w0 + row_bytes) : w0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (unsigned b = grp; b < nb; b += grp_stride) {
        const unsigned char* blk0 = w0 + (size_t)b * 144u;
        const unsigned char* blk1 = w1 + (size_t)b * 144u;
        uint4 hdr0 = *(const uint4*)blk0;
        uint4 q0 = *(const uint4*)(blk0 + 16u + (size_t)lane_in_blk * 16u);
        uint4 hdr1 = *(const uint4*)blk1;
        uint4 q1 = *(const uint4*)(blk1 + 16u + (size_t)lane_in_blk * 16u);

        const unsigned char* x_lo_blk = x_q8 + ((size_t)b * 8u + chunk * 2u) * 48u;
        const unsigned char* x_hi_blk = x_lo_blk + 48u;
        int4 qx_lo = *(const int4*)(x_lo_blk + (size_t)half_c * 16u);
        int4 qx_hi = *(const int4*)(x_hi_blk + (size_t)half_c * 16u);
        float2 ds_lo = *(const float2*)(x_lo_blk + 32u);
        float2 ds_hi = *(const float2*)(x_hi_blk + 32u);

        float d1_0, m1_0, d2_0, m2_0;
        scoria_q4k_unpack_scales(hdr0, chunk, &d1_0, &m1_0, &d2_0, &m2_0);
        int dot_lo0 = 0;
        dot_lo0 = scoria_dot4_u8_i8(q0.x & 0x0F0F0F0Fu, qx_lo.x, dot_lo0);
        dot_lo0 = scoria_dot4_u8_i8(q0.y & 0x0F0F0F0Fu, qx_lo.y, dot_lo0);
        dot_lo0 = scoria_dot4_u8_i8(q0.z & 0x0F0F0F0Fu, qx_lo.z, dot_lo0);
        dot_lo0 = scoria_dot4_u8_i8(q0.w & 0x0F0F0F0Fu, qx_lo.w, dot_lo0);
        int dot_hi0 = 0;
        dot_hi0 = scoria_dot4_u8_i8((q0.x >> 4) & 0x0F0F0F0Fu, qx_hi.x, dot_hi0);
        dot_hi0 = scoria_dot4_u8_i8((q0.y >> 4) & 0x0F0F0F0Fu, qx_hi.y, dot_hi0);
        dot_hi0 = scoria_dot4_u8_i8((q0.z >> 4) & 0x0F0F0F0Fu, qx_hi.z, dot_hi0);
        dot_hi0 = scoria_dot4_u8_i8((q0.w >> 4) & 0x0F0F0F0Fu, qx_hi.w, dot_hi0);
        acc0 += d1_0 * ds_lo.x * (float)dot_lo0 + d2_0 * ds_hi.x * (float)dot_hi0;
        if (half_c == 0u) {
            acc0 -= (m1_0 * ds_lo.y + m2_0 * ds_hi.y);
        }

        float d1_1, m1_1, d2_1, m2_1;
        scoria_q4k_unpack_scales(hdr1, chunk, &d1_1, &m1_1, &d2_1, &m2_1);
        int dot_lo1 = 0;
        dot_lo1 = scoria_dot4_u8_i8(q1.x & 0x0F0F0F0Fu, qx_lo.x, dot_lo1);
        dot_lo1 = scoria_dot4_u8_i8(q1.y & 0x0F0F0F0Fu, qx_lo.y, dot_lo1);
        dot_lo1 = scoria_dot4_u8_i8(q1.z & 0x0F0F0F0Fu, qx_lo.z, dot_lo1);
        dot_lo1 = scoria_dot4_u8_i8(q1.w & 0x0F0F0F0Fu, qx_lo.w, dot_lo1);
        int dot_hi1 = 0;
        dot_hi1 = scoria_dot4_u8_i8((q1.x >> 4) & 0x0F0F0F0Fu, qx_hi.x, dot_hi1);
        dot_hi1 = scoria_dot4_u8_i8((q1.y >> 4) & 0x0F0F0F0Fu, qx_hi.y, dot_hi1);
        dot_hi1 = scoria_dot4_u8_i8((q1.z >> 4) & 0x0F0F0F0Fu, qx_hi.z, dot_hi1);
        dot_hi1 = scoria_dot4_u8_i8((q1.w >> 4) & 0x0F0F0F0Fu, qx_hi.w, dot_hi1);
        acc1 += d1_1 * ds_lo.x * (float)dot_lo1 + d2_1 * ds_hi.x * (float)dot_hi1;
        if (half_c == 0u) {
            acc1 -= (m1_1 * ds_lo.y + m2_1 * ds_hi.y);
        }
    }

    float s0 = scoria_wave_sum(acc0);
    float s1 = scoria_wave_sum(acc1);
    if (lane == 0u) {
        y[row0] = s0 + (bias ? bias[row0] : 0.0f);
        if (has_r1) {
            y[row1] = s1 + (bias ? bias[row1] : 0.0f);
        }
    }
}

extern "C" __global__ void gemv_q4_k_gate_up_silu_q8_1_f32(const unsigned char* __restrict__ w_gate,
                                                           const unsigned char* __restrict__ w_up,
                                                           const unsigned char* __restrict__ x_q8,
                                                           float* __restrict__ y_out,
                                                           unsigned n,
                                                           unsigned k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    if (row >= n) return;

    unsigned grp = lane >> 3;
    unsigned lane_in_blk = lane & 7u;
    unsigned grp_stride = SCORIA_WAVE_SIZE >> 3;
    unsigned chunk = lane_in_blk >> 1;
    unsigned half_c = lane_in_blk & 1u;
    unsigned nb = k / 256u;
    size_t row_bytes = (size_t)nb * 144u;

    const unsigned char* wg = w_gate + (size_t)row * row_bytes;
    const unsigned char* wu = w_up + (size_t)row * row_bytes;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (unsigned b = grp; b < nb; b += grp_stride) {
        const unsigned char* bg = wg + (size_t)b * 144u;
        const unsigned char* bu = wu + (size_t)b * 144u;
        uint4 hdr_g = *(const uint4*)bg;
        uint4 q_g = *(const uint4*)(bg + 16u + (size_t)lane_in_blk * 16u);
        uint4 hdr_u = *(const uint4*)bu;
        uint4 q_u = *(const uint4*)(bu + 16u + (size_t)lane_in_blk * 16u);

        const unsigned char* x_lo_blk = x_q8 + ((size_t)b * 8u + chunk * 2u) * 48u;
        const unsigned char* x_hi_blk = x_lo_blk + 48u;
        int4 qx_lo = *(const int4*)(x_lo_blk + (size_t)half_c * 16u);
        int4 qx_hi = *(const int4*)(x_hi_blk + (size_t)half_c * 16u);
        float2 ds_lo = *(const float2*)(x_lo_blk + 32u);
        float2 ds_hi = *(const float2*)(x_hi_blk + 32u);

        float d1g, m1g, d2g, m2g;
        scoria_q4k_unpack_scales(hdr_g, chunk, &d1g, &m1g, &d2g, &m2g);
        int dot_lo_g = 0;
        dot_lo_g = scoria_dot4_u8_i8(q_g.x & 0x0F0F0F0Fu, qx_lo.x, dot_lo_g);
        dot_lo_g = scoria_dot4_u8_i8(q_g.y & 0x0F0F0F0Fu, qx_lo.y, dot_lo_g);
        dot_lo_g = scoria_dot4_u8_i8(q_g.z & 0x0F0F0F0Fu, qx_lo.z, dot_lo_g);
        dot_lo_g = scoria_dot4_u8_i8(q_g.w & 0x0F0F0F0Fu, qx_lo.w, dot_lo_g);
        int dot_hi_g = 0;
        dot_hi_g = scoria_dot4_u8_i8((q_g.x >> 4) & 0x0F0F0F0Fu, qx_hi.x, dot_hi_g);
        dot_hi_g = scoria_dot4_u8_i8((q_g.y >> 4) & 0x0F0F0F0Fu, qx_hi.y, dot_hi_g);
        dot_hi_g = scoria_dot4_u8_i8((q_g.z >> 4) & 0x0F0F0F0Fu, qx_hi.z, dot_hi_g);
        dot_hi_g = scoria_dot4_u8_i8((q_g.w >> 4) & 0x0F0F0F0Fu, qx_hi.w, dot_hi_g);
        acc_g += d1g * ds_lo.x * (float)dot_lo_g + d2g * ds_hi.x * (float)dot_hi_g;

        float d1u, m1u, d2u, m2u;
        scoria_q4k_unpack_scales(hdr_u, chunk, &d1u, &m1u, &d2u, &m2u);
        int dot_lo_u = 0;
        dot_lo_u = scoria_dot4_u8_i8(q_u.x & 0x0F0F0F0Fu, qx_lo.x, dot_lo_u);
        dot_lo_u = scoria_dot4_u8_i8(q_u.y & 0x0F0F0F0Fu, qx_lo.y, dot_lo_u);
        dot_lo_u = scoria_dot4_u8_i8(q_u.z & 0x0F0F0F0Fu, qx_lo.z, dot_lo_u);
        dot_lo_u = scoria_dot4_u8_i8(q_u.w & 0x0F0F0F0Fu, qx_lo.w, dot_lo_u);
        int dot_hi_u = 0;
        dot_hi_u = scoria_dot4_u8_i8((q_u.x >> 4) & 0x0F0F0F0Fu, qx_hi.x, dot_hi_u);
        dot_hi_u = scoria_dot4_u8_i8((q_u.y >> 4) & 0x0F0F0F0Fu, qx_hi.y, dot_hi_u);
        dot_hi_u = scoria_dot4_u8_i8((q_u.z >> 4) & 0x0F0F0F0Fu, qx_hi.z, dot_hi_u);
        dot_hi_u = scoria_dot4_u8_i8((q_u.w >> 4) & 0x0F0F0F0Fu, qx_hi.w, dot_hi_u);
        acc_u += d1u * ds_lo.x * (float)dot_lo_u + d2u * ds_hi.x * (float)dot_hi_u;

        if (half_c == 0u) {
            acc_g -= (m1g * ds_lo.y + m2g * ds_hi.y);
            acc_u -= (m1u * ds_lo.y + m2u * ds_hi.y);
        }
    }

    float sg = scoria_wave_sum(acc_g);
    float su = scoria_wave_sum(acc_u);
    if (lane == 0u) {
        float silu = sg / (1.0f + expf(-sg));
        y_out[row] = silu * su;
    }
}

extern "C" __global__ void gemv_q6_k_f32(const unsigned char* __restrict__ weight,
                                         const float* __restrict__ x,
                                         const float* __restrict__ bias,
                                         float* __restrict__ y,
                                         unsigned n,
                                         unsigned k) {
    unsigned row0 = blockIdx.x * 2u;
    if (row0 >= n) return;
    unsigned row1 = row0 + 1u;
    bool has_r1 = row1 < n;

    unsigned tid = threadIdx.x;
    unsigned lane = tid & (SCORIA_WAVE_SIZE - 1u);
    unsigned wave_id = tid / SCORIA_WAVE_SIZE;
    unsigned n_waves = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned sub_wave = tid >> 5;
    unsigned sub_lane = tid & 31u;
    unsigned h = sub_lane >> 4;
    unsigned p = (sub_lane & 15u) * 2u;
    int is = (int)(p >> 4);
    unsigned nb = k / 256u;

    const unsigned char* w0 = weight + (size_t)row0 * nb * 210u;
    const unsigned char* w1 = has_r1 ? (w0 + (size_t)nb * 210u) : nullptr;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (unsigned b = sub_wave; b < nb; b += 4u) {
        const float* xp = x + (size_t)b * 256u + (size_t)h * 128u + p;
        float2 x0 = *(const float2*)(xp);
        float2 x1 = *(const float2*)(xp + 32);
        float2 x2 = *(const float2*)(xp + 64);
        float2 x3 = *(const float2*)(xp + 96);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r == 0 || has_r1) {
                const unsigned char* blk = ((r == 0) ? w0 : w1) + (size_t)b * 210u;
                unsigned short ql0_16 = *(const unsigned short*)(blk + h * 64u + p);
                unsigned short ql1_16 = *(const unsigned short*)(blk + h * 64u + 32u + p);
                unsigned short qh_16 = *(const unsigned short*)(blk + 128u + h * 32u + p);
                float d = scoria_f16_bits_to_f32(*(const unsigned short*)(blk + 208u));
                const unsigned short* sc16 = (const unsigned short*)(blk + 192u + h * 8u);
                int sc_shift = is * 8;
                float sc0 = (float)(signed char)((sc16[0] >> sc_shift) & 0xFF);
                float sc2 = (float)(signed char)((sc16[1] >> sc_shift) & 0xFF);
                float sc4 = (float)(signed char)((sc16[2] >> sc_shift) & 0xFF);
                float sc6 = (float)(signed char)((sc16[3] >> sc_shift) & 0xFF);

                unsigned ql0a = ql0_16 & 0xFFu;
                unsigned ql1a = ql1_16 & 0xFFu;
                unsigned qha = qh_16 & 0xFFu;
                int q1a = (int)((ql0a & 0x0Fu) | ((qha & 0x03u) << 4)) - 32;
                int q2a = (int)((ql1a & 0x0Fu) | (((qha >> 2) & 0x03u) << 4)) - 32;
                int q3a = (int)((ql0a >> 4) | (((qha >> 4) & 0x03u) << 4)) - 32;
                int q4a = (int)((ql1a >> 4) | (((qha >> 6) & 0x03u) << 4)) - 32;

                unsigned ql0b = ql0_16 >> 8;
                unsigned ql1b = ql1_16 >> 8;
                unsigned qhb = qh_16 >> 8;
                int q1b = (int)((ql0b & 0x0Fu) | ((qhb & 0x03u) << 4)) - 32;
                int q2b = (int)((ql1b & 0x0Fu) | (((qhb >> 2) & 0x03u) << 4)) - 32;
                int q3b = (int)((ql0b >> 4) | (((qhb >> 4) & 0x03u) << 4)) - 32;
                int q4b = (int)((ql1b >> 4) | (((qhb >> 6) & 0x03u) << 4)) - 32;

                float delta = d * (sc0 * ((float)q1a * x0.x + (float)q1b * x0.y)
                                 + sc2 * ((float)q2a * x1.x + (float)q2b * x1.y)
                                 + sc4 * ((float)q3a * x2.x + (float)q3b * x2.y)
                                 + sc6 * ((float)q4a * x3.x + (float)q4b * x3.y));
                if (r == 0) {
                    acc0 += delta;
                } else {
                    acc1 += delta;
                }
            }
        }
    }

    float w0s = scoria_wave_sum(acc0);
    float w1s = scoria_wave_sum(acc1);
    __shared__ float s_red[2][32];
    if (lane == 0) {
        s_red[0][wave_id] = w0s;
        s_red[1][wave_id] = w1s;
    }
    __syncthreads();
    if (tid == 0) {
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (unsigned w = 0; w < n_waves; ++w) {
            sum0 += s_red[0][w];
            sum1 += s_red[1][w];
        }
        y[row0] = sum0 + (bias ? bias[row0] : 0.0f);
        if (has_r1) {
            y[row1] = sum1 + (bias ? bias[row1] : 0.0f);
        }
    }
}

#ifdef SCORIA_RDNA4
typedef float float8_t __attribute__((ext_vector_type(8)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef int int2_t __attribute__((ext_vector_type(2)));

extern "C" __global__ void wmma_probe_f16(const _Float16* __restrict__ A,
                                          const _Float16* __restrict__ B,
                                          float* __restrict__ out_c) {
    unsigned lane = threadIdx.x & 31u;
    unsigned mn = lane & 15u;
    unsigned k0 = (lane >> 4) * 8u;
    half8_t a_frag, b_frag;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a_frag[i] = A[mn * 16u + k0 + (unsigned)i];
        b_frag[i] = B[mn * 16u + k0 + (unsigned)i];
    }
    float8_t c_frag = {0};
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, c_frag);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_c[lane * 8u + (unsigned)i] = c_frag[i];
    }
}

extern "C" __global__ void wmma_probe_fp8(const unsigned char* __restrict__ A,
                                          const unsigned char* __restrict__ B,
                                          float* __restrict__ out_c) {
    unsigned lane = threadIdx.x & 31u;
    unsigned mn = lane & 15u;
    unsigned k0 = (lane >> 4) * 8u;
    int2_t a_frag = *(const int2_t*)(A + mn * 16u + k0);
    int2_t b_frag = *(const int2_t*)(B + mn * 16u + k0);
    float8_t c_frag = {0};
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_frag, b_frag, c_frag);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_c[lane * 8u + (unsigned)i] = c_frag[i];
    }
}

__device__ __forceinline__ uint2 scoria_pack_h4(_Float16 h0, _Float16 h1, _Float16 h2, _Float16 h3) {
    union {
        _Float16 h[4];
        uint2 u;
    } p;
    p.h[0] = h0;
    p.h[1] = h1;
    p.h[2] = h2;
    p.h[3] = h3;
    return p.u;
}

struct WmmaLoaderF16 {
    struct Regs {
        uint4 v;
        bool valid;
    };

    static __device__ __forceinline__ Regs fetch(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid) {
        Regs r;
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        unsigned gn = n0 + rw;
        r.valid = gn < n;
        if (r.valid) {
            r.v = *(const uint4*)(weight + ((size_t)gn * k + k0 + l0) * 2u);
        } else {
            r.v = make_uint4(0u, 0u, 0u, 0u);
        }
        return r;
    }

    static __device__ __forceinline__ void store(const Regs& r,
                                                 unsigned /*k0*/,
                                                 unsigned tid,
                                                 _Float16 s_w[64][36]) {
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        uint2* dst = (uint2*)(&s_w[rw][l0]);
        dst[0] = make_uint2(r.v.x, r.v.y);
        dst[1] = make_uint2(r.v.z, r.v.w);
    }

    static __device__ __forceinline__ void load(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid,
                                                _Float16 s_w[64][36]) {
        Regs r = fetch(weight, k, n, n0, k0, tid);
        store(r, k0, tid, s_w);
    }
};

struct WmmaLoaderQ8_0 {
    struct Regs {
        float d;
        unsigned q_lo;
        unsigned q_hi;
        bool valid;
    };

    static __device__ __forceinline__ Regs fetch(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid) {
        Regs r;
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        unsigned gn = n0 + rw;
        r.valid = gn < n;
        if (!r.valid) {
            r.d = 0.0f;
            r.q_lo = 0u;
            r.q_hi = 0u;
            return r;
        }
        unsigned nb = k / 32u;
        unsigned b = k0 >> 5;
        const unsigned char* blk = weight + ((size_t)gn * nb + b) * 34u;
        r.d = scoria_f16_bits_to_f32(*(const unsigned short*)blk);
        const unsigned short* qs16 = (const unsigned short*)(blk + 2u + l0);
        r.q_lo = (unsigned)qs16[0] | ((unsigned)qs16[1] << 16);
        r.q_hi = (unsigned)qs16[2] | ((unsigned)qs16[3] << 16);
        return r;
    }

    static __device__ __forceinline__ void store(const Regs& r,
                                                 unsigned /*k0*/,
                                                 unsigned tid,
                                                 _Float16 s_w[64][36]) {
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        uint2* dst = (uint2*)(&s_w[rw][l0]);
        if (!r.valid) {
            dst[0] = make_uint2(0u, 0u);
            dst[1] = make_uint2(0u, 0u);
            return;
        }
        float d = r.d;
        dst[0] = scoria_pack_h4(
            (_Float16)(d * (float)(signed char)(r.q_lo & 0xFFu)),
            (_Float16)(d * (float)(signed char)((r.q_lo >> 8) & 0xFFu)),
            (_Float16)(d * (float)(signed char)((r.q_lo >> 16) & 0xFFu)),
            (_Float16)(d * (float)(signed char)(r.q_lo >> 24)));
        dst[1] = scoria_pack_h4(
            (_Float16)(d * (float)(signed char)(r.q_hi & 0xFFu)),
            (_Float16)(d * (float)(signed char)((r.q_hi >> 8) & 0xFFu)),
            (_Float16)(d * (float)(signed char)((r.q_hi >> 16) & 0xFFu)),
            (_Float16)(d * (float)(signed char)(r.q_hi >> 24)));
    }

    static __device__ __forceinline__ void load(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid,
                                                _Float16 s_w[64][36]) {
        Regs r = fetch(weight, k, n, n0, k0, tid);
        store(r, k0, tid, s_w);
    }
};

struct WmmaLoaderQ5_0 {
    struct Regs {
        float d;
        unsigned qh;
        unsigned q4bytes;
        bool valid;
    };

    static __device__ __forceinline__ Regs fetch(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid) {
        Regs r;
        unsigned rw = tid >> 2;
        unsigned t4 = tid & 3u;
        unsigned j0 = t4 * 4u;
        unsigned gn = n0 + rw;
        r.valid = gn < n;
        if (!r.valid) {
            r.d = 0.0f;
            r.qh = 0u;
            r.q4bytes = 0u;
            return r;
        }
        unsigned nb = k / 32u;
        unsigned b = k0 >> 5;
        const unsigned char* blk = weight + ((size_t)gn * nb + b) * 22u;
        r.d = scoria_f16_bits_to_f32(*(const unsigned short*)blk);
        r.qh = (unsigned)(*(const unsigned short*)(blk + 2u))
             | ((unsigned)(*(const unsigned short*)(blk + 4u)) << 16);
        const unsigned short* qs16 = (const unsigned short*)(blk + 6u + j0);
        r.q4bytes = (unsigned)qs16[0] | ((unsigned)qs16[1] << 16);
        return r;
    }

    static __device__ __forceinline__ void store(const Regs& r,
                                                 unsigned /*k0*/,
                                                 unsigned tid,
                                                 _Float16 s_w[64][36]) {
        unsigned rw = tid >> 2;
        unsigned j0 = (tid & 3u) * 4u;
        if (!r.valid) {
            *(uint2*)(&s_w[rw][j0]) = make_uint2(0u, 0u);
            *(uint2*)(&s_w[rw][j0 + 16u]) = make_uint2(0u, 0u);
            return;
        }
        _Float16 h0[4], h1[4];
        #pragma unroll
        for (unsigned u = 0; u < 4u; ++u) {
            unsigned j = j0 + u;
            unsigned qb = (r.q4bytes >> (u * 8u)) & 0xFFu;
            unsigned xh_0 = ((r.qh >> j) << 4) & 0x10u;
            unsigned xh_1 = (r.qh >> (j + 12u)) & 0x10u;
            int q0 = (int)((qb & 0x0Fu) | xh_0) - 16;
            int q1 = (int)((qb >> 4) | xh_1) - 16;
            h0[u] = (_Float16)(r.d * (float)q0);
            h1[u] = (_Float16)(r.d * (float)q1);
        }
        *(uint2*)(&s_w[rw][j0]) = scoria_pack_h4(h0[0], h0[1], h0[2], h0[3]);
        *(uint2*)(&s_w[rw][j0 + 16u]) = scoria_pack_h4(h1[0], h1[1], h1[2], h1[3]);
    }

    static __device__ __forceinline__ void load(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid,
                                                _Float16 s_w[64][36]) {
        Regs r = fetch(weight, k, n, n0, k0, tid);
        store(r, k0, tid, s_w);
    }
};

struct WmmaLoaderQ4_K {
    struct Regs {
        uint4 hdr;
        uint2 q8;
        bool valid;
    };

    static __device__ __forceinline__ Regs fetch(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid) {
        Regs r;
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        unsigned gn = n0 + rw;
        r.valid = gn < n;
        if (!r.valid) {
            r.hdr = make_uint4(0u, 0u, 0u, 0u);
            r.q8 = make_uint2(0u, 0u);
            return r;
        }
        unsigned nb = k / 256u;
        unsigned b = k0 >> 8;
        unsigned chunk = (k0 >> 6) & 3u;
        const unsigned char* blk = weight + ((size_t)gn * nb + b) * 144u;
        r.hdr = *(const uint4*)blk;
        r.q8 = *(const uint2*)(blk + 16u + chunk * 32u + l0);
        return r;
    }

    static __device__ __forceinline__ void store_half(const Regs& r,
                                                      unsigned chunk,
                                                      unsigned hi,
                                                      unsigned tid,
                                                      _Float16 s_w[64][36]) {
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        uint2* dst = (uint2*)(&s_w[rw][l0]);
        if (!r.valid) {
            dst[0] = make_uint2(0u, 0u);
            dst[1] = make_uint2(0u, 0u);
            return;
        }
        float d1, m1, d2, m2;
        scoria_q4k_unpack_scales(r.hdr, chunk, &d1, &m1, &d2, &m2);
        float d_eff = hi ? d2 : d1;
        float m_eff = hi ? m2 : m1;

        _Float16 lo_h[4], hi_h[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned b_lo = (r.q8.x >> (i * 8)) & 0xFFu;
            unsigned b_hi = (r.q8.y >> (i * 8)) & 0xFFu;
            unsigned nib_lo = hi ? (b_lo >> 4) : (b_lo & 0x0Fu);
            unsigned nib_hi = hi ? (b_hi >> 4) : (b_hi & 0x0Fu);
            lo_h[i] = (_Float16)(d_eff * (float)nib_lo - m_eff);
            hi_h[i] = (_Float16)(d_eff * (float)nib_hi - m_eff);
        }
        dst[0] = scoria_pack_h4(lo_h[0], lo_h[1], lo_h[2], lo_h[3]);
        dst[1] = scoria_pack_h4(hi_h[0], hi_h[1], hi_h[2], hi_h[3]);
    }

    static __device__ __forceinline__ void store(const Regs& r,
                                                 unsigned k0,
                                                 unsigned tid,
                                                 _Float16 s_w[64][36]) {
        unsigned sub32 = (k0 >> 5) & 7u;
        store_half(r, sub32 >> 1, sub32 & 1u, tid, s_w);
    }

    static __device__ __forceinline__ void load(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid,
                                                _Float16 s_w[64][36]) {
        Regs r = fetch(weight, k, n, n0, k0, tid);
        store(r, k0, tid, s_w);
    }

    static __device__ __forceinline__ void store_fp8_k64(const Regs& r,
                                                           unsigned chunk,
                                                           unsigned tid,
                                                           unsigned char s_w[64][72],
                                                           float s_sw[64]) {
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        uint2* dst_lo = (uint2*)(&s_w[rw][l0]);
        uint2* dst_hi = (uint2*)(&s_w[rw][32u + l0]);
        if (!r.valid) {
            *dst_lo = make_uint2(0u, 0u);
            *dst_hi = make_uint2(0u, 0u);
            if ((tid & 3u) == 0u) {
                s_sw[rw] = 0.0f;
            }
            return;
        }
        float d1, m1, d2, m2;
        scoria_q4k_unpack_scales(r.hdr, chunk, &d1, &m1, &d2, &m2);
        float w_amax = fmaxf(
            fmaxf(fabsf(m1), fabsf(15.0f * d1 - m1)),
            fmaxf(fabsf(m2), fabsf(15.0f * d2 - m2)));
        float inv_sw = (w_amax > 0.0f) ? (440.0f / w_amax) : 0.0f;
        float sw = (w_amax > 0.0f) ? (w_amax * (1.0f / 440.0f)) : 0.0f;
        if ((tid & 3u) == 0u) {
            s_sw[rw] = sw;
        }
        float d1_s = d1 * inv_sw;
        float m1_s = m1 * inv_sw;
        float d2_s = d2 * inv_sw;
        float m2_s = m2 * inv_sw;

        float lo0[4], lo1[4], hi0[4], hi1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned b_lo = (r.q8.x >> (i * 8)) & 0xFFu;
            unsigned b_hi = (r.q8.y >> (i * 8)) & 0xFFu;
            lo0[i] = d1_s * (float)(b_lo & 0x0Fu) - m1_s;
            lo1[i] = d1_s * (float)(b_hi & 0x0Fu) - m1_s;
            hi0[i] = d2_s * (float)(b_lo >> 4) - m2_s;
            hi1[i] = d2_s * (float)(b_hi >> 4) - m2_s;
        }
        *dst_lo = make_uint2(
            scoria_pack_fp8x4(lo0[0], lo0[1], lo0[2], lo0[3]),
            scoria_pack_fp8x4(lo1[0], lo1[1], lo1[2], lo1[3]));
        *dst_hi = make_uint2(
            scoria_pack_fp8x4(hi0[0], hi0[1], hi0[2], hi0[3]),
            scoria_pack_fp8x4(hi1[0], hi1[1], hi1[2], hi1[3]));
    }
};

struct WmmaLoaderQ6_K {
    struct Regs {
        float d_sc;
        unsigned ql0;
        unsigned ql1;
        unsigned qh0;
        unsigned qh1;
        bool valid;
    };

    static __device__ __forceinline__ Regs fetch(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid) {
        Regs r;
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        unsigned gn = n0 + rw;
        r.valid = gn < n;
        if (!r.valid) {
            r.d_sc = 0.0f;
            r.ql0 = r.ql1 = r.qh0 = r.qh1 = 0u;
            return r;
        }
        unsigned nb = k / 256u;
        unsigned b = k0 >> 8;
        unsigned sub32 = (k0 >> 5) & 7u;
        unsigned h = sub32 >> 2;
        unsigned q_part = sub32 & 3u;
        unsigned is = l0 >> 4;
        const unsigned char* blk = weight + ((size_t)gn * nb + b) * 210u;
        float d = scoria_f16_bits_to_f32(*(const unsigned short*)(blk + 208u));
        float sc = (float)(signed char)blk[192u + h * 8u + is + q_part * 2u];
        r.d_sc = d * sc;

        const unsigned short* ql_ptr =
            (const unsigned short*)(blk + h * 64u + ((q_part & 1u) ? 32u : 0u) + l0);
        const unsigned short* qh_ptr = (const unsigned short*)(blk + 128u + h * 32u + l0);
        r.ql0 = (unsigned)ql_ptr[0] | ((unsigned)ql_ptr[1] << 16);
        r.ql1 = (unsigned)ql_ptr[2] | ((unsigned)ql_ptr[3] << 16);
        r.qh0 = (unsigned)qh_ptr[0] | ((unsigned)qh_ptr[1] << 16);
        r.qh1 = (unsigned)qh_ptr[2] | ((unsigned)qh_ptr[3] << 16);
        return r;
    }

    static __device__ __forceinline__ void store(const Regs& r,
                                                 unsigned k0,
                                                 unsigned tid,
                                                 _Float16 s_w[64][36]) {
        unsigned rw = tid >> 2;
        unsigned l0 = (tid & 3u) * 8u;
        uint2* dst = (uint2*)(&s_w[rw][l0]);
        if (!r.valid) {
            dst[0] = make_uint2(0u, 0u);
            dst[1] = make_uint2(0u, 0u);
            return;
        }
        unsigned sub32 = (k0 >> 5) & 7u;
        unsigned q_part = sub32 & 3u;
        unsigned ql_shift = (q_part >= 2u) ? 4u : 0u;
        unsigned qh_shift = q_part * 2u;

        _Float16 h0[4], h1[4];
        #pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            unsigned qla = (r.ql0 >> (i * 8u)) & 0xFFu;
            unsigned qha = (r.qh0 >> (i * 8u)) & 0xFFu;
            int qa = (int)(((qla >> ql_shift) & 0x0Fu) | (((qha >> qh_shift) & 0x03u) << 4)) - 32;
            h0[i] = (_Float16)(r.d_sc * (float)qa);

            unsigned qlb = (r.ql1 >> (i * 8u)) & 0xFFu;
            unsigned qhb = (r.qh1 >> (i * 8u)) & 0xFFu;
            int qb = (int)(((qlb >> ql_shift) & 0x0Fu) | (((qhb >> qh_shift) & 0x03u) << 4)) - 32;
            h1[i] = (_Float16)(r.d_sc * (float)qb);
        }
        dst[0] = scoria_pack_h4(h0[0], h0[1], h0[2], h0[3]);
        dst[1] = scoria_pack_h4(h1[0], h1[1], h1[2], h1[3]);
    }

    static __device__ __forceinline__ void load(const unsigned char* __restrict__ weight,
                                                unsigned k,
                                                unsigned n,
                                                unsigned n0,
                                                unsigned k0,
                                                unsigned tid,
                                                _Float16 s_w[64][36]) {
        Regs r = fetch(weight, k, n, n0, k0, tid);
        store(r, k0, tid, s_w);
    }
};

__device__ __forceinline__ void scoria_fetch_x64(const float* __restrict__ x,
                                                 unsigned m0,
                                                 unsigned m,
                                                 unsigned k,
                                                 unsigned k0,
                                                 unsigned rx,
                                                 unsigned cx,
                                                 float4* xv0,
                                                 float4* xv1) {
    unsigned gm0 = m0 + rx;
    unsigned gm1 = m0 + 32u + rx;
    *xv0 = (gm0 < m) ? *(const float4*)(x + (size_t)gm0 * k + k0 + cx)
                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *xv1 = (gm1 < m) ? *(const float4*)(x + (size_t)gm1 * k + k0 + cx)
                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ void scoria_store_x64(float4 xv0,
                                                 float4 xv1,
                                                 unsigned rx,
                                                 unsigned cx,
                                                 _Float16 s_x[64][36]) {
    *(uint2*)(&s_x[rx][cx]) = scoria_pack_h4(
        (_Float16)xv0.x, (_Float16)xv0.y, (_Float16)xv0.z, (_Float16)xv0.w);
    *(uint2*)(&s_x[32u + rx][cx]) = scoria_pack_h4(
        (_Float16)xv1.x, (_Float16)xv1.y, (_Float16)xv1.z, (_Float16)xv1.w);
}

__device__ __forceinline__ void scoria_wmma_step64x128(const _Float16 s_x[64][36],
                                                      const _Float16 s_w[128][36],
                                                      unsigned wm,
                                                      unsigned wn,
                                                      unsigned mn,
                                                      unsigned k_off,
                                                      float8_t acc[4]) {
    #pragma unroll
    for (unsigned kk = 0u; kk < 32u; kk += 16u) {
        half8_t a0, a1, b0, b1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a0[i] = s_x[(wm * 2u + 0u) * 16u + mn][kk + k_off + (unsigned)i];
            a1[i] = s_x[(wm * 2u + 1u) * 16u + mn][kk + k_off + (unsigned)i];
            b0[i] = s_w[(wn * 2u + 0u) * 16u + mn][kk + k_off + (unsigned)i];
            b1[i] = s_w[(wn * 2u + 1u) * 16u + mn][kk + k_off + (unsigned)i];
        }
        acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[0]);
        acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc[1]);
        acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc[2]);
        acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc[3]);
    }
}

// Double-buffered prefill GEMM: 64x128 macro-tile, 32-deep K step, four 16x16 WMMA
// accumulators per wave, split fetch/store loaders with packed 64-bit LDS stores and
// one barrier per K-step overlapping global loads with WMMA math.
template <typename WeightLoader>
__device__ __forceinline__ void gemm_wmma_wide_impl(const unsigned char* __restrict__ weight,
                                                     const float* __restrict__ x,
                                                     const float* __restrict__ bias,
                                                     float* __restrict__ y,
                                                     unsigned m,
                                                     unsigned n,
                                                     unsigned k) {
    if (m == 0u || n == 0u || k == 0u) return;
    unsigned tid = threadIdx.x;
    unsigned wave_id = tid >> 5;
    unsigned lane = tid & 31u;
    unsigned wm = wave_id >> 2;
    unsigned wn = wave_id & 3u;
    unsigned m0 = blockIdx.y * 64u;
    unsigned n0 = blockIdx.x * 128u;

    __shared__ _Float16 s_x[2][64][36];
    __shared__ _Float16 s_w[2][128][36];

    float8_t acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = (float8_t){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    unsigned rx = tid >> 3;
    unsigned cx = (tid & 7u) * 4u;
    unsigned mn = lane & 15u;
    unsigned k_off = (lane >> 4) * 8u;

    float4 xv0, xv1;
    typename WeightLoader::Regs rw0, rw1;
    scoria_fetch_x64(x, m0, m, k, 0u, rx, cx, &xv0, &xv1);
    rw0 = WeightLoader::fetch(weight, k, n, n0, 0u, tid);
    rw1 = WeightLoader::fetch(weight, k, n, n0 + 64u, 0u, tid);
    scoria_store_x64(xv0, xv1, rx, cx, s_x[0]);
    WeightLoader::store(rw0, 0u, tid, s_w[0]);
    WeightLoader::store(rw1, 0u, tid, s_w[0] + 64);
    __syncthreads();

    unsigned buf = 0u;
    for (unsigned k0 = 32u; k0 < k; k0 += 32u) {
        scoria_fetch_x64(x, m0, m, k, k0, rx, cx, &xv0, &xv1);
        rw0 = WeightLoader::fetch(weight, k, n, n0, k0, tid);
        rw1 = WeightLoader::fetch(weight, k, n, n0 + 64u, k0, tid);

        scoria_wmma_step64x128(s_x[buf], s_w[buf], wm, wn, mn, k_off, acc);

        unsigned next_buf = buf ^ 1u;
        scoria_store_x64(xv0, xv1, rx, cx, s_x[next_buf]);
        WeightLoader::store(rw0, k0, tid, s_w[next_buf]);
        WeightLoader::store(rw1, k0, tid, s_w[next_buf] + 64);
        __syncthreads();
        buf = next_buf;
    }

    scoria_wmma_step64x128(s_x[buf], s_w[buf], wm, wn, mn, k_off, acc);

    #pragma unroll
    for (unsigned im = 0; im < 2u; ++im) {
        #pragma unroll
        for (unsigned in = 0; in < 2u; ++in) {
            float8_t c = acc[im * 2u + in];
            unsigned out_n = n0 + (wn * 2u + in) * 16u + mn;
            if (out_n < n) {
                float b_val = bias ? bias[out_n] : 0.0f;
                unsigned m_base = m0 + (wm * 2u + im) * 16u + (lane >> 4) * 8u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned out_m = m_base + (unsigned)i;
                    if (out_m < m) {
                        y[(size_t)out_m * n + out_n] = c[i] + b_val;
                    }
                }
            }
        }
    }
}

// Specialized 2-half Q4_K double-buffered GEMM: fetches uint4 hdr + uint2 q8 ONCE per 64
// K-elements and keeps them resident across both lo (k0) and hi (k0+32) halves.
__device__ __forceinline__ void gemm_wmma_q4_k_dbuf_impl(const unsigned char* __restrict__ weight,
                                                         const float* __restrict__ x,
                                                         const float* __restrict__ bias,
                                                         float* __restrict__ y,
                                                         unsigned m,
                                                         unsigned n,
                                                         unsigned k) {
    if (m == 0u || n == 0u || k == 0u) return;
    unsigned tid = threadIdx.x;
    unsigned wave_id = tid >> 5;
    unsigned lane = tid & 31u;
    unsigned wm = wave_id >> 2;
    unsigned wn = wave_id & 3u;
    unsigned m0 = blockIdx.y * 64u;
    unsigned n0 = blockIdx.x * 128u;

    __shared__ _Float16 s_x[2][64][36];
    __shared__ _Float16 s_w[2][128][36];

    float8_t acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = (float8_t){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    unsigned rx = tid >> 3;
    unsigned cx = (tid & 7u) * 4u;
    unsigned mn = lane & 15u;
    unsigned k_off = (lane >> 4) * 8u;

    float4 xv0, xv1;
    WmmaLoaderQ4_K::Regs rw0 = WmmaLoaderQ4_K::fetch(weight, k, n, n0, 0u, tid);
    WmmaLoaderQ4_K::Regs rw1 = WmmaLoaderQ4_K::fetch(weight, k, n, n0 + 64u, 0u, tid);
    scoria_fetch_x64(x, m0, m, k, 0u, rx, cx, &xv0, &xv1);
    scoria_store_x64(xv0, xv1, rx, cx, s_x[0]);
    WmmaLoaderQ4_K::store_half(rw0, 0u, 0u, tid, s_w[0]);
    WmmaLoaderQ4_K::store_half(rw1, 0u, 0u, tid, s_w[0] + 64);
    __syncthreads();

    unsigned buf = 0u;
    for (unsigned k0 = 0u; k0 < k; k0 += 64u) {
        unsigned chunk = (k0 >> 6) & 3u;

        // Half 0 compute on `buf` overlapped with X(k0 + 32) load + W_hi store into `buf ^ 1`.
        scoria_fetch_x64(x, m0, m, k, k0 + 32u, rx, cx, &xv0, &xv1);
        scoria_wmma_step64x128(s_x[buf], s_w[buf], wm, wn, mn, k_off, acc);
        unsigned b_hi = buf ^ 1u;
        scoria_store_x64(xv0, xv1, rx, cx, s_x[b_hi]);
        WmmaLoaderQ4_K::store_half(rw0, chunk, 1u, tid, s_w[b_hi]);
        WmmaLoaderQ4_K::store_half(rw1, chunk, 1u, tid, s_w[b_hi] + 64);
        __syncthreads();
        buf = b_hi;

        // Half 1 compute on `buf` overlapped with next 64-K X & W fetch if any remain.
        if (k0 + 64u < k) {
            unsigned nk = k0 + 64u;
            unsigned nchunk = (nk >> 6) & 3u;
            scoria_fetch_x64(x, m0, m, k, nk, rx, cx, &xv0, &xv1);
            rw0 = WmmaLoaderQ4_K::fetch(weight, k, n, n0, nk, tid);
            rw1 = WmmaLoaderQ4_K::fetch(weight, k, n, n0 + 64u, nk, tid);
            scoria_wmma_step64x128(s_x[buf], s_w[buf], wm, wn, mn, k_off, acc);
            unsigned b_next = buf ^ 1u;
            scoria_store_x64(xv0, xv1, rx, cx, s_x[b_next]);
            WmmaLoaderQ4_K::store_half(rw0, nchunk, 0u, tid, s_w[b_next]);
            WmmaLoaderQ4_K::store_half(rw1, nchunk, 0u, tid, s_w[b_next] + 64);
            __syncthreads();
            buf = b_next;
        } else {
            scoria_wmma_step64x128(s_x[buf], s_w[buf], wm, wn, mn, k_off, acc);
        }
    }

    #pragma unroll
    for (unsigned im = 0; im < 2u; ++im) {
        #pragma unroll
        for (unsigned in = 0; in < 2u; ++in) {
            float8_t c = acc[im * 2u + in];
            unsigned out_n = n0 + (wn * 2u + in) * 16u + mn;
            if (out_n < n) {
                float b_val = bias ? bias[out_n] : 0.0f;
                unsigned m_base = m0 + (wm * 2u + im) * 16u + (lane >> 4) * 8u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned out_m = m_base + (unsigned)i;
                    if (out_m < m) {
                        y[(size_t)out_m * n + out_n] = c[i] + b_val;
                    }
                }
            }
        }
    }
}

// Narrow variant: 32x64 macro-tile (one 16x16 WMMA per wave). Keeps enough blocks to
// fill the CUs when the output matrix is small (e.g. Qwen3-4B kv projections at
// n=1024, where the wide tile would launch only 16 blocks for 64 CUs).
template <typename WeightLoader>
__device__ __forceinline__ void gemm_wmma_narrow_impl(const unsigned char* __restrict__ weight,
                                                      const float* __restrict__ x,
                                                      const float* __restrict__ bias,
                                                      float* __restrict__ y,
                                                      unsigned m,
                                                      unsigned n,
                                                      unsigned k) {
    if (m == 0u || n == 0u || k == 0u) return;
    unsigned tid = threadIdx.x;
    unsigned wave_id = tid >> 5;
    unsigned lane = tid & 31u;
    unsigned wm = wave_id >> 2;
    unsigned wn = wave_id & 3u;
    unsigned m0 = blockIdx.y * 32u;
    unsigned n0 = blockIdx.x * 64u;

    __shared__ _Float16 s_x[32][36];
    __shared__ _Float16 s_w[64][36];

    float8_t c_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    unsigned rx = tid >> 3;
    unsigned cx = (tid & 7u) * 4u;
    unsigned gm = m0 + rx;

    unsigned mn = lane & 15u;
    unsigned k_off = (lane >> 4) * 8u;

    for (unsigned k0 = 0; k0 < k; k0 += 32u) {
        if (gm < m) {
            float4 xv = *(const float4*)(x + (size_t)gm * k + k0 + cx);
            s_x[rx][cx + 0u] = (_Float16)xv.x;
            s_x[rx][cx + 1u] = (_Float16)xv.y;
            s_x[rx][cx + 2u] = (_Float16)xv.z;
            s_x[rx][cx + 3u] = (_Float16)xv.w;
        } else {
            s_x[rx][cx + 0u] = (_Float16)0.0f;
            s_x[rx][cx + 1u] = (_Float16)0.0f;
            s_x[rx][cx + 2u] = (_Float16)0.0f;
            s_x[rx][cx + 3u] = (_Float16)0.0f;
        }

        WeightLoader::load(weight, k, n, n0, k0, tid, s_w);
        __syncthreads();

        #pragma unroll
        for (unsigned kk = 0u; kk < 32u; kk += 16u) {
            half8_t a_frag, b_frag;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a_frag[i] = s_x[wm * 16u + mn][kk + k_off + (unsigned)i];
                b_frag[i] = s_w[wn * 16u + mn][kk + k_off + (unsigned)i];
            }
            c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    unsigned out_n = n0 + wn * 16u + (lane & 15u);
    if (out_n < n) {
        float b_val = bias ? bias[out_n] : 0.0f;
        unsigned m_base = m0 + wm * 16u + (lane >> 4) * 8u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned out_m = m_base + (unsigned)i;
            if (out_m < m) {
                y[(size_t)out_m * n + out_n] = c_frag[i] + b_val;
            }
        }
    }
}

extern "C" __global__ void gemm_wmma_narrow_f16(const unsigned char* __restrict__ weight,
                                                const float* __restrict__ x,
                                                const float* __restrict__ bias,
                                                float* __restrict__ y,
                                                unsigned m,
                                                unsigned n,
                                                unsigned k) {
    gemm_wmma_narrow_impl<WmmaLoaderF16>(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_narrow_q5_0(const unsigned char* __restrict__ weight,
                                                 const float* __restrict__ x,
                                                 const float* __restrict__ bias,
                                                 float* __restrict__ y,
                                                 unsigned m,
                                                 unsigned n,
                                                 unsigned k) {
    gemm_wmma_narrow_impl<WmmaLoaderQ5_0>(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_narrow_q8_0(const unsigned char* __restrict__ weight,
                                                 const float* __restrict__ x,
                                                 const float* __restrict__ bias,
                                                 float* __restrict__ y,
                                                 unsigned m,
                                                 unsigned n,
                                                 unsigned k) {
    gemm_wmma_narrow_impl<WmmaLoaderQ8_0>(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_narrow_q4_k(const unsigned char* __restrict__ weight,
                                                 const float* __restrict__ x,
                                                 const float* __restrict__ bias,
                                                 float* __restrict__ y,
                                                 unsigned m,
                                                 unsigned n,
                                                 unsigned k) {
    gemm_wmma_narrow_impl<WmmaLoaderQ4_K>(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_narrow_q6_k(const unsigned char* __restrict__ weight,
                                                 const float* __restrict__ x,
                                                 const float* __restrict__ bias,
                                                 float* __restrict__ y,
                                                 unsigned m,
                                                 unsigned n,
                                                 unsigned k) {
    gemm_wmma_narrow_impl<WmmaLoaderQ6_K>(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_f16(const unsigned char* __restrict__ weight,
                                         const float* __restrict__ x,
                                         const float* __restrict__ bias,
                                         float* __restrict__ y,
                                         unsigned m,
                                         unsigned n,
                                         unsigned k) {
    gemm_wmma_wide_impl<WmmaLoaderF16>(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_q5_0(const unsigned char* __restrict__ weight,
                                          const float* __restrict__ x,
                                          const float* __restrict__ bias,
                                          float* __restrict__ y,
                                          unsigned m,
                                          unsigned n,
                                          unsigned k) {
    gemm_wmma_wide_impl<WmmaLoaderQ5_0>(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_q8_0(const unsigned char* __restrict__ weight,
                                          const float* __restrict__ x,
                                          const float* __restrict__ bias,
                                          float* __restrict__ y,
                                          unsigned m,
                                          unsigned n,
                                          unsigned k) {
    gemm_wmma_wide_impl<WmmaLoaderQ8_0>(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_q4_k(const unsigned char* __restrict__ weight,
                                          const float* __restrict__ x,
                                          const float* __restrict__ bias,
                                          float* __restrict__ y,
                                          unsigned m,
                                          unsigned n,
                                          unsigned k) {
    gemm_wmma_q4_k_dbuf_impl(weight, x, bias, y, m, n, k);
}

extern "C" __global__ void gemm_wmma_q6_k(const unsigned char* __restrict__ weight,
                                          const float* __restrict__ x,
                                          const float* __restrict__ bias,
                                          float* __restrict__ y,
                                          unsigned m,
                                          unsigned n,
                                          unsigned k) {
    gemm_wmma_wide_impl<WmmaLoaderQ6_K>(weight, x, bias, y, m, n, k);
}

struct XRegsFp8K64 {
    float4 v[4];
};

__device__ __forceinline__ XRegsFp8K64 scoria_fetch_x_fp8_k64(const float* __restrict__ x,
                                                               unsigned m0,
                                                               unsigned m,
                                                               unsigned k,
                                                               unsigned k0,
                                                               unsigned rx,
                                                               unsigned cx) {
    XRegsFp8K64 r;
    unsigned gm = m0 + rx;
    if (gm < m) {
        const float4* xp = (const float4*)(x + (size_t)gm * k + k0 + cx);
        r.v[0] = xp[0];
        r.v[1] = xp[1];
        r.v[2] = xp[2];
        r.v[3] = xp[3];
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) r.v[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return r;
}

__device__ __forceinline__ void scoria_store_x_fp8_k64(const XRegsFp8K64& r,
                                                       unsigned rx,
                                                       unsigned cx,
                                                       unsigned tid,
                                                       unsigned char s_x[][72],
                                                       float s_sx[]) {
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        local_max = fmaxf(
            local_max,
            fmaxf(
                fmaxf(fabsf(r.v[i].x), fabsf(r.v[i].y)),
                fmaxf(fabsf(r.v[i].z), fabsf(r.v[i].w))));
    }
    float amax = scoria_quad_max(local_max);
    float inv_sx = (amax > 0.0f) ? (440.0f / amax) : 0.0f;
    float sx = (amax > 0.0f) ? (amax * (1.0f / 440.0f)) : 0.0f;
    if ((tid & 3u) == 0u) {
        s_sx[rx] = sx;
    }
    unsigned p0 = scoria_pack_fp8x4(
        r.v[0].x * inv_sx, r.v[0].y * inv_sx, r.v[0].z * inv_sx, r.v[0].w * inv_sx);
    unsigned p1 = scoria_pack_fp8x4(
        r.v[1].x * inv_sx, r.v[1].y * inv_sx, r.v[1].z * inv_sx, r.v[1].w * inv_sx);
    unsigned p2 = scoria_pack_fp8x4(
        r.v[2].x * inv_sx, r.v[2].y * inv_sx, r.v[2].z * inv_sx, r.v[2].w * inv_sx);
    unsigned p3 = scoria_pack_fp8x4(
        r.v[3].x * inv_sx, r.v[3].y * inv_sx, r.v[3].z * inv_sx, r.v[3].w * inv_sx);
    *(uint2*)(&s_x[rx][cx]) = make_uint2(p0, p1);
    *(uint2*)(&s_x[rx][cx + 8u]) = make_uint2(p2, p3);
}

__device__ __forceinline__ void scoria_wmma_fp8_step64x128(const unsigned char s_x[64][72],
                                                           const unsigned char s_w[128][72],
                                                           const float s_sx[64],
                                                           const float s_sw[128],
                                                           unsigned wm,
                                                           unsigned wn,
                                                           unsigned lane,
                                                           unsigned mn,
                                                           unsigned k_off,
                                                           float8_t acc[4]) {
    float8_t t_acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        t_acc[i] = (float8_t){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    #pragma unroll
    for (unsigned kk = 0u; kk < 64u; kk += 16u) {
        int2_t a0 = *(const int2_t*)(&s_x[(wm * 2u + 0u) * 16u + mn][kk + k_off]);
        int2_t a1 = *(const int2_t*)(&s_x[(wm * 2u + 1u) * 16u + mn][kk + k_off]);
        int2_t b0 = *(const int2_t*)(&s_w[(wn * 2u + 0u) * 16u + mn][kk + k_off]);
        int2_t b1 = *(const int2_t*)(&s_w[(wn * 2u + 1u) * 16u + mn][kk + k_off]);
        t_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, t_acc[0]);
        t_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, t_acc[1]);
        t_acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, t_acc[2]);
        t_acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, t_acc[3]);
    }

    float sw0 = s_sw[(wn * 2u + 0u) * 16u + mn];
    float sw1 = s_sw[(wn * 2u + 1u) * 16u + mn];
    unsigned m_half = (lane >> 4) * 8u;
    #pragma unroll
    for (unsigned im = 0u; im < 2u; ++im) {
        unsigned m_base = (wm * 2u + im) * 16u + m_half;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sx = s_sx[m_base + (unsigned)i];
            acc[im * 2u + 0u][i] += t_acc[im * 2u + 0u][i] * (sx * sw0);
            acc[im * 2u + 1u][i] += t_acc[im * 2u + 1u][i] * (sx * sw1);
        }
    }
}

// Double-K (K_step = 64) block-scaled OCP E4M3 FP8 WMMA prefill GEMM for Q4_K weights:
// one barrier per 64 K elements, halving LDS byte width and doubling WMMA tensor rate.
extern "C" __global__ void gemm_wmma_q4_k_fp8(const unsigned char* __restrict__ weight,
                                              const float* __restrict__ x,
                                              const float* __restrict__ bias,
                                              float* __restrict__ y,
                                              unsigned m,
                                              unsigned n,
                                              unsigned k) {
    if (m == 0u || n == 0u || k == 0u) return;
    unsigned tid = threadIdx.x;
    unsigned wave_id = tid >> 5;
    unsigned lane = tid & 31u;
    unsigned wm = wave_id >> 2;
    unsigned wn = wave_id & 3u;
    unsigned m0 = blockIdx.y * 64u;
    unsigned n0 = blockIdx.x * 128u;

    __shared__ alignas(16) unsigned char s_x[2][64][72];
    __shared__ alignas(16) unsigned char s_w[2][128][72];
    __shared__ float s_sx[2][64];
    __shared__ float s_sw[2][128];

    float8_t acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = (float8_t){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    unsigned rx = tid >> 2;
    unsigned cx = (tid & 3u) * 16u;
    unsigned mn = lane & 15u;
    unsigned k_off = (lane >> 4) * 8u;

    {
        XRegsFp8K64 rx_cur = scoria_fetch_x_fp8_k64(x, m0, m, k, 0u, rx, cx);
        scoria_store_x_fp8_k64(rx_cur, rx, cx, tid, s_x[0], s_sx[0]);
    }
    {
        WmmaLoaderQ4_K::Regs rw0 = WmmaLoaderQ4_K::fetch(weight, k, n, n0, 0u, tid);
        WmmaLoaderQ4_K::Regs rw1 = WmmaLoaderQ4_K::fetch(weight, k, n, n0 + 64u, 0u, tid);
        WmmaLoaderQ4_K::store_fp8_k64(rw0, 0u, tid, s_w[0], s_sw[0]);
        WmmaLoaderQ4_K::store_fp8_k64(rw1, 0u, tid, s_w[0] + 64, s_sw[0] + 64);
    }
    __syncthreads();

    unsigned buf = 0u;
    for (unsigned k0 = 64u; k0 < k; k0 += 64u) {
        unsigned chunk = (k0 >> 6) & 3u;
        XRegsFp8K64 rx_cur = scoria_fetch_x_fp8_k64(x, m0, m, k, k0, rx, cx);
        WmmaLoaderQ4_K::Regs rw0 = WmmaLoaderQ4_K::fetch(weight, k, n, n0, k0, tid);
        WmmaLoaderQ4_K::Regs rw1 = WmmaLoaderQ4_K::fetch(weight, k, n, n0 + 64u, k0, tid);

        scoria_wmma_fp8_step64x128(
            s_x[buf], s_w[buf], s_sx[buf], s_sw[buf], wm, wn, lane, mn, k_off, acc);

        unsigned next_buf = buf ^ 1u;
        scoria_store_x_fp8_k64(rx_cur, rx, cx, tid, s_x[next_buf], s_sx[next_buf]);
        WmmaLoaderQ4_K::store_fp8_k64(rw0, chunk, tid, s_w[next_buf], s_sw[next_buf]);
        WmmaLoaderQ4_K::store_fp8_k64(rw1, chunk, tid, s_w[next_buf] + 64, s_sw[next_buf] + 64);
        __syncthreads();
        buf = next_buf;
    }

    scoria_wmma_fp8_step64x128(
        s_x[buf], s_w[buf], s_sx[buf], s_sw[buf], wm, wn, lane, mn, k_off, acc);

    #pragma unroll
    for (unsigned im = 0u; im < 2u; ++im) {
        #pragma unroll
        for (unsigned in = 0u; in < 2u; ++in) {
            float8_t c = acc[im * 2u + in];
            unsigned out_n = n0 + (wn * 2u + in) * 16u + mn;
            if (out_n < n) {
                float b_val = bias ? bias[out_n] : 0.0f;
                unsigned m_base = m0 + (wm * 2u + im) * 16u + (lane >> 4) * 8u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned out_m = m_base + (unsigned)i;
                    if (out_m < m) {
                        y[(size_t)out_m * n + out_n] = c[i] + b_val;
                    }
                }
            }
        }
    }
}

// Narrow 32x64 Double-K (K_step = 64) FP8 WMMA Q4_K kernel for small output matrices.
extern "C" __global__ void gemm_wmma_narrow_q4_k_fp8(const unsigned char* __restrict__ weight,
                                                     const float* __restrict__ x,
                                                     const float* __restrict__ bias,
                                                     float* __restrict__ y,
                                                     unsigned m,
                                                     unsigned n,
                                                     unsigned k) {
    if (m == 0u || n == 0u || k == 0u) return;
    unsigned tid = threadIdx.x;
    unsigned wave_id = tid >> 5;
    unsigned lane = tid & 31u;
    unsigned wm = wave_id >> 2;
    unsigned wn = wave_id & 3u;
    unsigned m0 = blockIdx.y * 32u;
    unsigned n0 = blockIdx.x * 64u;

    __shared__ alignas(16) unsigned char s_x[32][72];
    __shared__ alignas(16) unsigned char s_w[64][72];
    __shared__ float s_sx[32];
    __shared__ float s_sw[64];

    float8_t acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    unsigned rx = tid >> 2;
    unsigned cx = (tid & 3u) * 16u;
    unsigned mn = lane & 15u;
    unsigned k_off = (lane >> 4) * 8u;

    for (unsigned k0 = 0u; k0 < k; k0 += 64u) {
        if (tid < 128u) {
            XRegsFp8K64 rx_cur = scoria_fetch_x_fp8_k64(x, m0, m, k, k0, rx, cx);
            scoria_store_x_fp8_k64(rx_cur, rx, cx, tid, s_x, s_sx);
        }
        WmmaLoaderQ4_K::Regs rw = WmmaLoaderQ4_K::fetch(weight, k, n, n0, k0, tid);
        unsigned chunk = (k0 >> 6) & 3u;
        WmmaLoaderQ4_K::store_fp8_k64(rw, chunk, tid, s_w, s_sw);
        __syncthreads();

        float8_t t_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned kk = 0u; kk < 64u; kk += 16u) {
            int2_t a_frag = *(const int2_t*)(&s_x[wm * 16u + mn][kk + k_off]);
            int2_t b_frag = *(const int2_t*)(&s_w[wn * 16u + mn][kk + k_off]);
            t_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_frag, b_frag, t_acc);
        }
        float sw = s_sw[wn * 16u + mn];
        unsigned m_base_local = wm * 16u + (lane >> 4) * 8u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sx = s_sx[m_base_local + (unsigned)i];
            acc[i] += t_acc[i] * (sx * sw);
        }
        __syncthreads();
    }

    unsigned out_n = n0 + wn * 16u + mn;
    if (out_n < n) {
        float b_val = bias ? bias[out_n] : 0.0f;
        unsigned m_base = m0 + wm * 16u + (lane >> 4) * 8u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned out_m = m_base + (unsigned)i;
            if (out_m < m) {
                y[(size_t)out_m * n + out_n] = acc[i] + b_val;
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------
// Single-launch indirect Mixture-of-Experts (NVFP4).
//
// The host MoE routes a token and then runs 16 expert GEMVs; the chunked prefill either
// reads every expert on the host (~224 MB per visit at chunk 32) or dispatches ~100 tiny
// launches per visit. Both are dominated by dispatch and dequantisation, not by the
// multiply. The device form is: route on the card, bucket the (position, expert)
// assignments by expert, then one launch per expert *matrix* with `grid.z` naming the
// expert and `grid.y` tiling `mt` positions that share it -- so the weights are decoded once
// per tile rather than once per position, and the MoE is four launches and one sync at any
// chunk size.
// ---------------------------------------------------------------------------------------

// E4M3 (bias 7) as f32 with no transcendental: a normal value's exponent and mantissa are
// already in place at `(x + 960) << 20`, a subnormal is `mant * 2^-9`, and the checkpoint's
// scales carry an extra factor of 0.5 (matching `scoria_ue4m3`).
__device__ __forceinline__ float scoria_ue4m3_bits(unsigned x) {
    if (x == 0x7Fu) return 0.0f;  // E4M3 NaN encodes a zero scale here, as on the host
    float normal = __uint_as_float((x + 960u) << 20) * 0.5f;
    float subnormal = (float)(x & 7u) * 0.0009765625f;  // 2^-10
    return (x >> 3) ? normal : subnormal;
}

// `softcap(gate) * sigmoid(gate) * softcap(up)`, exactly `inkling2_moe::swiglu_softcapped`.
__device__ __forceinline__ float scoria_swiglu(float g, float u, float gate_cap, float up_cap) {
    float gc = tanhf(g / gate_cap) * gate_cap;
    float uc = tanhf(u / up_cap) * up_cap;
    return gc * (1.0f / (1.0f + expf(-g))) * uc;
}

// Router: one block per position, one thread per expert. Sigmoid (or softmax) scores, the
// noaux-tc bias added for *selection* only, weights from the raw scores, renormalised and
// scaled -- the device transcription of `Moe::route_pure`.
extern "C" __global__ void inkling2_router_topk_f32(const float* __restrict__ router_w,
                                                    const float* __restrict__ score_bias,
                                                    const float* __restrict__ x,
                                                    unsigned* __restrict__ ids,
                                                    float* __restrict__ weights,
                                                    unsigned n_experts,
                                                    unsigned n_embd,
                                                    unsigned top_k,
                                                    float scale,
                                                    unsigned softmax_mode) {
    extern __shared__ float s_scores[];
    unsigned p = blockIdx.y;
    unsigned e = threadIdx.x;
    const float* x_row = x + (size_t)p * n_embd;
    if (e < n_experts) {
        const float* w_row = router_w + (size_t)e * n_embd;
        float acc = 0.0f;
        for (unsigned i = 0; i < n_embd; i += 4u) {
            float4 wv = *(const float4*)(w_row + i);
            float4 xv = *(const float4*)(x_row + i);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        s_scores[e] = softmax_mode ? acc : (1.0f / (1.0f + expf(-acc)));
    }
    __syncthreads();
    if (e != 0) return;

    if (softmax_mode) {
        float mx = -__builtin_huge_valf();
        for (unsigned i = 0; i < n_experts; ++i) mx = fmaxf(mx, s_scores[i]);
        float sum = 0.0f;
        for (unsigned i = 0; i < n_experts; ++i) {
            s_scores[i] = expf(s_scores[i] - mx);
            sum += s_scores[i];
        }
        float inv = 1.0f / sum;
        for (unsigned i = 0; i < n_experts; ++i) s_scores[i] *= inv;
    }

    // Stable selection: score+bias descending, ties to the lower index.
    unsigned used[4] = {0u, 0u, 0u, 0u};
    unsigned* out_ids = ids + (size_t)p * top_k;
    float* out_w = weights + (size_t)p * top_k;
    float picked_sum = 1e-20f;
    for (unsigned slot = 0; slot < top_k; ++slot) {
        int best = -1;
        float best_v = 0.0f;
        for (unsigned c = 0; c < n_experts; ++c) {
            if (used[c >> 5] & (1u << (c & 31u))) continue;
            float v = s_scores[c] + score_bias[c];
            if (best < 0 || v > best_v) {
                best = (int)c;
                best_v = v;
            }
        }
        used[(unsigned)best >> 5] |= 1u << ((unsigned)best & 31u);
        out_ids[slot] = (unsigned)best;
        out_w[slot] = s_scores[best];
        picked_sum += s_scores[best];
    }
    float norm = scale / picked_sum;
    for (unsigned slot = 0; slot < top_k; ++slot) out_w[slot] *= norm;
}

// Bucket the routed assignments by expert so one launch can serve all of them.
//   count[e]             := how many positions chose expert e
//   assign_pos[e*m + j]  := the j-th position that chose e
//   assign_wt[e*m + j]   := that position's weight for e
//   assign_of[p*top_k+s] := the assignment index of slot s of position p, so the reduce can
//                           accumulate in slot order and stay deterministic.
extern "C" __global__ void inkling2_moe_bucket_u32(const unsigned* __restrict__ ids,
                                                   const float* __restrict__ weights,
                                                   unsigned* __restrict__ count,
                                                   unsigned* __restrict__ assign_pos,
                                                   float* __restrict__ assign_wt,
                                                   unsigned* __restrict__ assign_of,
                                                   unsigned m,
                                                   unsigned n_experts,
                                                   unsigned top_k) {
    unsigned total = m * top_k;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += gridDim.x * blockDim.x) {
        unsigned p = i / top_k;
        unsigned e = ids[i];
        unsigned slot = atomicAdd(count + e, 1u);
        unsigned a = e * m + slot;
        assign_pos[a] = p;
        assign_wt[a] = weights[i];
        assign_of[i] = a;
    }
}

// `act[a] = swiglu(outer[e]*gate_row, outer[e]*up_row)` for assignment `a = e*m + j`.
// grid = [ceil(ff/rpw), ceil(m/mt), n_experts]; one wave owns one latent and decodes its two
// rows of the expert once, dotting them against up to `mt` positions of the same expert.
// `ids == nullptr` selects the bucketed form (grid.z names an expert and `grid.y` tiles the
// positions that chose it); `ids != nullptr` selects the direct form (grid.z names a routed
// slot, `grid.y` names the position, one position per launch block). Decode has one position
// and exactly `top_k` experts, so the direct form launches `top_k` expert slices per matrix
// instead of one per expert in the vocabulary -- at 128 experts and top-8 that is 16x fewer
// workgroups, and the empty ones were most of decode's MoE time.
extern "C" __global__ void moe_gate_up_nvfp4(const unsigned char* __restrict__ weight,
                                             const float* __restrict__ x,
                                             const unsigned* __restrict__ count,
                                             const unsigned* __restrict__ assign_pos,
                                             const float* __restrict__ outer,
                                             float* __restrict__ act,
                                             unsigned m,
                                             unsigned ff,
                                             unsigned k,
                                             unsigned mt,
                                             float gate_cap,
                                             float up_cap,
                                             const unsigned* __restrict__ ids,
                                             unsigned top_k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    if (row >= ff || k < 64u) return;

    bool direct = ids != nullptr;
    unsigned expert;
    unsigned act0;   // first act/down slot this block fills
    unsigned j0;     // first within-expert bucket entry (bucketed mode only)
    unsigned n_pos;
    if (direct) {
        unsigned p = blockIdx.y;
        if (p >= m || blockIdx.z >= top_k) return;
        expert = ids[(size_t)p * top_k + blockIdx.z];
        act0 = (unsigned)((size_t)p * top_k + blockIdx.z);
        j0 = 0u;
        n_pos = 1u;
    } else {
        if (mt == 0u || mt > 8u) return;
        expert = blockIdx.z;
        unsigned have = count[expert];
        j0 = blockIdx.y * mt;
        if (j0 >= have) return;
        n_pos = min(mt, have - j0);
        act0 = (unsigned)((size_t)expert * m + j0);
    }

    const unsigned char* e_base = weight + (size_t)expert * (size_t)(2u * ff) * (k >> 6) * 36u;
    const unsigned char* g_row = e_base + (size_t)row * (k >> 6) * 36u;
    const unsigned char* u_row = g_row + (size_t)ff * (k >> 6) * 36u;

    float gacc[8];
    float uacc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        gacc[t] = 0.0f;
        uacc[t] = 0.0f;
    }
    unsigned e2m1_lut = __float_as_uint(scoria_e2m1(lane & 15u));
    unsigned nsub = k >> 4;
    for (unsigned s0 = 0u; s0 < nsub; s0 += SCORIA_WAVE_SIZE) {
        unsigned sb = s0 + lane;
        bool active = sb < nsub;
        unsigned sidx = active ? sb : 0u;
        unsigned blk_i = sidx >> 2;
        unsigned sub = sidx & 3u;
        const unsigned char* gb = g_row + (size_t)blk_i * 36u;
        const unsigned char* ub = u_row + (size_t)blk_i * 36u;
        // A lane past the last sub-block must contribute exactly zero. Zeroing the
        // accumulators after the fact is wrong: `k = 2304` is 144 sub-blocks over 32 lanes,
        // so the final iteration is partial and clearing there would discard the earlier
        // iterations' sums. Masking the scale keeps every lane in the same instruction
        // stream and adds nothing.
        float gd = active ? scoria_ue4m3_bits(gb[sub]) : 0.0f;
        float ud = active ? scoria_ue4m3_bits(ub[sub]) : 0.0f;
        const unsigned char* gq = gb + 4u + sub * 8u;
        const unsigned char* uq = ub + 4u + sub * 8u;
        unsigned elem = sidx << 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned gbyte = gq[j];
            unsigned ubyte = uq[j];
            float g0 = __uint_as_float(scoria_lut16(e2m1_lut, gbyte & 0x0Fu));
            float g1 = __uint_as_float(scoria_lut16(e2m1_lut, gbyte >> 4));
            float u0 = __uint_as_float(scoria_lut16(e2m1_lut, ubyte & 0x0Fu));
            float u1 = __uint_as_float(scoria_lut16(e2m1_lut, ubyte >> 4));
            for (unsigned t = 0; t < n_pos; ++t) {
                unsigned p = direct ? (blockIdx.y)
                                    : assign_pos[(size_t)expert * m + j0 + t];
                const float* xp = x + (size_t)p * k + elem;
                gacc[t] += g0 * gd * xp[j];
                gacc[t] += g1 * gd * xp[j + 8];
                uacc[t] += u0 * ud * xp[j];
                uacc[t] += u1 * ud * xp[j + 8];
            }
        }
    }

    float sum_g[8];
    float sum_u[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        sum_g[t] = scoria_wave_sum(gacc[t]);
        sum_u[t] = scoria_wave_sum(uacc[t]);
    }
    if (lane == 0) {
        float scale = outer[expert];
        for (unsigned t = 0; t < n_pos; ++t) {
            unsigned a = act0 + t;
            act[(size_t)a * ff + row] =
                scoria_swiglu(sum_g[t] * scale, sum_u[t] * scale, gate_cap, up_cap);
        }
    }
}

// `down[a] = outer[e] * (W_down[e] row . act[a])`.
extern "C" __global__ void moe_down_nvfp4(const unsigned char* __restrict__ weight,
                                          const float* __restrict__ act,
                                          const unsigned* __restrict__ count,
                                          const float* __restrict__ outer,
                                          float* __restrict__ down,
                                          unsigned m,
                                          unsigned n_out,
                                          unsigned k,
                                          unsigned mt,
                                          const unsigned* __restrict__ ids,
                                          unsigned top_k) {
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    if (row >= n_out || k < 64u) return;

    bool direct = ids != nullptr;
    unsigned expert;
    unsigned act0;
    unsigned j0;
    unsigned n_pos;
    if (direct) {
        unsigned p = blockIdx.y;
        if (p >= m || blockIdx.z >= top_k) return;
        expert = ids[(size_t)p * top_k + blockIdx.z];
        act0 = (unsigned)((size_t)p * top_k + blockIdx.z);
        j0 = 0u;
        n_pos = 1u;
    } else {
        if (mt == 0u || mt > 8u) return;
        expert = blockIdx.z;
        unsigned have = count[expert];
        j0 = blockIdx.y * mt;
        if (j0 >= have) return;
        n_pos = min(mt, have - j0);
        act0 = (unsigned)((size_t)expert * m + j0);
    }

    const unsigned char* e_base = weight + (size_t)expert * (size_t)n_out * (k >> 6) * 36u;
    const unsigned char* w_row = e_base + (size_t)row * (k >> 6) * 36u;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    unsigned e2m1_lut = __float_as_uint(scoria_e2m1(lane & 15u));
    unsigned nsub = k >> 4;
    for (unsigned s0 = 0u; s0 < nsub; s0 += SCORIA_WAVE_SIZE) {
        unsigned sb = s0 + lane;
        bool active = sb < nsub;
        unsigned sidx = active ? sb : 0u;
        unsigned blk_i = sidx >> 2;
        unsigned sub = sidx & 3u;
        const unsigned char* wb = w_row + (size_t)blk_i * 36u;
        float wd = active ? scoria_ue4m3_bits(wb[sub]) : 0.0f;
        const unsigned char* wq = wb + 4u + sub * 8u;
        unsigned elem = sidx << 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned byte = wq[j];
            float w0 = __uint_as_float(scoria_lut16(e2m1_lut, byte & 0x0Fu));
            float w1 = __uint_as_float(scoria_lut16(e2m1_lut, byte >> 4));
            for (unsigned t = 0; t < n_pos; ++t) {
                unsigned a = act0 + t;
                const float* ap = act + (size_t)a * k + elem;
                acc[t] += w0 * wd * ap[j];
                acc[t] += w1 * wd * ap[j + 8];
            }
        }
    }
    float scale = outer[expert];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        float sum = scoria_wave_sum(acc[t]);
        if (lane == 0 && t < n_pos) {
            down[(size_t)(act0 + (unsigned)t) * n_out + row] = sum * scale;
        }
    }
}

// `out[p] = sum_slot w[p][slot] * down[assign_of[p][slot]]`, accumulated in slot order so
// the reduction order matches the host's.
// `assign_of == nullptr` means the direct layout, where slot `s` of position `p` is
// assignment `p * top_k + s`.
extern "C" __global__ void inkling2_moe_reduce_f32(const float* __restrict__ down,
                                                   const float* __restrict__ weights,
                                                   const unsigned* __restrict__ assign_of,
                                                   float* __restrict__ out,
                                                   unsigned m,
                                                   unsigned n_embd,
                                                   unsigned top_k) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned p = blockIdx.y;
    if (i >= n_embd || p >= m) return;
    float acc = 0.0f;
    for (unsigned slot = 0; slot < top_k; ++slot) {
        unsigned idx = (unsigned)((size_t)p * top_k + slot);
        unsigned a = assign_of ? assign_of[idx] : idx;
        acc += weights[idx] * down[(size_t)a * n_embd + i];
    }
    out[(size_t)p * n_embd + i] = acc;
}

// `Inkling2LoopMessageGate`: `(1 - tanh(forget(z))) * hidden + tanh(gain(z)) * message`
// with `z = down([rmsnorm(hidden); rmsnorm(message)])`.
//
// Every loop pass after the first applies four of these per loop layer -- 72 per token in
// this checkpoint -- and each was ~0.47 ms of scalar host arithmetic (rmsnorm of two 2304
// vectors, a 64 x 4608 projection and two 2304 x 64 projections). One workgroup of 256
// threads does the whole gate: two block reductions for the RMS scales, one thread per
// latent for `z`, then one thread per output element for the forget/gain mix.
//
// `rank` must be <= 128 (the shared `z` array); the caller checks.
extern "C" __global__ void inkling2_msg_gate_f32(const float* __restrict__ down,
                                                  const float* __restrict__ forget,
                                                  const float* __restrict__ gain,
                                                  const float* __restrict__ hidden,
                                                  const float* __restrict__ message,
                                                  float* __restrict__ out,
                                                  unsigned n_embd,
                                                  unsigned rank,
                                                  float eps,
                                                  unsigned m) {
    // One position per block: `blockIdx.y` selects the (hidden, message, out) triple, so a
    // chunk applies every position's gate in one launch instead of one launch per position.
    unsigned p = blockIdx.y;
    if (p >= m) return;
    hidden += (size_t)p * n_embd;
    message += (size_t)p * n_embd;
    out += (size_t)p * n_embd;
    __shared__ float s_z[128];
    __shared__ float s_h[256];
    __shared__ float s_m[256];
    unsigned tid = threadIdx.x;
    unsigned nthr = blockDim.x;

    float ss_h = 0.0f;
    float ss_m = 0.0f;
    for (unsigned i = tid; i < n_embd; i += nthr) {
        float v = hidden[i];
        float w = message[i];
        ss_h += v * v;
        ss_m += w * w;
    }
    s_h[tid] = ss_h;
    s_m[tid] = ss_m;
    __syncthreads();
    for (unsigned stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_h[tid] += s_h[tid + stride];
            s_m[tid] += s_m[tid + stride];
        }
        __syncthreads();
    }
    float inv_h = rsqrtf(s_h[0] / (float)n_embd + eps);
    float inv_m = rsqrtf(s_m[0] / (float)n_embd + eps);

    // z = down . [norm(hidden); norm(message)]. One warp per latent with a wave reduction:
    // with one thread per latent, a single block ran `rank` serial 2*n_embd dot products on
    // `rank` lanes, which is a latency-bound 0.1 ms per gate and dominated a device visit.
    unsigned n_warps = nthr / 32u;
    unsigned warp = tid / 32u;
    unsigned lane = tid & 31u;
    for (unsigned r = warp; r < rank; r += n_warps) {
        const float* row = down + (size_t)r * 2u * n_embd;
        float acc = 0.0f;
        for (unsigned i = lane; i < n_embd; i += 32u) {
            acc += row[i] * (hidden[i] * inv_h);
            acc += row[n_embd + i] * (message[i] * inv_m);
        }
        acc = scoria_wave_sum(acc);
        if (lane == 0u) s_z[r] = acc;
    }
    __syncthreads();

    for (unsigned i = tid; i < n_embd; i += nthr) {
        const float* fr = forget + (size_t)i * rank;
        const float* gr = gain + (size_t)i * rank;
        float fz = 0.0f;
        float gz = 0.0f;
        for (unsigned r = 0; r < rank; ++r) {
            fz += fr[r] * s_z[r];
            gz += gr[r] * s_z[r];
        }
        out[i] = (1.0f - tanhf(fz)) * hidden[i] + tanhf(gz) * message[i];
    }
}

// The message gate split in two so its 1.2 MB `down` matrix is read by `rank` CUs instead of
// one. Fused, the latent projection ran as `rank` serial 2*n_embd dots on the lanes of a
// single workgroup; `rank = 64` made that ~75 us per gate, 225 us per visit.
//
// Phase 1: the two RMS norms and `z = down . [norm(hidden); norm(message)]`, one block per
// latent (and per position for a chunk). The norms are recomputed per block on purpose: it
// costs one extra 18 KiB read per block and removes a launch and a device scratch.
extern "C" __global__ void inkling2_msg_gate_z_f32(const float* __restrict__ down,
                                                   const float* __restrict__ hidden,
                                                   const float* __restrict__ message,
                                                   float* __restrict__ z,
                                                   unsigned n_embd,
                                                   unsigned rank,
                                                   float eps,
                                                   unsigned m) {
    unsigned p = blockIdx.y;
    if (p >= m) return;
    unsigned r = blockIdx.x;
    if (r >= rank) return;
    hidden += (size_t)p * n_embd;
    message += (size_t)p * n_embd;
    z += (size_t)p * rank;

    __shared__ float s_h[128];
    __shared__ float s_m[128];
    __shared__ float s_a[128];
    unsigned tid = threadIdx.x;
    unsigned nthr = blockDim.x;

    float ss_h = 0.0f;
    float ss_m = 0.0f;
    for (unsigned i = tid; i < n_embd; i += nthr) {
        float v = hidden[i];
        float w = message[i];
        ss_h += v * v;
        ss_m += w * w;
    }
    s_h[tid] = ss_h;
    s_m[tid] = ss_m;
    __syncthreads();
    for (unsigned stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_h[tid] += s_h[tid + stride];
            s_m[tid] += s_m[tid + stride];
        }
        __syncthreads();
    }
    float inv_h = rsqrtf(s_h[0] / (float)n_embd + eps);
    float inv_m = rsqrtf(s_m[0] / (float)n_embd + eps);

    const float* row = down + (size_t)r * 2u * n_embd;
    float acc = 0.0f;
    for (unsigned i = tid; i < n_embd; i += nthr) {
        acc += row[i] * (hidden[i] * inv_h);
        acc += row[n_embd + i] * (message[i] * inv_m);
    }
    s_a[tid] = acc;
    __syncthreads();
    for (unsigned stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) s_a[tid] += s_a[tid + stride];
        __syncthreads();
    }
    if (tid == 0u) z[r] = s_a[0];
}

// The same two phases with one launch per group of slots: `slot = grid.y` and the slot's
// `down`/`forget`/`gain` come from a device array of pointers. The four loop message gates
// were eight launches per loop visit; this makes it four (three streams, then the MoE's).
extern "C" __global__ void inkling2_msg_gate_z4_f32(
    const unsigned long long* __restrict__ down_ptrs,
    const float* __restrict__ hidden,
    const float* __restrict__ message,
    float* __restrict__ z,
    unsigned n_embd,
    unsigned rank,
    float eps,
    unsigned n_slots) {
    unsigned slot = blockIdx.y;
    if (slot >= n_slots) return;
    unsigned r = blockIdx.x;
    if (r >= rank) return;
    const float* down = (const float*)down_ptrs[slot];
    hidden += (size_t)slot * n_embd;
    message += (size_t)slot * n_embd;
    z += (size_t)slot * rank;

    __shared__ float s_h[128];
    __shared__ float s_m[128];
    __shared__ float s_a[128];
    unsigned tid = threadIdx.x;
    unsigned nthr = blockDim.x;

    float ss_h = 0.0f;
    float ss_m = 0.0f;
    for (unsigned i = tid; i < n_embd; i += nthr) {
        float v = hidden[i];
        float w = message[i];
        ss_h += v * v;
        ss_m += w * w;
    }
    s_h[tid] = ss_h;
    s_m[tid] = ss_m;
    __syncthreads();
    for (unsigned stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_h[tid] += s_h[tid + stride];
            s_m[tid] += s_m[tid + stride];
        }
        __syncthreads();
    }
    float inv_h = rsqrtf(s_h[0] / (float)n_embd + eps);
    float inv_m = rsqrtf(s_m[0] / (float)n_embd + eps);

    const float* row = down + (size_t)r * 2u * n_embd;
    float acc = 0.0f;
    for (unsigned i = tid; i < n_embd; i += nthr) {
        acc += row[i] * (hidden[i] * inv_h);
        acc += row[n_embd + i] * (message[i] * inv_m);
    }
    s_a[tid] = acc;
    __syncthreads();
    for (unsigned stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) s_a[tid] += s_a[tid + stride];
        __syncthreads();
    }
    if (tid == 0u) z[r] = s_a[0];
}

extern "C" __global__ void inkling2_msg_gate_apply4_f32(
    const unsigned long long* __restrict__ forget_ptrs,
    const unsigned long long* __restrict__ gain_ptrs,
    const float* __restrict__ z,
    const float* __restrict__ hidden,
    const float* __restrict__ message,
    float* __restrict__ out,
    unsigned n_embd,
    unsigned rank,
    unsigned n_slots) {
    unsigned slot = blockIdx.y;
    if (slot >= n_slots) return;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float* forget = (const float*)forget_ptrs[slot];
    const float* gain = (const float*)gain_ptrs[slot];
    const float* zs = z + (size_t)slot * rank;
    hidden += (size_t)slot * n_embd;
    message += (size_t)slot * n_embd;
    out += (size_t)slot * n_embd;
    const float* fr = forget + (size_t)i * rank;
    const float* gr = gain + (size_t)i * rank;
    float fz = 0.0f;
    float gz = 0.0f;
    for (unsigned r = 0; r < rank; ++r) {
        fz += fr[r] * zs[r];
        gz += gr[r] * zs[r];
    }
    out[i] = (1.0f - tanhf(fz)) * hidden[i] + tanhf(gz) * message[i];
}

// Phase 2: `out = (1 - tanh(forget . z)) * hidden + tanh(gain . z) * message`.
extern "C" __global__ void inkling2_msg_gate_apply_f32(const float* __restrict__ forget,
                                                       const float* __restrict__ gain,
                                                       const float* __restrict__ z,
                                                       const float* __restrict__ hidden,
                                                       const float* __restrict__ message,
                                                       float* __restrict__ out,
                                                       unsigned n_embd,
                                                       unsigned rank,
                                                       unsigned m) {
    unsigned p = blockIdx.y;
    if (p >= m) return;
    hidden += (size_t)p * n_embd;
    message += (size_t)p * n_embd;
    out += (size_t)p * n_embd;
    z += (size_t)p * rank;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float* fr = forget + (size_t)i * rank;
    const float* gr = gain + (size_t)i * rank;
    float fz = 0.0f;
    float gz = 0.0f;
    for (unsigned r = 0; r < rank; ++r) {
        fz += fr[r] * z[r];
        gz += gr[r] * z[r];
    }
    out[i] = (1.0f - tanhf(fz)) * hidden[i] + tanhf(gz) * message[i];
}

// ---------------------------------------------------------------------------------------
// Device attention half for `inkling2_loop`: everything between the projections and `W_o`,
// so a visit keeps q/k/v, the KV ring and the convolutions on the card instead of copying
// them to the host and running 24 heads of scalar dot products there.
// ---------------------------------------------------------------------------------------

// `scaled_l2_clip(x * scale, threshold) * tau`: the per-head Q preparation, fused. One wave
// per head, four elements per lane, matching `inkling2_attn::scaled_l2_clip` then the
// log-scale multiply.
extern "C" __global__ void inkling2_q_prep_f32(float* __restrict__ q,
                                               const float* __restrict__ scale,
                                               unsigned n_heads,
                                               unsigned head_dim,
                                               float threshold,
                                               float tau) {
    unsigned h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned lane = threadIdx.x;
    float* vec = q + (size_t)h * head_dim;
    const float* sc = scale ? scale + (size_t)h * head_dim : nullptr;
    float local[4];
    float ss = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        float v = (d < head_dim) ? vec[d] : 0.0f;
        if (d < head_dim && sc != nullptr) v *= sc[d];
        local[e] = v;
        ss += v * v;
    }
    float norm = sqrtf(scoria_wave_sum(ss));
    float factor = fminf(threshold / (norm + 1e-6f), 1.0f) * tau;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) vec[d] = local[e] * factor;
    }
}

// The **dynamic** 4-tap causal convolution: static taps plus per-KV-head taps projected from
// the same input, scaled by `1/sqrt(2*kernel+1)` = 1/3. Mirrors
// `inkling2_attn::short_conv1d_4tap_dynamic`, including the tap order (tap 0 multiplies the
// oldest input).
extern "C" __global__ void inkling2_conv4_dyn_f32(float* __restrict__ x,
                                                 const float* __restrict__ static_w,
                                                 const float* __restrict__ dyn,
                                                 float* __restrict__ cache,
                                                 unsigned channels,
                                                 unsigned head_dim) {
    unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float current = x[c];
    float lag1 = cache[c];
    float lag2 = cache[channels + c];
    float lag3 = cache[2u * channels + c];
    const float* s = static_w + (size_t)c * 4u;
    const float* d = dyn + (size_t)(c / head_dim) * 4u;
    float acc = (s[0] + d[0]) * lag3 + (s[1] + d[1]) * lag2 + (s[2] + d[2]) * lag1 +
                (s[3] + d[3]) * current;
    cache[2u * channels + c] = lag2;
    cache[channels + c] = lag1;
    cache[c] = current;
    x[c] = (acc + current) * 0.3333333333333333f;
}

// Relative-position bias for one query position against the `n_k` visible keys starting at
// absolute key index `first`:
//   bias[h][i] = rel_states[h] . bank[.., dist] with dist = pos - (first + i),
// and zero outside `[0, rel_extent)`. This is `inkling2_attn::relative_bias` transcribed:
// the bank is the GGUF tensor as stored, so entry (r, distance) is `distance * d_rel + r`.
// The query position is read from device memory (`pos_in` holds the 0-based key index), so a
// captured graph replays the same launch with a new position instead of needing the host to
// rewrite a scalar argument.
extern "C" __global__ void inkling2_rel_bias_f32(const float* __restrict__ rel_states,
                                                 const float* __restrict__ proj,
                                                 float* __restrict__ bias,
                                                 unsigned n_heads,
                                                 unsigned d_rel,
                                                 unsigned rel_extent,
                                                 const unsigned* __restrict__ pos_in,
                                                 unsigned capacity,
                                                 unsigned window,
                                                 unsigned nk_stride) {
    unsigned h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned pos = *pos_in;
    // `window == 0 && capacity == 0` means unbounded history.
    unsigned span = window ? window : (capacity ? capacity : 0xFFFFFFFFu);
    unsigned first = (pos + 1 > span) ? (pos + 1 - span) : 0u;
    unsigned n_k = pos + 1 - first;
    if (n_k > nk_stride) n_k = nk_stride;
    const float* rs = rel_states + (size_t)h * d_rel;
    float* row = bias + (size_t)h * nk_stride;
    for (unsigned i = threadIdx.x; i < n_k; i += blockDim.x) {
        unsigned t = first + i;
        if (t > pos) {
            row[i] = 0.0f;
            continue;
        }
        unsigned dist = pos - t;
        if (dist >= rel_extent) {
            row[i] = 0.0f;
            continue;
        }
        const float* bank = proj + (size_t)dist * d_rel;
        float acc = 0.0f;
        for (unsigned r = 0; r < d_rel; ++r) acc += rs[r] * bank[r];
        row[i] = acc;
    }
}

// Decode attention over a **ring** KV cache: `slot = capacity ? t % capacity : t`, so a
// windowed visit stores only its window and a full-history visit keeps everything. The
// visible set is `[first, pos]` intersected with `pos - t < window`, and the bias row is
// indexed by the offset within that set, exactly like `decode_head_in_cache`.
extern "C" __global__ void inkling2_attn_decode_ring_f32(const float* __restrict__ q,
                                                         const float* __restrict__ k_cache,
                                                         const float* __restrict__ v_cache,
                                                         const float* __restrict__ bias,
                                                         const float* __restrict__ sink,
                                                         float* __restrict__ out,
                                                         const unsigned* __restrict__ pos_in,
                                                         unsigned n_heads,
                                                         unsigned n_kv_heads,
                                                         unsigned head_dim,
                                                         unsigned window,
                                                         unsigned capacity,
                                                         unsigned nk_stride) {
    unsigned q_head = blockIdx.x;
    if (q_head >= n_heads) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;
    unsigned pos = *pos_in;
    // `window == 0 && capacity == 0` means unbounded history (`span` is then effectively
    // infinite); with a ring it is the ring's width.
    unsigned span = window ? window : (capacity ? capacity : 0xFFFFFFFFu);
    unsigned first = (pos + 1 > span) ? (pos + 1 - span) : 0u;
    unsigned n_k = pos + 1 - first;
    if (n_k > nk_stride) n_k = nk_stride;

    unsigned kv_group = n_heads / n_kv_heads;
    unsigned kv_head = q_head / kv_group;
    float scale = rsqrtf((float)head_dim);

    float q_r[4];
    float acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        q_r[e] = (d < head_dim) ? q[(size_t)q_head * head_dim + d] : 0.0f;
        acc[e] = 0.0f;
    }

    float sink_v = sink[q_head];
    float m_i = sink_v;
    float l_i = 1.0f;
    const float* bias_row = bias + (size_t)q_head * nk_stride;

    for (unsigned t = first; t <= pos; ++t) {
        if (window != 0u && (pos - t) >= window) continue;
        unsigned slot = capacity ? (t % capacity) : t;
        unsigned bi = t - first;
        if (bi >= n_k) break;
        const float* k_ptr = k_cache + ((size_t)slot * n_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) dot += q_r[e] * k_ptr[d];
        }
        float score = scoria_wave_sum(dot) * scale + bias_row[bi];
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        const float* v_ptr = v_cache + ((size_t)slot * n_kv_heads + kv_head) * head_dim;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) acc[e] = acc[e] * alpha + beta * v_ptr[d];
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? 1.0f / l_i : 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) out[(size_t)q_head * head_dim + d] = acc[e] * inv_l;
    }
}

// `attn[i] *= sigmoid(gate[i])`, the output gate, in place.
extern "C" __global__ void inkling2_mul_sigmoid_f32(float* __restrict__ attn,
                                                    const float* __restrict__ gate,
                                                    unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    attn[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

// `scaled_l2_clip(rel * scale, threshold) * tau`: the relative-state preparation. Same shape
// as `inkling2_q_prep_f32` but per head there are `d_rel` values (16 in this checkpoint), not
// `head_dim`, so one lane owns one element and the rest of the wave is idle by construction.
extern "C" __global__ void inkling2_rel_prep_f32(float* __restrict__ rel,
                                                  const float* __restrict__ scale,
                                                  unsigned n_heads,
                                                  unsigned d_rel,
                                                  float threshold,
                                                  float tau) {
    unsigned h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned lane = threadIdx.x;
    float* vec = rel + (size_t)h * d_rel;
    // Every lane must reach the wave reduction: returning early for `lane >= d_rel` leaves
    // the shuffle with inactive participants and the norm comes out wrong (this cost 0.9 in
    // the logits). Out-of-range lanes contribute zero and write nothing.
    bool active = lane < d_rel;
    float v = active ? vec[lane] : 0.0f;
    if (active && scale != nullptr) v *= scale[(size_t)h * d_rel + lane];
    float norm = sqrtf(scoria_wave_sum(v * v));
    float factor = fminf(threshold / (norm + 1e-6f), 1.0f) * tau;
    if (active) vec[lane] = v * factor;
}

// ---------------------------------------------------------------------------------------
// The independent half of a device visit's preparation in one launch: the per-head query
// preparation, the per-head relative-state preparation, and (for full-attention layers) the
// two dynamic 4-tap tap projections. They were four launches and a visit is a dependent chain,
// where a lone launch of this size costs more than the arithmetic it performs.
//
// `blockIdx.x` selects the arm and the head/row; one wave per block.
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ void scoria_scaled_clip_tau(float* vec,
                                                       const float* scale,
                                                       unsigned n,
                                                       float threshold,
                                                       float tau) {
    unsigned lane = threadIdx.x;
    float ss = 0.0f;
    for (unsigned d = lane; d < n; d += SCORIA_WAVE_SIZE) {
        float v = scale ? vec[d] * scale[d] : vec[d];
        ss += v * v;
    }
    float norm = sqrtf(scoria_wave_sum(ss));
    float factor = fminf(threshold / (norm + 1e-6f), 1.0f) * tau;
    for (unsigned d = lane; d < n; d += SCORIA_WAVE_SIZE) {
        float v = scale ? vec[d] * scale[d] : vec[d];
        vec[d] = v * factor;
    }
}

extern "C" __global__ void inkling2_prep_f32(float* __restrict__ q,
                                             const float* __restrict__ q_scale,
                                             float* __restrict__ rel,
                                             const float* __restrict__ rel_scale,
                                             const float* __restrict__ dyn_k_w,
                                             const float* __restrict__ dyn_v_w,
                                             const float* __restrict__ x_streams,
                                             float* __restrict__ dyn_out,
                                             unsigned n_heads,
                                             unsigned d_rel,
                                             float q_clip,
                                             float rel_clip,
                                             unsigned n_embd,
                                             unsigned n_tap,
                                             unsigned head_dim,
                                             const unsigned* __restrict__ pos_in,
                                             float log_alpha,
                                             unsigned log_floor) {
    unsigned b = blockIdx.x;
    unsigned lane = threadIdx.x;
    // The log-scale factor from the device position, so a captured graph replays with the
    // token's own position instead of a host scalar. `log_alpha == 0` is the sliding case,
    // whose factor is exactly 1.
    float tau = 1.0f;
    if (log_alpha != 0.0f) {
        float ratio = (float)(*pos_in + 1u) / (float)(log_floor ? log_floor : 1u);
        tau = 1.0f + log_alpha * logf(fmaxf(ratio, 1.0f));
    }
    if (b < n_heads) {
        scoria_scaled_clip_tau(q + (size_t)b * head_dim, q_scale ? q_scale + (size_t)b * head_dim
                                                                  : nullptr,
                               head_dim, q_clip, tau);
        return;
    }
    b -= n_heads;
    if (b < n_heads) {
        scoria_scaled_clip_tau(rel + (size_t)b * d_rel,
                               rel_scale ? rel_scale + (size_t)b * d_rel : nullptr, d_rel,
                               rel_clip, tau);
        return;
    }
    b -= n_heads;
    if (b >= 2u * n_tap) return;
    unsigned is_v = b >= n_tap;
    unsigned r = b - is_v * n_tap;
    const float* w = is_v ? dyn_v_w : dyn_k_w;
    if (w == nullptr) return;
    const float* x = x_streams + (size_t)(1u + is_v) * n_embd;
    const float* row = w + (size_t)r * n_embd;
    float acc = 0.0f;
    for (unsigned i = lane; i < n_embd; i += SCORIA_WAVE_SIZE) acc += row[i] * x[i];
    acc = scoria_wave_sum(acc);
    if (lane == 0u) dyn_out[r + is_v * n_tap] = acc;
}

// The K and V 4-tap convolutions in one launch: `grid.y` selects the arm, the two ring caches
// are separate buffers so each arm gets its own weight, cache and dynamic-tap pointers.
extern "C" __global__ void inkling2_conv4_kv_f32(float* __restrict__ x,
                                                 const float* __restrict__ static_k,
                                                 const float* __restrict__ static_v,
                                                 const float* __restrict__ dyn_k,
                                                 const float* __restrict__ dyn_v,
                                                 float* __restrict__ cache_k,
                                                 float* __restrict__ cache_v,
                                                 unsigned channels,
                                                 unsigned head_dim,
                                                 unsigned has_dyn) {
    unsigned arm = blockIdx.y;
    unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* vec = x + (size_t)arm * channels;
    const float* s = (arm ? static_v : static_k) + (size_t)c * 4u;
    float* cache = arm ? cache_v : cache_k;
    float current = vec[c];
    float lag1 = cache[c];
    float lag2 = cache[channels + c];
    float lag3 = cache[2u * channels + c];
    float acc;
    float scale;
    if (has_dyn) {
        const float* d = (arm ? dyn_v : dyn_k) + (size_t)(c / head_dim) * 4u;
        acc = (s[0] + d[0]) * lag3 + (s[1] + d[1]) * lag2 + (s[2] + d[2]) * lag1 +
              (s[3] + d[3]) * current;
        // 1/sqrt(2*kernel+1) = 1/3 for the dynamic form.
        scale = 0.3333333333333333f;
    } else {
        acc = s[0] * lag3 + s[1] * lag2 + s[2] * lag1 + s[3] * current;
        scale = 0.447213595499958f;  // 1/sqrt(5)
    }
    cache[2u * channels + c] = lag2;
    cache[channels + c] = lag1;
    cache[c] = current;
    vec[c] = (acc + current) * scale;
}

// The softcapped SwiGLU of an expert batch, one slot per `grid.y`: `out = swiglu(gu * s)` with
// the per-slot scale folded in before the nonlinearity, which is what the host applies
// (`gu.outer[e]` scales both halves, then the caps).
extern "C" __global__ void inkling2_swiglu_capped_f32(const float* __restrict__ gu,
                                                     const float* __restrict__ scale,
                                                     const unsigned* __restrict__ ids,
                                                     float* __restrict__ out,
                                                     unsigned ff,
                                                     unsigned n_slots,
                                                     float gate_cap,
                                                     float up_cap) {
    unsigned s = blockIdx.y;
    if (s >= n_slots) return;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ff) return;
    const float* v = gu + (size_t)s * 2u * ff;
    // With `ids` the scale is the routed expert's own outer scale (the device-routed path);
    // without it the scale is per slot (the host-routed path and the test).
    float sc = scale ? (ids ? scale[ids[s]] : scale[s]) : 1.0f;
    out[(size_t)s * ff + i] = scoria_swiglu(v[i] * sc, v[ff + i] * sc, gate_cap, up_cap);
}

// One GEMV row across the row's quantisation blocks, for the codecs with no fused MoE kernel.
// IQ2_XS / IQ2_S / IQ3_XXS iterate over 32-element *sub-blocks*: at k = 2304 a row is 9 whole
// 256-blocks, so one lane per block leaves 23 of 32 lanes idle (`nb = 9`), while one lane per
// sub-block spreads the row over 72.
// Each arm is the loop body of the corresponding `linear_*` kernel, copied verbatim so the two
// decode identically; `adversarial_moe_expert_gemv_indirect_matches_the_linear_kernels` holds
// that equivalence. `CODEC` is a template parameter so a wrapper kernel contains exactly one
// arm: as a runtime switch the union of seven decoders needed 152 VGPRs, over the 96-VGPR
// decode budget.
template <unsigned CODEC>
__device__ __forceinline__ float scoria_dot_blocks(const unsigned char* w_row,
                                                   const float* x_row,
                                                   unsigned nb,
                                                   unsigned lane) {
    float acc = 0.0f;
    // ---- codec 1: IQ4_NL, 18 B per 32
    if (CODEC == 1u) {
unsigned iq4nl_lut = __float_as_uint(scoria_iq4nl(lane & 15u));

for (unsigned b0 = 0u; b0 < nb; b0 += SCORIA_WAVE_SIZE) {
    bool active = (b0 + lane) < nb;
    unsigned b = active ? (b0 + lane) : 0u;
    const unsigned char* blk = w_row + (size_t)b * 18u;
    float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
    const unsigned char* qs = blk + 2;
    const float* xp = x_row + (size_t)b * 32u;
    float blk_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        unsigned char byte = qs[j];
        float w0 = __uint_as_float(scoria_lut16(iq4nl_lut, (unsigned)(byte & 0x0Fu)));
        float w1 = __uint_as_float(scoria_lut16(iq4nl_lut, (unsigned)(byte >> 4)));
        blk_sum += w0 * xp[j];
        blk_sum += w1 * xp[j + 16];
    }
    if (active) {
        acc += d * blk_sum;
    }
}
    }
    // ---- codec 2: IQ2_XS, 74 B per 256
    if (CODEC == 2u) {
        // One lane per 8-weight group: a u16 code, a u64 grid, a sign byte and eight x values
        // per iteration, which is `gemv_q8_0_f32`'s register shape (26 VGPRs). The sub-block
        // body this replaces needed 98 VGPRs, over the 96-VGPR decode budget, and only two of
        // the wave's 32 lanes were left with work once the row was 9 blocks long.
        unsigned ngroups = nb * 32u;
        for (unsigned g = lane; g < ngroups; g += SCORIA_WAVE_SIZE) {
            unsigned b = g >> 5;
            unsigned r = g & 31u;
            unsigned ib32 = r >> 2;
            unsigned l = r & 3u;
            const unsigned char* blk = w_row + (size_t)b * 74u;
            float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
            unsigned char sc_byte = blk[66u + ib32];
            float scale = (l < 2u) ? d * (0.5f + (float)(sc_byte & 0x0Fu)) * 0.25f
                                   : d * (0.5f + (float)(sc_byte >> 4)) * 0.25f;
            unsigned short code = scoria_read_u16_unaligned(blk + 2u + 2u * r);
            unsigned long long grid = SCORIA_IQ2XS_GRID[code & 511u];
            unsigned signs = (unsigned)SCORIA_KSIGNS_IQ2XS[code >> 9];
            const float* xg = x_row + (size_t)b * 256u + ib32 * 32u + l * 8u;
            float gsum = 0.0f;
            #pragma unroll
            for (unsigned j = 0u; j < 8u; ++j) {
                float w = (float)((unsigned)((grid >> (j * 8u)) & 0xFFull));
                gsum += w * scoria_iq_sign(signs, j) * xg[j];
            }
            acc += scale * gsum;
        }
    }

    // ---- codec 3: IQ2_S, 82 B per 256
    if (CODEC == 3u) {
        // One lane per 8-weight group, the `gemv_q8_0_f32` register shape (see codec 2).
        unsigned ngroups = nb * 32u;
        for (unsigned g = lane; g < ngroups; g += SCORIA_WAVE_SIZE) {
            unsigned b = g >> 5;
            unsigned r = g & 31u;
            unsigned ib32 = r >> 2;
            unsigned l = r & 3u;
            const unsigned char* blk = w_row + (size_t)b * 82u;
            float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
            const unsigned char* qs = blk + 2u;
            unsigned char sc_byte = blk[74u + ib32];
            float scale = (l < 2u) ? d * (0.5f + (float)(sc_byte & 0x0Fu)) * 0.25f
                                   : d * (0.5f + (float)(sc_byte >> 4)) * 0.25f;
            unsigned hi = ((unsigned)(blk[66u + ib32] >> (2u * l)) & 0x03u) << 8;
            unsigned index = (unsigned)qs[4u * ib32 + l] | hi;
            unsigned long long grid = SCORIA_IQ2S_GRID[index];
            unsigned signs = (unsigned)qs[32u + 4u * ib32 + l];
            const float* xg = x_row + (size_t)b * 256u + ib32 * 32u + l * 8u;
            float gsum = 0.0f;
            #pragma unroll
            for (unsigned j = 0u; j < 8u; ++j) {
                float w = (float)((unsigned)((grid >> (j * 8u)) & 0xFFull));
                gsum += w * scoria_iq_sign(signs, j) * xg[j];
            }
            acc += scale * gsum;
        }
    }

    // ---- codec 4: IQ3_XXS, 98 B per 256
    if (CODEC == 4u) {
        // One lane per 8-weight group, the `gemv_q8_0_f32` register shape (see codec 2).
        unsigned ngroups = nb * 32u;
        for (unsigned g = lane; g < ngroups; g += SCORIA_WAVE_SIZE) {
            unsigned b = g >> 5;
            unsigned r = g & 31u;
            unsigned ib32 = r >> 2;
            unsigned l = r & 3u;
            const unsigned char* blk = w_row + (size_t)b * 98u;
            float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
            const unsigned char* qs = blk + 2u;
            unsigned aux = scoria_read_u32_unaligned(blk + 66u + 4u * ib32);
            float scale = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            unsigned signs = (unsigned)SCORIA_KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u];
            unsigned g1 = SCORIA_IQ3XXS_GRID[(unsigned)qs[8u * ib32 + 2u * l]];
            unsigned g2 = SCORIA_IQ3XXS_GRID[(unsigned)qs[8u * ib32 + 2u * l + 1u]];
            const float* xg = x_row + (size_t)b * 256u + ib32 * 32u + l * 8u;
            float gsum = 0.0f;
            #pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) {
                gsum += (float)((g1 >> (j * 8u)) & 0xFFu) * scoria_iq_sign(signs, j) * xg[j];
                gsum += (float)((g2 >> (j * 8u)) & 0xFFu) * scoria_iq_sign(signs, j + 4u) * xg[j + 4u];
            }
            acc += scale * gsum;
        }
    }

    // ---- codec 5: IQ3_S, 110 B per 256
    if (CODEC == 5u) {

for (unsigned b = lane; b < nb; b += SCORIA_WAVE_SIZE) {
    const unsigned char* blk = w_row + (size_t)b * 110u;
    float d = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk));
    const unsigned char* qs = blk + 2u;
    const unsigned char* qh = blk + 66u;
    const unsigned char* signs = blk + 74u;
    const unsigned char* scales = blk + 106u;
    const float* xp = x_row + (size_t)b * 256u;
    float blk_sum = 0.0f;
    for (unsigned pair = 0u; pair < 4u; ++pair) {
        unsigned char sc_byte = scales[pair];
        float db0 = d * (1.0f + 2.0f * (float)(sc_byte & 0x0Fu));
        float db1 = d * (1.0f + 2.0f * (float)(sc_byte >> 4));
        for (unsigned half = 0u; half < 2u; ++half) {
            float db = (half == 0u) ? db0 : db1;
            unsigned qs_base = 16u * pair + 8u * half;
            unsigned sign_base = 8u * pair + 4u * half;
            unsigned char hi = qh[2u * pair + half];
            const float* xh = xp + pair * 64u + half * 32u;
            float half_sum = 0.0f;
            for (unsigned l = 0u; l < 4u; ++l) {
                unsigned bit1 = (hi >> (2u * l)) & 1u;
                unsigned bit2 = (hi >> (2u * l + 1u)) & 1u;
                unsigned i1 = (unsigned)qs[qs_base + 2u * l] | (bit1 << 8);
                unsigned i2 = (unsigned)qs[qs_base + 2u * l + 1u] | (bit2 << 8);
                unsigned g1 = SCORIA_IQ3S_GRID[i1];
                unsigned g2 = SCORIA_IQ3S_GRID[i2];
                unsigned sign = (unsigned)signs[sign_base + l];
                const float* xg = xh + l * 8u;
                #pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) {
                    half_sum += (float)((g1 >> (j * 8u)) & 0xFFu) * scoria_iq_sign(sign, j) * xg[j];
                    half_sum += (float)((g2 >> (j * 8u)) & 0xFFu) * scoria_iq_sign(sign, j + 4u) * xg[j + 4u];
                }
            }
            blk_sum += db * half_sum;
        }
    }
    acc += blk_sum;
}
    }
    // ---- codec 6: Q3_K, 110 B per 256
    if (CODEC == 6u) {
        // One lane per 16-weight group (half x it x which = 16 groups per block), so no single
        // lane walks the whole 256-element block: that shape needed 128 VGPRs, over the
        // 96-VGPR decode budget, because the compiler kept the unrolled block body alive.
        unsigned ngroups = nb * 16u;
        for (unsigned g = lane; g < ngroups; g += SCORIA_WAVE_SIZE) {
            unsigned b = g >> 4;
            unsigned r = g & 15u;
            unsigned half = r >> 3;
            unsigned it = (r >> 1) & 3u;
            unsigned which = r & 1u;
            const unsigned char* blk = w_row + (size_t)b * 110u;
            const unsigned char* hmask = blk;
            const unsigned char* qsrc = blk + 32u;
            float d_all = scoria_f16_bits_to_f32(scoria_read_u16_unaligned(blk + 108u));
            const float* xp = x_row + (size_t)b * 256u;
            unsigned a0 = scoria_read_u32_unaligned(blk + 96u);
            unsigned a1 = scoria_read_u32_unaligned(blk + 100u);
            unsigned tmp = scoria_read_u32_unaligned(blk + 104u);
            const unsigned kmask1 = 0x03030303u;
            const unsigned kmask2 = 0x0f0f0f0fu;
            // Only the scale word this group needs, rather than all four.
            unsigned is = half * 8u + it * 2u + which;
            unsigned kk = is >> 2;
            unsigned word = (kk == 0u) ? ((a0 & kmask2) | ((tmp & kmask1) << 4))
                          : (kk == 1u) ? ((a1 & kmask2) | (((tmp >> 2) & kmask1) << 4))
                          : (kk == 2u) ? (((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4))
                                       : (((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4));
            unsigned sc_raw = (word >> ((is & 3u) * 8u)) & 0xFFu;
            float dl = d_all * ((float)(signed char)sc_raw - 32.0f);
            unsigned shift = it * 2u;
            unsigned m_bit = 1u << it;
            // `which` selects the 16-element half of the 32 weights that `it` covers.
            const float* xg = xp + half * 128u + it * 32u + which * 16u;
            const unsigned char* qg = qsrc + half * 32u + which * 16u;
            const unsigned char* hg = hmask + which * 16u;
            float gsum = 0.0f;
            #pragma unroll
            for (unsigned l = 0u; l < 16u; ++l) {
                int qv = (int)((qg[l] >> shift) & 3u);
                int sub = (hg[l] & m_bit) ? 0 : 4;
                gsum += (float)(qv - sub) * xg[l];
            }
            acc += dl * gsum;
        }
    }

    // ---- codec 7: NVFP4, 36 B per 64
    if (CODEC == 7u) {
unsigned e2m1_lut = __float_as_uint(scoria_e2m1(lane & 15u));

for (unsigned b0 = 0u; b0 < nb; b0 += SCORIA_WAVE_SIZE) {
    bool active = (b0 + lane) < nb;
    unsigned b = active ? (b0 + lane) : 0u;
    const unsigned char* blk = w_row + (size_t)b * 36u;
    const float* xp = x_row + (size_t)b * 64u;
    float blk_acc = 0.0f;
    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float d = scoria_ue4m3((unsigned)blk[s]);
        const unsigned char* qs = blk + 4 + s * 8;
        float sub = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned char byte = qs[j];
            float w0 = __uint_as_float(scoria_lut16(e2m1_lut, (unsigned)(byte & 0x0Fu)));
            float w1 = __uint_as_float(scoria_lut16(e2m1_lut, (unsigned)(byte >> 4)));
            sub += w0 * xp[s * 16 + j];
            sub += w1 * xp[s * 16 + 8 + j];
        }
        blk_acc += d * sub;
    }
    if (active) {
        acc += blk_acc;
    }
}
    }
    return acc;
}

// The body of every indirect-expert wrapper: `grid.y` selects the routed expert
// (`ids[grid.y]`), so the weight pointer is decided on the card and a decode visit needs no
// routing round trip. `apply_outer` folds the expert's per-matrix scale in; `x_stride` is `k`
// when each slot has its own input (the down projection) and 0 when they share one (gate/up).
template <unsigned CODEC>
__device__ __forceinline__ void moe_expert_gemv_body(const unsigned char* __restrict__ weight,
                                                     const unsigned* __restrict__ ids,
                                                     const float* __restrict__ x,
                                                     float* __restrict__ y,
                                                     const float* __restrict__ outer,
                                                     unsigned slab,
                                                     unsigned rows,
                                                     unsigned k,
                                                     unsigned top_k,
                                                     unsigned apply_outer,
                                                     unsigned x_stride,
                                                     unsigned m,
                                                     unsigned x_pos_stride) {
    unsigned pos = blockIdx.y;
    unsigned slot = blockIdx.z;
    if (slot >= top_k || pos >= m) return;
    unsigned wave_id = threadIdx.x / SCORIA_WAVE_SIZE;
    unsigned lane = threadIdx.x & (SCORIA_WAVE_SIZE - 1u);
    unsigned waves_per_wg = blockDim.x / SCORIA_WAVE_SIZE;
    unsigned row = blockIdx.x * waves_per_wg + wave_id;
    if (row >= rows) return;
    unsigned nb = (CODEC == 1u) ? (k / 32u) : (CODEC == 7u ? (k / 64u) : (k / 256u));
    unsigned block_bytes;
    switch (CODEC) {
        case 1u: block_bytes = 18u; break;
        case 2u: block_bytes = 74u; break;
        case 3u: block_bytes = 82u; break;
        case 4u: block_bytes = 98u; break;
        case 7u: block_bytes = 36u; break;
        default: block_bytes = 110u; break;
    }
    // `m` positions share the launch: `grid.y` is the position, `grid.z` the routed slot, and
    // the ids are the router's `[m][top_k]` layout.
    unsigned entry = pos * top_k + slot;
    unsigned expert = ids[entry];
    const unsigned char* w_row =
        weight + (size_t)expert * slab + (size_t)row * nb * block_bytes;
    const float* x_row = x + (size_t)pos * x_pos_stride + (size_t)slot * x_stride;
    float acc = scoria_dot_blocks<CODEC>(w_row, x_row, nb, lane);
    float sum = scoria_wave_sum(acc);
    if (lane == 0u) {
        float v = sum;
        if (apply_outer != 0u) v *= outer[expert];
        y[(size_t)entry * rows + row] = v;
    }
}

#define SCORIA_MOE_GEMV_WRAPPER(NAME, CODEC)                                          \
    extern "C" __global__ void NAME(const unsigned char* __restrict__ weight,          \
                                    const unsigned* __restrict__ ids,                  \
                                    const float* __restrict__ x,                       \
                                    float* __restrict__ y,                             \
                                    const float* __restrict__ outer,                   \
                                    unsigned slab,                                     \
                                    unsigned rows,                                     \
                                    unsigned k,                                        \
                                    unsigned top_k,                                    \
                                    unsigned apply_outer,                              \
                                    unsigned x_stride,                                 \
                                    unsigned m,                                        \
                                    unsigned x_pos_stride) {                           \
        moe_expert_gemv_body<CODEC>(weight, ids, x, y, outer, slab, rows, k, top_k,    \
                                    apply_outer, x_stride, m, x_pos_stride);           \
    }

SCORIA_MOE_GEMV_WRAPPER(moe_gemv_iq4nl, 1u)
SCORIA_MOE_GEMV_WRAPPER(moe_gemv_iq2_xs, 2u)
SCORIA_MOE_GEMV_WRAPPER(moe_gemv_iq2_s, 3u)
SCORIA_MOE_GEMV_WRAPPER(moe_gemv_iq3_xxs, 4u)
SCORIA_MOE_GEMV_WRAPPER(moe_gemv_iq3_s, 5u)
SCORIA_MOE_GEMV_WRAPPER(moe_gemv_q3_k, 6u)
SCORIA_MOE_GEMV_WRAPPER(moe_gemv_nvfp4, 7u)

// Post-convolution K clip and V RMSNorm, plus the append into this visit's KV ring, in one
// launch: `grid.y` selects K (L2 clip) or V (RMSNorm). The append was two device-to-device
// `hipMemcpyAsync` calls, each of which costs a full launch.
extern "C" __global__ void inkling2_kv_finalize_f32(float* __restrict__ x,
                                                    unsigned n_kv,
                                                    unsigned head_dim,
                                                    float clip,
                                                    float eps,
                                                    float* __restrict__ ring,
                                                    unsigned k_off,
                                                    unsigned v_off) {
    unsigned h = blockIdx.x;
    if (h >= n_kv) return;
    unsigned arm = blockIdx.y;
    unsigned lane = threadIdx.x;
    float* vec = x + (size_t)arm * (size_t)n_kv * head_dim + (size_t)h * head_dim;
    float ss = 0.0f;
    for (unsigned d = lane; d < head_dim; d += SCORIA_WAVE_SIZE) {
        float v = vec[d];
        ss += v * v;
    }
    float sum = scoria_wave_sum(ss);
    if (arm == 0u) {
        float factor = fminf(clip / (sqrtf(sum) + 1e-6f), 1.0f);
        for (unsigned d = lane; d < head_dim; d += SCORIA_WAVE_SIZE) vec[d] *= factor;
    } else {
        float inv = 1.0f / sqrtf(sum / (float)head_dim + eps);
        for (unsigned d = lane; d < head_dim; d += SCORIA_WAVE_SIZE) vec[d] *= inv;
    }
    float* dst = ring + (size_t)(arm ? v_off : k_off) + (size_t)h * head_dim;
    for (unsigned d = lane; d < head_dim; d += SCORIA_WAVE_SIZE) dst[d] = vec[d];
}

// ---------------------------------------------------------------------------------------
// Position-parallel forms of the attention chain: `grid.y` selects a position, so a chunk
// runs one launch per stage instead of one per position. Each is the same arithmetic as its
// single-position counterpart (`inkling2_*`), which stays the decode path and the oracle.
// ---------------------------------------------------------------------------------------

__device__ __forceinline__ float scoria_log_scale(unsigned pos1, unsigned floor, float alpha) {
    if (alpha == 0.0f) return 1.0f;
    float ratio = (float)pos1 / (float)(floor ? floor : 1u);
    return 1.0f + alpha * logf(fmaxf(ratio, 1.0f));
}

extern "C" __global__ void inkling2_q_prep_chunk_f32(float* __restrict__ q,
                                                      const float* __restrict__ scale,
                                                      unsigned n_heads,
                                                      unsigned head_dim,
                                                      float threshold,
                                                      unsigned pos0,
                                                      float alpha,
                                                      unsigned floor) {
    unsigned h = blockIdx.x;
    unsigned p = blockIdx.y;
    if (h >= n_heads) return;
    unsigned lane = threadIdx.x;
    float tau = scoria_log_scale(pos0 + p, floor, alpha);
    float* vec = q + ((size_t)p * n_heads + h) * head_dim;
    const float* sc = scale ? scale + (size_t)h * head_dim : nullptr;
    float local[4];
    float ss = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        float v = (d < head_dim) ? vec[d] : 0.0f;
        if (d < head_dim && sc != nullptr) v *= sc[d];
        local[e] = v;
        ss += v * v;
    }
    float norm = sqrtf(scoria_wave_sum(ss));
    float factor = fminf(threshold / (norm + 1e-6f), 1.0f) * tau;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) vec[d] = local[e] * factor;
    }
}

extern "C" __global__ void inkling2_rel_prep_chunk_f32(float* __restrict__ rel,
                                                        const float* __restrict__ scale,
                                                        unsigned n_heads,
                                                        unsigned d_rel,
                                                        float threshold,
                                                        unsigned pos0,
                                                        float alpha,
                                                        unsigned floor) {
    unsigned h = blockIdx.x;
    unsigned p = blockIdx.y;
    if (h >= n_heads) return;
    unsigned lane = threadIdx.x;
    float tau = scoria_log_scale(pos0 + p, floor, alpha);
    float* vec = rel + ((size_t)p * n_heads + h) * d_rel;
    bool active = lane < d_rel;
    float v = active ? vec[lane] : 0.0f;
    if (active && scale != nullptr) v *= scale[(size_t)h * d_rel + lane];
    float norm = sqrtf(scoria_wave_sum(v * v));
    float factor = fminf(threshold / (norm + 1e-6f), 1.0f) * tau;
    if (active) vec[lane] = v * factor;
}

// The static 4-tap convolution over a whole chunk: one block per channel range walks the
// positions in order, carrying the three lags in registers, and writes the final cache image
// back. `cache` must hold the state *before* position 0 of the chunk.
extern "C" __global__ void inkling2_conv4_chunk_f32(float* __restrict__ x,
                                                     const float* __restrict__ weight,
                                                     float* __restrict__ cache,
                                                     unsigned channels,
                                                     unsigned m) {
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < channels;
         c += gridDim.x * blockDim.x) {
        const float* w = weight + (size_t)c * 4u;
        float lag1 = cache[c];
        float lag2 = cache[channels + c];
        float lag3 = cache[2u * channels + c];
        for (unsigned p = 0; p < m; ++p) {
            float* slot = x + (size_t)p * channels + c;
            float current = *slot;
            float acc = w[0] * lag3 + w[1] * lag2 + w[2] * lag1 + w[3] * current;
            lag3 = lag2;
            lag2 = lag1;
            lag1 = current;
            *slot = (acc + current) * 0.447213595499958f;
        }
        cache[c] = lag1;
        cache[channels + c] = lag2;
        cache[2u * channels + c] = lag3;
    }
}

// The dynamic variant over a chunk; `dyn` holds `m * kv_heads * 4` taps, `[p][head][tap]`.
extern "C" __global__ void inkling2_conv4_dyn_chunk_f32(float* __restrict__ x,
                                                        const float* __restrict__ static_w,
                                                        const float* __restrict__ dyn,
                                                        float* __restrict__ cache,
                                                        unsigned channels,
                                                        unsigned head_dim,
                                                        unsigned m) {
    unsigned kv_heads = channels / head_dim;
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < channels;
         c += gridDim.x * blockDim.x) {
        const float* s = static_w + (size_t)c * 4u;
        unsigned head = c / head_dim;
        float lag1 = cache[c];
        float lag2 = cache[channels + c];
        float lag3 = cache[2u * channels + c];
        for (unsigned p = 0; p < m; ++p) {
            float* slot = x + (size_t)p * channels + c;
            float current = *slot;
            const float* d = dyn + ((size_t)p * kv_heads + head) * 4u;
            float acc = (s[0] + d[0]) * lag3 + (s[1] + d[1]) * lag2 + (s[2] + d[2]) * lag1 +
                        (s[3] + d[3]) * current;
            lag3 = lag2;
            lag2 = lag1;
            lag1 = current;
            *slot = (acc + current) * 0.3333333333333333f;
        }
        cache[c] = lag1;
        cache[channels + c] = lag2;
        cache[2u * channels + c] = lag3;
    }
}

extern "C" __global__ void inkling2_head_clip_chunk_f32(float* __restrict__ x,
                                                        const float* __restrict__ scale,
                                                        unsigned n_heads,
                                                        unsigned head_dim,
                                                        float threshold,
                                                        unsigned m) {
    unsigned p = blockIdx.y;
    if (p >= m) return;
    unsigned h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned lane = threadIdx.x;
    float* vec = x + ((size_t)p * n_heads + h) * head_dim;
    float local[4];
    float ss = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        float v = (d < head_dim) ? vec[d] : 0.0f;
        if (d < head_dim && scale != nullptr) v *= scale[(size_t)h * head_dim + d];
        local[e] = v;
        ss += v * v;
    }
    float norm = sqrtf(scoria_wave_sum(ss));
    float factor = fminf(threshold / (norm + 1e-6f), 1.0f);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) vec[d] = local[e] * factor;
    }
}

extern "C" __global__ void inkling2_head_rmsnorm_chunk_f32(float* __restrict__ x,
                                                           unsigned n_heads,
                                                           unsigned head_dim,
                                                           float eps,
                                                           unsigned m) {
    unsigned p = blockIdx.y;
    if (p >= m) return;
    unsigned h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned lane = threadIdx.x;
    float* vec = x + ((size_t)p * n_heads + h) * head_dim;
    float ss = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) {
            float v = vec[d];
            ss += v * v;
        }
    }
    float mean_sq = scoria_wave_sum(ss) / (float)head_dim;
    float inv = 1.0f / sqrtf(mean_sq + eps);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) vec[d] *= inv;
    }
}

// Relative bias for a chunk. `bias` is `[m][n_heads][nk_stride]`, and each position derives its
// own visible window from `pos0 + p`, `capacity` and `window`.
extern "C" __global__ void inkling2_rel_bias_chunk_f32(const float* __restrict__ rel_states,
                                                        const float* __restrict__ proj,
                                                        float* __restrict__ bias,
                                                        unsigned n_heads,
                                                        unsigned d_rel,
                                                        unsigned rel_extent,
                                                        unsigned pos0,
                                                        unsigned m,
                                                        unsigned capacity,
                                                        unsigned window,
                                                        unsigned nk_stride) {
    unsigned h = blockIdx.x;
    unsigned p = blockIdx.y;
    if (h >= n_heads || p >= m) return;
    unsigned kv_pos = pos0 + p;
    unsigned span = window ? window : capacity;
    unsigned first = (kv_pos + 1 > span) ? (kv_pos + 1 - span) : 0u;
    unsigned n_k = kv_pos + 1 - first;
    if (n_k > nk_stride) n_k = nk_stride;
    const float* rs = rel_states + ((size_t)p * n_heads + h) * d_rel;
    float* row = bias + (((size_t)p * n_heads) + h) * nk_stride;
    for (unsigned i = threadIdx.x; i < n_k; i += blockDim.x) {
        unsigned t = first + i;
        unsigned dist = kv_pos - t;
        if (dist >= rel_extent) {
            row[i] = 0.0f;
            continue;
        }
        const float* bank = proj + (size_t)dist * d_rel;
        float acc = 0.0f;
        for (unsigned r = 0; r < d_rel; ++r) acc += rs[r] * bank[r];
        row[i] = acc;
    }
}

extern "C" __global__ void inkling2_attn_decode_ring_chunk_f32(
    const float* __restrict__ q, const float* __restrict__ k_cache,
    const float* __restrict__ v_cache, const float* __restrict__ bias,
    const float* __restrict__ sink, float* __restrict__ out, unsigned pos0,
    unsigned n_heads, unsigned n_kv_heads, unsigned head_dim, unsigned window,
    unsigned capacity, unsigned nk_stride, unsigned m) {
    unsigned q_head = blockIdx.x;
    unsigned p = blockIdx.y;
    if (q_head >= n_heads || p >= m) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;

    unsigned kv_group = n_heads / n_kv_heads;
    unsigned kv_head = q_head / kv_group;
    float scale = rsqrtf((float)head_dim);
    unsigned pos = pos0 + p;
    unsigned span = window ? window : capacity;
    unsigned first = (pos + 1 > span) ? (pos + 1 - span) : 0u;
    unsigned n_k = pos + 1 - first;
    if (n_k > nk_stride) n_k = nk_stride;

    const float* q_vec = q + ((size_t)p * n_heads + q_head) * head_dim;
    float q_r[4];
    float acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        q_r[e] = (d < head_dim) ? q_vec[d] : 0.0f;
        acc[e] = 0.0f;
    }

    // The sink logit is per position as well as per head: it comes from the sink projection of
    // that position's attention input, so reading `sink[q_head]` for every position silently
    // gave positions 1..m-1 position 0's sink.
    float sink_v = sink[(size_t)p * n_heads + q_head];
    float m_i = sink_v;
    float l_i = 1.0f;
    const float* bias_row = bias + (((size_t)p * n_heads) + q_head) * nk_stride;

    for (unsigned t = first; t <= pos; ++t) {
        unsigned slot = capacity ? (t % capacity) : t;
        unsigned bi = t - first;
        if (bi >= n_k) break;
        const float* k_ptr = k_cache + ((size_t)slot * n_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) dot += q_r[e] * k_ptr[d];
        }
        float score = scoria_wave_sum(dot) * scale + bias_row[bi];
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        const float* v_ptr = v_cache + ((size_t)slot * n_kv_heads + kv_head) * head_dim;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) acc[e] = acc[e] * alpha + beta * v_ptr[d];
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? 1.0f / l_i : 0.0f;
    float* o = out + ((size_t)p * n_heads + q_head) * head_dim;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) o[d] = acc[e] * inv_l;
    }
}

extern "C" __global__ void inkling2_mul_sigmoid_chunk_f32(float* __restrict__ attn,
                                                          const float* __restrict__ gate,
                                                          unsigned n,
                                                          unsigned m) {
    unsigned p = blockIdx.y;
    if (p >= m) return;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        size_t k = (size_t)p * n + i;
        attn[k] *= 1.0f / (1.0f + expf(-gate[k]));
    }
}

// Append a chunk's keys and values to a ring KV cache: position `pos0 + p` lands in slot
// `(pos0 + p) % capacity` (or the absolute slot when `capacity == 0`). One launch for the
// whole chunk; the per-position D2D copies it replaces were m synchronised memcpys.
extern "C" __global__ void inkling2_kv_append_ring_chunk(const float* __restrict__ k_src,
                                                          const float* __restrict__ v_src,
                                                          float* __restrict__ kv,
                                                          unsigned pos0,
                                                          unsigned m,
                                                          unsigned capacity,
                                                          unsigned kv_dim) {
    unsigned p = blockIdx.y;
    if (p >= m) return;
    unsigned pos = pos0 + p;
    unsigned slot = capacity ? (pos % capacity) : pos;
    const float* ks = k_src + (size_t)p * kv_dim;
    const float* vs = v_src + (size_t)p * kv_dim;
    float* kd = kv + (size_t)slot * kv_dim;
    float* vd = kv + (size_t)(capacity ? capacity : (pos0 + m)) * kv_dim + (size_t)slot * kv_dim;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < kv_dim;
         i += gridDim.x * blockDim.x) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
}

// The loop's block-residual attention, on the card: `n_q` learned queries attending over the
// `n_blocks` block snapshots plus the current hidden state, each RMS-normalised, with a
// non-causal softmax and a convex combination. Mirrors `inkling2_model::block_attention`,
// which is the oracle. One workgroup per query; the per-snapshot RMS scales are recomputed by
// every query block (deterministic and cheap next to the dots) so that no state has to be
// carried between launches, which is what makes this capturable.
extern "C" __global__ void inkling2_block_attn_f32(const float* __restrict__ queries,
                                                    const float* __restrict__ blocks,
                                                    const float* __restrict__ partial,
                                                    float* __restrict__ out,
                                                    unsigned n_q,
                                                    unsigned n_blocks,
                                                    unsigned n_embd,
                                                    float eps) {
    // One slot per thread: the reduction is a whole-block tree, so `s_ss[tid]` is indexed by
    // the thread id, not by the snapshot. Sizing these 8 (one per snapshot) wrote past the
    // arrays and corrupted the weights.
    __shared__ float s_ss[256];
    __shared__ float s_dot[256];
    __shared__ float s_w[9];
    unsigned qi = blockIdx.x;
    if (qi >= n_q || n_blocks + 1u > 8u) return;
    unsigned tid = threadIdx.x;
    unsigned nthr = blockDim.x;
    unsigned nb = n_blocks + 1u;
    const float* q = queries + (size_t)qi * n_embd;

    // Sum of squares of every snapshot, then its inverse RMS.
    float ss[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) ss[b] = 0.0f;
    for (unsigned i = tid; i < n_embd; i += nthr) {
        float v = partial[i];
        ss[n_blocks] += v * v;
        for (unsigned b = 0; b < n_blocks; ++b) {
            float w = blocks[(size_t)b * n_embd + i];
            ss[b] += w * w;
        }
    }
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        // Reduce one snapshot at a time through the shared array.
        s_ss[tid] = ss[b];
        __syncthreads();
        for (unsigned stride = nthr >> 1; stride > 0u; stride >>= 1) {
            if (tid < stride) s_ss[tid] += s_ss[tid + stride];
            __syncthreads();
        }
        ss[b] = s_ss[0];
        __syncthreads();
    }

    float scale = rsqrtf((float)n_embd);
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        float inv = rsqrtf(ss[b] / (float)n_embd + eps);
        float dot = 0.0f;
        if ((unsigned)b < n_blocks) {
            for (unsigned i = tid; i < n_embd; i += nthr) {
                dot += q[i] * blocks[(size_t)b * n_embd + i] * inv;
            }
        } else if ((unsigned)b == n_blocks) {
            for (unsigned i = tid; i < n_embd; i += nthr) {
                dot += q[i] * partial[i] * inv;
            }
        }
        if ((unsigned)b <= n_blocks) {
            s_dot[tid] = dot;
            __syncthreads();
            for (unsigned stride = nthr >> 1; stride > 0u; stride >>= 1) {
                if (tid < stride) s_dot[tid] += s_dot[tid + stride];
                __syncthreads();
            }
            dot = s_dot[0];
            __syncthreads();
            if (tid == 0) s_w[b] = dot * scale;
            __syncthreads();
        }
    }

    if (tid == 0) {
        float mx = s_w[0];
        for (unsigned b = 1; b < nb; ++b) mx = fmaxf(mx, s_w[b]);
        float sum = 0.0f;
        for (unsigned b = 0; b < nb; ++b) {
            s_w[b] = expf(s_w[b] - mx);
            sum += s_w[b];
        }
        float inv = 1.0f / sum;
        for (unsigned b = 0; b < nb; ++b) s_w[b] *= inv;
    }
    __syncthreads();

    float* o = out + (size_t)qi * n_embd;
    for (unsigned i = tid; i < n_embd; i += nthr) {
        float acc = s_w[n_blocks] * partial[i] * rsqrtf(ss[n_blocks] / (float)n_embd + eps);
        for (unsigned b = 0; b < n_blocks; ++b) {
            acc += s_w[b] * blocks[(size_t)b * n_embd + i] * rsqrtf(ss[b] / (float)n_embd + eps);
        }
        o[i] = acc;
    }
}

// The MoE epilogue in one launch: the slot-ordered weighted reduce, the `ffn_post_conv` 4-tap
// convolution over the chunk (carrying its tap cache in registers) and the residual add.
// `boundary != 0` means the visit opens a new block, so the residual is the MoE output alone.
// This replaces three launches (reduce, conv, add) and keeps the result in `out`, which is
// where the next visit's attention half reads its input from.
extern "C" __global__ void inkling2_moe_reduce_postconv_f32(
    const float* __restrict__ down, const float* __restrict__ weights,
    const unsigned* __restrict__ assign_of, const float* __restrict__ residual,
    const float* __restrict__ post_w, float* __restrict__ post_cache, float* __restrict__ out,
    unsigned n_embd, unsigned top_k, unsigned m, unsigned boundary) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n_embd;
         i += gridDim.x * blockDim.x) {
        const float* w = post_w + (size_t)i * 4u;
        float lag1 = post_cache[i];
        float lag2 = post_cache[n_embd + i];
        float lag3 = post_cache[2u * n_embd + i];
        for (unsigned p = 0; p < m; ++p) {
            float acc = 0.0f;
            for (unsigned slot = 0; slot < top_k; ++slot) {
                unsigned idx = p * top_k + slot;
                unsigned a = assign_of ? assign_of[idx] : idx;
                acc += weights[idx] * down[(size_t)a * n_embd + i];
            }
            float current = acc;
            float conv = w[0] * lag3 + w[1] * lag2 + w[2] * lag1 + w[3] * current;
            lag3 = lag2;
            lag2 = lag1;
            lag1 = current;
            float y = (conv + current) * 0.447213595499958f;
            float res = boundary ? 0.0f : residual[(size_t)p * n_embd + i];
            out[(size_t)p * n_embd + i] = res + y;
        }
        post_cache[i] = lag1;
        post_cache[n_embd + i] = lag2;
        post_cache[2u * n_embd + i] = lag3;
    }
}

// Split-T decode attention. The single-wave-per-head kernel walks the whole visible range
// serially, so at a 1024-key window it is latency-bound with only `n_heads` waves in flight
// (24 on this model, against 32 CUs). `grid.y` splits the range into `splits` contiguous
// chunks, each running the same online softmax and writing its partial `(m, l, acc)`; the
// merge kernel then combines them exactly as a single pass would.
extern "C" __global__ void inkling2_attn_decode_ring_split_f32(
    const float* __restrict__ q, const float* __restrict__ k_cache,
    const float* __restrict__ v_cache, const float* __restrict__ bias,
    const float* __restrict__ sink, float* __restrict__ part_ml, float* __restrict__ part_acc,
    const unsigned* __restrict__ pos_in, unsigned n_heads, unsigned n_kv_heads,
    unsigned head_dim, unsigned window, unsigned capacity, unsigned nk_stride, unsigned splits) {
    unsigned q_head = blockIdx.x;
    unsigned split = blockIdx.y;
    if (q_head >= n_heads || split >= splits) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;

    unsigned pos = *pos_in;
    unsigned span = window ? window : (capacity ? capacity : 0xFFFFFFFFu);
    unsigned first = (pos + 1 > span) ? (pos + 1 - span) : 0u;
    unsigned n_k = pos + 1 - first;
    if (n_k > nk_stride) n_k = nk_stride;

    // This split's half-open key range, in absolute positions.
    unsigned per = (n_k + splits - 1u) / splits;
    unsigned lo = split * per;
    unsigned hi = min(n_k, lo + per);
    const float* q_vec = q + (size_t)q_head * head_dim;
    unsigned kv_group = n_heads / n_kv_heads;
    unsigned kv_head = q_head / kv_group;
    float scale = rsqrtf((float)head_dim);

    float q_r[4];
    float acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        q_r[e] = (d < head_dim) ? q_vec[d] : 0.0f;
        acc[e] = 0.0f;
    }
    const float* bias_row = bias + (size_t)q_head * nk_stride;
    // Start every split at the sink with l = 1 so the merge is a plain weighted combination;
    // only split 0 carries the sink's actual weight, the others start from -inf.
    float m_i = (split == 0u) ? sink[q_head] : -__builtin_huge_valf();
    float l_i = (split == 0u) ? 1.0f : 0.0f;

    for (unsigned i = lo; i < hi; ++i) {
        unsigned t = first + i;
        unsigned slot = capacity ? (t % capacity) : t;
        const float* k_ptr = k_cache + ((size_t)slot * n_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) dot += q_r[e] * k_ptr[d];
        }
        float score = scoria_wave_sum(dot) * scale + bias_row[i];
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        const float* v_ptr = v_cache + ((size_t)slot * n_kv_heads + kv_head) * head_dim;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) acc[e] = acc[e] * alpha + beta * v_ptr[d];
        }
        m_i = m_new;
    }

    float* ml = part_ml + ((size_t)split * n_heads + q_head) * 2u;
    float* pa = part_acc + ((size_t)split * n_heads + q_head) * head_dim;
    if (lane == 0) {
        ml[0] = m_i;
        ml[1] = l_i;
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) pa[d] = acc[e];
    }
}

// Merge the per-split partials: `m = max_s m_s`, `l = sum_s l_s exp(m_s - m)`,
// `acc = sum_s acc_s exp(m_s - m)`, `out = acc / l`. That is exactly the single-pass online
// softmax's result, because each split already normalised its own range against its own max.
extern "C" __global__ void inkling2_attn_merge_f32(const float* __restrict__ part_ml,
                                                   const float* __restrict__ part_acc,
                                                   const float* __restrict__ gate,
                                                   float* __restrict__ out,
                                                   unsigned n_heads,
                                                   unsigned head_dim,
                                                   unsigned splits) {
    unsigned q_head = blockIdx.x;
    if (q_head >= n_heads) return;
    unsigned lane = threadIdx.x;
    if (lane >= SCORIA_WAVE_SIZE) return;

    float m_final = -__builtin_huge_valf();
    for (unsigned split = 0; split < splits; ++split) {
        float m_s = part_ml[((size_t)split * n_heads + q_head) * 2u];
        if (part_ml[((size_t)split * n_heads + q_head) * 2u + 1u] > 0.0f) {
            m_final = fmaxf(m_final, m_s);
        }
    }
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned split = 0; split < splits; ++split) {
        size_t base = (size_t)split * n_heads + q_head;
        float l_s = part_ml[base * 2u + 1u];
        if (l_s <= 0.0f) continue;
        float w = expf(part_ml[base * 2u] - m_final);
        l += l_s * w;
        const float* pa = part_acc + base * head_dim;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
            if (d < head_dim) acc[e] += pa[d] * w;
        }
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* o = out + (size_t)q_head * head_dim;
    // The output gate (`inkling2_mul_sigmoid_f32`) folded in: the same element index, one
    // launch fewer, and the two kernels were already per-head over the same layout.
    const float* g = gate + (size_t)q_head * head_dim;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned d = lane + (unsigned)e * SCORIA_WAVE_SIZE;
        if (d < head_dim) {
            o[d] = acc[e] * inv * (1.0f / (1.0f + expf(-g[d])));
        }
    }
}
