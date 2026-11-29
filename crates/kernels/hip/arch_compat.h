#pragma once
#include <hip/hip_runtime.h>

#if defined(__gfx1200__) || defined(__gfx1201__)
#define SCORIA_RDNA4 1
#define SCORIA_WAVE_SIZE 32

__device__ __forceinline__ uint4 scoria_load_nt_b128(const uint4* addr) {
    uint4 v;
    asm volatile("global_load_b128 %0, %1, off th:TH_LOAD_NT"
                 : "=&v"(v)
                 : "v"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 scoria_load_ht_b128(const uint4* addr) {
    uint4 v;
    asm volatile("global_load_b128 %0, %1, off th:TH_LOAD_HT"
                 : "=&v"(v)
                 : "v"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 scoria_load_lu_b128(const uint4* addr) {
    uint4 v;
    asm volatile("global_load_b128 %0, %1, off th:TH_LOAD_LU"
                 : "=&v"(v)
                 : "v"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ void scoria_wait_loads() {
    asm volatile("s_wait_loadcnt 0" ::: "memory");
}

__device__ __forceinline__ unsigned scoria_lut16(unsigned lut_bits, unsigned nib) {
    return __builtin_amdgcn_permlane16_var(0u, lut_bits, nib, true, false);
}

#elif defined(__gfx942__) || defined(__gfx950__) || defined(__gfx90a__)
#define SCORIA_CDNA 1
#define SCORIA_WAVE_SIZE 64

__device__ __forceinline__ uint4 scoria_load_nt_b128(const uint4* addr) {
    uint4 v;
#if defined(__gfx942__) || defined(__gfx950__)
    asm volatile("global_load_dwordx4 %0, %1, off nt"
                 : "=&v"(v)
                 : "v"(addr)
                 : "memory");
#else
    asm volatile("global_load_dwordx4 %0, %1, off glc slc"
                 : "=&v"(v)
                 : "v"(addr)
                 : "memory");
#endif
    return v;
}

__device__ __forceinline__ uint4 scoria_load_ht_b128(const uint4* addr) {
    uint4 v;
    asm volatile("global_load_dwordx4 %0, %1, off"
                 : "=&v"(v)
                 : "v"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 scoria_load_lu_b128(const uint4* addr) {
    return scoria_load_nt_b128(addr);
}

__device__ __forceinline__ void scoria_wait_loads() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

__device__ __forceinline__ unsigned scoria_lut16(unsigned lut_bits, unsigned nib) {
    return (unsigned)__builtin_amdgcn_ds_bpermute((int)((nib & 15u) << 2), (int)lut_bits);
}

#else
#error "Unsupported AMDGPU target: scoria requires gfx1200/gfx1201 (RDNA4) or gfx90a/gfx942/gfx950 (CDNA)"
#endif

typedef unsigned scoria_u32x4_t __attribute__((ext_vector_type(4)));
typedef unsigned scoria_u32x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 scoria_nt_u4(const void* ptr) {
    scoria_u32x4_t v = __builtin_nontemporal_load((const scoria_u32x4_t*)ptr);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint2 scoria_nt_u2(const void* ptr) {
    scoria_u32x2_t v = __builtin_nontemporal_load((const scoria_u32x2_t*)ptr);
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ unsigned short scoria_nt_u16(const unsigned short* ptr) {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ int scoria_dot4_u8_i8(unsigned a_u8x4, int b_i8x4, int acc) {
#ifdef SCORIA_RDNA4
    return __builtin_amdgcn_sudot4(false, (int)a_u8x4, true, b_i8x4, acc, false);
#else
    return __builtin_amdgcn_sdot4((int)a_u8x4, b_i8x4, acc, false);
#endif
}

__device__ __forceinline__ int scoria_dot4_i8_i8(int a_i8x4, int b_i8x4, int acc) {
#ifdef SCORIA_RDNA4
    return __builtin_amdgcn_sudot4(true, a_i8x4, true, b_i8x4, acc, false);
#else
    return __builtin_amdgcn_sdot4(a_i8x4, b_i8x4, acc, false);
#endif
}

__device__ __forceinline__ float scoria_wave_sum(float v) {
#ifdef SCORIA_RDNA4
    unsigned u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0xB1, 0xf, 0xf, true));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x4E, 0xf, 0xf, true));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x141, 0xf, 0xf, true));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x140, 0xf, 0xf, true));
    u = __float_as_uint(v);
    unsigned other = __builtin_amdgcn_permlanex16(u, u, 0u, 0u, false, false);
    v += __uint_as_float(other);
    return v;
#else
    for (int offset = SCORIA_WAVE_SIZE >> 1; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, SCORIA_WAVE_SIZE);
    }
    return v;
#endif
}

__device__ __forceinline__ float scoria_sub8_sum(float v) {
#ifdef SCORIA_RDNA4
    unsigned u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0xB1, 0xf, 0xf, true));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x4E, 0xf, 0xf, true));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x141, 0xf, 0xf, true));
    return v;
#else
    v += __shfl_xor(v, 1, SCORIA_WAVE_SIZE);
    v += __shfl_xor(v, 2, SCORIA_WAVE_SIZE);
    v += __shfl_xor(v, 4, SCORIA_WAVE_SIZE);
    return v;
#endif
}

__device__ __forceinline__ float scoria_quad_max(float v) {
#ifdef SCORIA_RDNA4
    unsigned u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0xB1, 0xf, 0xf, true)));
    u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x4E, 0xf, 0xf, true)));
    return v;
#else
    v = fmaxf(v, __shfl_xor(v, 1, SCORIA_WAVE_SIZE));
    v = fmaxf(v, __shfl_xor(v, 2, SCORIA_WAVE_SIZE));
    return v;
#endif
}

__device__ __forceinline__ float scoria_wave_max(float v) {
#ifdef SCORIA_RDNA4
    unsigned u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0xB1, 0xf, 0xf, true)));
    u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x4E, 0xf, 0xf, true)));
    u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x141, 0xf, 0xf, true)));
    u = __float_as_uint(v);
    v = fmaxf(v, __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x140, 0xf, 0xf, true)));
    u = __float_as_uint(v);
    unsigned other = __builtin_amdgcn_permlanex16(u, u, 0u, 0u, false, false);
    v = fmaxf(v, __uint_as_float(other));
    return v;
#else
    for (int offset = SCORIA_WAVE_SIZE >> 1; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, SCORIA_WAVE_SIZE));
    }
    return v;
#endif
}

typedef float scoria_f32x2_t __attribute__((ext_vector_type(2)));

#ifndef SCORIA_RDNA4
// Portable OCP E4M3 (bias=7, max=448, no Inf, 0x7F/0xFF=NaN) for CDNA fallback.
__device__ __forceinline__ unsigned char scoria_f32_to_ocp_e4m3(float x) {
    unsigned u = __float_as_uint(x);
    unsigned sign = (u >> 24) & 0x80u;
    unsigned ax = u & 0x7FFFFFFFu;
    if (ax > 0x7F800000u || ax == 0x7F800000u) {
        // Inf saturates to max finite magnitude per OCP FP8 fn; NaN stays 0x7F.
        return (unsigned char)(sign | ((ax == 0x7F800000u) ? 0x7Eu : 0x7Fu));
    }
    // Magnitude >= 448.0 saturates to 0x7E (E4M3 max finite = 448.0).
    if (ax >= 0x43E00000u) {
        return (unsigned char)(sign | 0x7Eu);
    }
    int exp = (int)((ax >> 23) & 0xFFu) - 127;
    unsigned mant = ax & 0x7FFFFFu;
    if (exp < -9) {
        return (unsigned char)sign;
    }
    if (exp < -6) {
        // Subnormal E4M3 (exp_bits = 0, value = (-1)^s * 2^-6 * (m / 8)).
        unsigned sig = (mant | 0x800000u);
        unsigned shift = (unsigned)(14 - exp);  // in [21, 23]
        unsigned m = sig >> shift;
        unsigned rem = sig & ((1u << shift) - 1u);
        unsigned half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (m & 1u))) {
            m += 1u;
        }
        if (m >= 8u) {
            return (unsigned char)(sign | 0x08u);
        }
        return (unsigned char)(sign | m);
    }
    int e4 = exp + 7;
    unsigned m3 = mant >> 20;
    unsigned rem = mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            e4 += 1;
        }
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) {
        return (unsigned char)(sign | 0x7Eu);
    }
    return (unsigned char)(sign | ((unsigned)e4 << 3) | m3);
}

__device__ __forceinline__ float scoria_ocp_e4m3_to_f32(unsigned char v) {
    unsigned sign = (unsigned)(v & 0x80u) << 24;
    unsigned e = (unsigned)((v >> 3) & 0x0Fu);
    unsigned m = (unsigned)(v & 0x07u);
    if (e == 15u && m == 7u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    if (e == 0u) {
        if (m == 0u) {
            return __uint_as_float(sign);
        }
        float mag = (float)m * (1.0f / 512.0f);
        return (v & 0x80u) ? -mag : mag;
    }
    unsigned f_exp = (e + 120u) << 23;
    unsigned f_mant = m << 20;
    return __uint_as_float(sign | f_exp | f_mant);
}
#endif

__device__ __forceinline__ unsigned scoria_pack_fp8x4(float a0, float a1, float a2, float a3) {
#ifdef SCORIA_RDNA4
    unsigned p = 0u;
    p = __builtin_amdgcn_cvt_pk_fp8_f32(a0, a1, p, false);
    p = __builtin_amdgcn_cvt_pk_fp8_f32(a2, a3, p, true);
    return p;
#else
    return (unsigned)scoria_f32_to_ocp_e4m3(a0)
        | ((unsigned)scoria_f32_to_ocp_e4m3(a1) << 8)
        | ((unsigned)scoria_f32_to_ocp_e4m3(a2) << 16)
        | ((unsigned)scoria_f32_to_ocp_e4m3(a3) << 24);
#endif
}

__device__ __forceinline__ unsigned short scoria_pack_fp8x2(float a0, float a1) {
#ifdef SCORIA_RDNA4
    unsigned p = __builtin_amdgcn_cvt_pk_fp8_f32(a0, a1, 0u, false);
    return (unsigned short)(p & 0xFFFFu);
#else
    return (unsigned short)scoria_f32_to_ocp_e4m3(a0)
        | ((unsigned short)scoria_f32_to_ocp_e4m3(a1) << 8);
#endif
}

__device__ __forceinline__ float4 scoria_unpack_fp8x4(unsigned packed) {
#ifdef SCORIA_RDNA4
    scoria_f32x2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(packed, false);
    scoria_f32x2_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(packed, true);
    return make_float4(lo[0], lo[1], hi[0], hi[1]);
#else
    return make_float4(
        scoria_ocp_e4m3_to_f32((unsigned char)(packed & 0xFFu)),
        scoria_ocp_e4m3_to_f32((unsigned char)((packed >> 8) & 0xFFu)),
        scoria_ocp_e4m3_to_f32((unsigned char)((packed >> 16) & 0xFFu)),
        scoria_ocp_e4m3_to_f32((unsigned char)(packed >> 24)));
#endif
}

__device__ __forceinline__ float2 scoria_unpack_fp8x2(unsigned short packed) {
#ifdef SCORIA_RDNA4
    scoria_f32x2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8((unsigned)packed, false);
    return make_float2(lo[0], lo[1]);
#else
    return make_float2(
        scoria_ocp_e4m3_to_f32((unsigned char)(packed & 0xFFu)),
        scoria_ocp_e4m3_to_f32((unsigned char)(packed >> 8)));
#endif
}

__device__ __forceinline__ float scoria_f16_bits_to_f32(unsigned short bits) {
    union {
        unsigned short u;
        _Float16 h;
    } cvt;
    cvt.u = bits;
    return (float)cvt.h;
}

__device__ __forceinline__ unsigned short scoria_read_u16_unaligned(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

__device__ __forceinline__ unsigned scoria_read_u32_unaligned(const unsigned char* p) {
    return (unsigned)p[0]
        | ((unsigned)p[1] << 8)
        | ((unsigned)p[2] << 16)
        | ((unsigned)p[3] << 24);
}
