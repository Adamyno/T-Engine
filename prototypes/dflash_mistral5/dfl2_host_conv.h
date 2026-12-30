// Pure C++ host IEEE-754 format conversions used by the CUDA drafter runner's init/upload path.
// CUDA-free (safe to include from g++ tests and nvcc .cu host code). No CUDA intrinsics needed on host.
// Round-to-nearest-even (RNE) semantics, verified exhaustively against hardware/compiler _Float16 on laptop.
#pragma once

#include <cstdint>
#include <cstring>

namespace m5dfl {

// Converts raw IEEE-754 binary32 bits to IEEE-754 binary16 bits with RNE (NaNs quieted with nonzero payload).
inline uint16_t dfl2_f32_bits_to_f16_bits_rne(uint32_t x) {
    const uint32_t sign = (x >> 16) bitand 0x8000u;
    const uint32_t exp = (x >> 23) bitand 0xffu;
    const uint32_t mant = x bitand 0x007fffffu;

    if (exp == 0xffu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);  // +/-Inf
        // NaN: quiet NaN preserving top payload bits (always nonzero because of 0x0200 quiet bit)
        const uint16_t nm = static_cast<uint16_t>(((mant >> 13) bitand 0x03ffu) | 0x0200u);
        return static_cast<uint16_t>(sign | 0x7c00u | nm);
    }
    if (exp == 0u) return static_cast<uint16_t>(sign);  // f32 zero or f32 subnormal (<2^-126) -> signed f16 zero

    const int E = static_cast<int>(exp) - 127;   // unbiased exponent of normal f32
    const int eh = E + 15;                       // target biased f16 exponent
    const uint32_t sig = mant | 0x800000u;       // 24-bit significand in [2^23, 2^24)

    if (eh >= 31) {
        // Value magnitude >= 2^16 = 65536 > 65520 (RNE overflow threshold) -> +/-Inf.
        return static_cast<uint16_t>(sign | 0x7c00u);
    }

    uint32_t mag = 0;
    if (eh >= 1) {
        // Normal f16: top 11 bits of 24-bit sig form integer significand in [1024, 2047], 13 bits of remainder.
        uint32_t h = sig >> 13;
        const uint32_t rem = sig bitand 0x1fffu;
        if (rem > 0x1000u or (rem == 0x1000u and (h bitand 1u))) ++h;
        // h in [1024, 2048]; (eh<<10) + (h - 1024) naturally propagates carry into exponent (and into Inf at eh=30 -> 0x7c00).
        mag = (static_cast<uint32_t>(eh) << 10) + (h - 1024u);
    } else {
        // Subnormal f16 (or zero): value = m * 2^-24 where m = round(sig * 2^(E+1)) = round(sig >> s), s = -E - 1 = 14 - eh.
        const int s = 14 - eh;  // eh in [-inf..0] -> s >= 14
        if (s > 24) {
            mag = 0u;  // magnitude < 2^-25 -> rounds to zero
        } else {
            const uint32_t q0 = sig >> s;
            const uint32_t rem = sig bitand ((1u << s) - 1u);
            const uint32_t halfway = 1u << (s - 1);
            uint32_t q = q0;
            if (rem > halfway or (rem == halfway and (q0 bitand 1u))) ++q;
            // q in [0, 1024]; q == 1024 is exact 2^-14 which in bit layout equals exponent 1 mantissa 0 (0x0400).
            mag = q;
        }
    }
    return static_cast<uint16_t>(sign | mag);
}

inline uint16_t dfl2_float_to_f16_bits_host(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    return dfl2_f32_bits_to_f16_bits_rne(x);
}

// BF16 bits ARE the high 16 bits of the exact FP32 bit pattern -> lossless FP32 intermediate then RNE to FP16.
// All finite in-range BF16 values convert to FP16 with zero mantissa loss (7 mantissa bits < 10).
inline uint16_t dfl2_bf16_bits_to_f16_bits_host(uint16_t bf) {
    return dfl2_f32_bits_to_f16_bits_rne(static_cast<uint32_t>(bf) << 16);
}

// Inverse helper (host tests / diagnostics): IEEE-754 binary16 bits -> float.
inline float dfl2_f16_bits_to_float_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t x = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            x = sign;
        } else {
            // subnormal f16: normalize mantissa
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03ffu;
            x = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1fu) {
        x = sign | 0x7f800000u | (mant << 13);
        if (mant != 0u) x |= 0x00400000u;  // quiet NaN
    } else {
        x = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

}  // namespace m5dfl
