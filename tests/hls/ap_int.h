// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Minimal host C++17 ap_uint<128> shim for bit-exact GCC verification of kv260_dpu.cpp in CI without Vitis HLS.
#ifndef KV260_SHIM_AP_INT_H
#define KV260_SHIM_AP_INT_H

#include <cstdint>
#include <cstring>

template <int W>
class ap_uint;

template <>
class ap_uint<128> {
public:
    std::uint8_t bytes_[16]{};

    ap_uint() noexcept = default;

    ap_uint(unsigned long long v) noexcept {
        std::memset(bytes_, 0, sizeof(bytes_));
        for (int i = 0; i < 8; ++i) {
            bytes_[i] = static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu);
        }
    }

    ap_uint(int v) noexcept : ap_uint(static_cast<unsigned long long>(static_cast<unsigned int>(v))) {}

    class RangeProxy {
    public:
        ap_uint<128>& parent_;
        int hi_;
        int lo_;

        RangeProxy(ap_uint<128>& p, int hi, int lo) noexcept : parent_(p), hi_(hi), lo_(lo) {}

        RangeProxy& operator=(std::uint64_t val) noexcept {
            const int width = hi_ - lo_ + 1;
            for (int b = 0; b < width; ++b) {
                const int bit_idx = lo_ + b;
                const int byte_i = bit_idx >> 3;
                const int bit_o = bit_idx & 7;
                const std::uint8_t bit_v = static_cast<std::uint8_t>((val >> b) & 1ULL);
                parent_.bytes_[byte_i] = static_cast<std::uint8_t>(
                    (parent_.bytes_[byte_i] & ~(1u << bit_o)) | (bit_v << bit_o));
            }
            return *this;
        }

        operator std::uint64_t() const noexcept {
            const int width = hi_ - lo_ + 1;
            std::uint64_t out = 0;
            for (int b = 0; b < width && b < 64; ++b) {
                const int bit_idx = lo_ + b;
                const int byte_i = bit_idx >> 3;
                const int bit_o = bit_idx & 7;
                const std::uint64_t bit_v = (parent_.bytes_[byte_i] >> bit_o) & 1u;
                out |= (bit_v << b);
            }
            return out;
        }
    };

    RangeProxy range(int hi, int lo) noexcept {
        return RangeProxy(*this, hi, lo);
    }

    std::uint64_t range(int hi, int lo) const noexcept {
        const int width = hi - lo + 1;
        std::uint64_t out = 0;
        for (int b = 0; b < width && b < 64; ++b) {
            const int bit_idx = lo + b;
            const int byte_i = bit_idx >> 3;
            const int bit_o = bit_idx & 7;
            const std::uint64_t bit_v = (bytes_[byte_i] >> bit_o) & 1u;
            out |= (bit_v << b);
        }
        return out;
    }
};

#endif // KV260_SHIM_AP_INT_H
