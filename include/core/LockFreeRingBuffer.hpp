#pragma once

#include <atomic>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace kv260::core {

constexpr std::size_t kCacheLineBytes = 64;

template <typename T, std::size_t Capacity>
class LockFreeSpscRingBuffer {
    static_assert(Capacity >= 2, "RingBuffer capacity must be >= 2");
    static_assert((Capacity & (Capacity - 1)) == 0, "RingBuffer capacity must be a power of 2");
    static_assert(std::is_trivially_copyable_v<T> || std::is_nothrow_move_assignable_v<T>,
                  "Element type must be trivially copyable or nothrow move-assignable");

public:
    LockFreeSpscRingBuffer() noexcept = default;
    LockFreeSpscRingBuffer(const LockFreeSpscRingBuffer&) = delete;
    LockFreeSpscRingBuffer& operator=(const LockFreeSpscRingBuffer&) = delete;

    [[nodiscard]] bool tryPush(const T& item) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next = (head + 1U) & kMask;
        if (next == tail_.load(std::memory_order_acquire)) {
            dropped_.fetch_add(1U, std::memory_order_relaxed);
            return false;
        }
        buffer_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool tryPop(T& out) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false;
        }
        out = buffer_[tail];
        tail_.store((tail + 1U) & kMask, std::memory_order_release);
        return true;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        const std::size_t head = head_.load(std::memory_order_acquire);
        const std::size_t tail = tail_.load(std::memory_order_acquire);
        return (head - tail) & kMask;
    }

    [[nodiscard]] bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::uint64_t droppedCount() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

    static constexpr std::size_t capacity() noexcept { return Capacity - 1U; }

private:
    static constexpr std::size_t kMask = Capacity - 1U;

    alignas(kCacheLineBytes) std::atomic<std::size_t> head_{0};
    alignas(kCacheLineBytes) std::atomic<std::size_t> tail_{0};
    alignas(kCacheLineBytes) std::atomic<std::uint64_t> dropped_{0};
    alignas(kCacheLineBytes) std::array<T, Capacity> buffer_{};
};

template <typename T, std::size_t Capacity>
class LockFreeMpmcRingBuffer {
    static_assert(Capacity >= 2, "MPMC RingBuffer capacity must be >= 2");
    static_assert((Capacity & (Capacity - 1)) == 0, "MPMC RingBuffer capacity must be a power of 2");

public:
    LockFreeMpmcRingBuffer() noexcept {
        for (std::size_t i = 0; i < Capacity; ++i) {
            slots_[i].seq.store(i, std::memory_order_relaxed);
        }
    }

    LockFreeMpmcRingBuffer(const LockFreeMpmcRingBuffer&) = delete;
    LockFreeMpmcRingBuffer& operator=(const LockFreeMpmcRingBuffer&) = delete;

    [[nodiscard]] bool tryPush(const T& item) noexcept {
        Slot* slot = nullptr;
        std::size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            slot = &slots_[pos & kMask];
            const std::size_t seq = slot->seq.load(std::memory_order_acquire);
            const std::ptrdiff_t diff = static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos);
            if (diff == 0) {
                if (enqueue_pos_.compare_exchange_weak(pos, pos + 1U, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                dropped_.fetch_add(1U, std::memory_order_relaxed);
                return false;
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }
        slot->data = item;
        slot->seq.store(pos + 1U, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool tryPop(T& out) noexcept {
        Slot* slot = nullptr;
        std::size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            slot = &slots_[pos & kMask];
            const std::size_t seq = slot->seq.load(std::memory_order_acquire);
            const std::ptrdiff_t diff = static_cast<std::ptrdiff_t>(seq) - static_cast<std::ptrdiff_t>(pos + 1U);
            if (diff == 0) {
                if (dequeue_pos_.compare_exchange_weak(pos, pos + 1U, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false;
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }
        out = slot->data;
        slot->seq.store(pos + Capacity, std::memory_order_release);
        return true;
    }

    [[nodiscard]] std::uint64_t droppedCount() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

private:
    struct alignas(kCacheLineBytes) Slot {
        std::atomic<std::size_t> seq{0};
        T data{};
    };

    static constexpr std::size_t kMask = Capacity - 1U;

    alignas(kCacheLineBytes) std::atomic<std::size_t> enqueue_pos_{0};
    alignas(kCacheLineBytes) std::atomic<std::size_t> dequeue_pos_{0};
    alignas(kCacheLineBytes) std::atomic<std::uint64_t> dropped_{0};
    std::array<Slot, Capacity> slots_{};
};

} // namespace kv260::core
