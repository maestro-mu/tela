#pragma once

#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <algorithm>
#include <span>
#include <utility>
#include <vector>

namespace tela {

struct Slot {
  std::size_t bytes = 0;
  int first = 0, last = 0;
};

struct Placement {
  std::vector<std::size_t> offsets;
  std::size_t peak = 0;
};

namespace arena {

Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes = 256);

}

class Arena {
 public:
  Arena() = default;
  ~Arena() noexcept;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&& other) noexcept
      : base_(std::exchange(other.base_, nullptr)), capacity_(std::exchange(other.capacity_, 0)) {}
  Arena& operator=(Arena&& other) noexcept {
    if (this != &other) {
      release();
      base_ = std::exchange(other.base_, nullptr);
      capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
  }

  void resize(std::size_t bytes);
  bool try_resize(std::size_t bytes);
  void release() noexcept;
  std::byte* at(std::size_t offset) const noexcept { return base_ + offset; }
  std::size_t capacity() const noexcept { return capacity_; }

 private:
  std::byte* base_ = nullptr;
  std::size_t capacity_ = 0;
};

class Slots {
 public:
  template <class T>
  void add(T*& pointer, std::size_t count, int first, int last) {
    if (count == 0) {
      pointer = nullptr;
      return;
    }
    constexpr auto width = sizeof(std::conditional_t<std::is_void_v<T>, std::byte, T>);
    if (first > last || count > std::numeric_limits<std::size_t>::max() / width)
      throw std::runtime_error("slots: invalid lifetime or byte extent");
    std::function<void(std::byte*)> target = [&pointer](std::byte* at) { pointer = static_cast<T*>(static_cast<void*>(at)); };
    slots_.reserve(slots_.size() + 1);
    targets_.reserve(targets_.size() + 1);
    slots_.push_back({count * width, first, last});
    targets_.push_back(std::move(target));
  }
  std::size_t peak() const { return arena::pack_slots(slots_).peak; }
  void place_into(Arena& arena, std::size_t floor) const {
    const Placement placement = arena::pack_slots(slots_);
    arena.resize(std::max(placement.peak, floor));
    for (std::size_t i = 0; i < slots_.size(); ++i) targets_[i](arena.at(placement.offsets[i]));
  }

 private:
  std::vector<Slot> slots_;
  std::vector<std::function<void(std::byte*)>> targets_;
};

}
