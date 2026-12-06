#pragma once
// Character-level deterministic finite automaton.
// Stage 1 of the project: grammars/regexes compile down to one of these.
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cd {

class Dfa {
 public:
  static constexpr int kDead = -1;

  // Adds a state and returns its id. State 0 is the start state by default.
  int add_state(bool accepting = false);
  void set_accepting(int state, bool accepting);
  void add_edge(int from, unsigned char byte, int to);
  // Convenience: add edges for every byte in [lo, hi].
  void add_range(int from, unsigned char lo, unsigned char hi, int to);

  void set_start(int state) { start_ = state; }
  int start() const { return start_; }
  int num_states() const { return static_cast<int>(trans_.size()); }

  // Returns kDead if there is no edge.
  // Out-of-range states (including negative ones and any state of an empty Dfa) are
  // treated as dead: step() returns kDead and accepting() returns false.
  int step(int state, unsigned char byte) const {
    return static_cast<size_t>(state) >= trans_.size() ? kDead : trans_[static_cast<size_t>(state)][byte];
  }
  bool accepting(int state) const {
    return static_cast<size_t>(state) < accepting_.size() && accepting_[static_cast<size_t>(state)];
  }

  // All (byte, target) edges leaving a state, in byte order.
  std::vector<std::pair<int, int>> edges(int state) const;

 private:
  std::vector<std::array<int, 256>> trans_;
  std::vector<bool> accepting_;
  int start_ = 0;
};

}  // namespace cd
