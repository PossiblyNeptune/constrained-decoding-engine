#pragma once
// Per-state mask cache: computes a state's token mask once, then serves it by
// reference. Holds references to the automaton and vocabulary, which must outlive it.
// Build it after the automaton is final: it is sized to the number of states at
// construction, and later edits to the automaton make cached masks stale.
#include <cstddef>
#include <vector>

#include "cd/dfa.hpp"
#include "cd/mask.hpp"
#include "cd/vocab_trie.hpp"

namespace cd {

class MaskCache {
 public:
  MaskCache(const Dfa& dfa, const VocabTrie& vocab);

  // Returns the mask for `state`, computing it on first use. Throws std::out_of_range
  // for an invalid state. The reference stays valid until clear() or destruction.
  const Bitset& get(int state);

  // Computes every state's mask now, in parallel (threads <= 0 means hardware concurrency).
  // Not thread-safe against concurrent get(); call it before serving. Returns states newly computed.
  size_t precompute(int threads = 0);

  size_t hits() const { return hits_; }
  size_t misses() const { return misses_; }
  size_t cached_states() const { return cached_; }
  size_t memory_bytes() const;  // bitset payload only
  void clear();

 private:
  const Dfa& dfa_;
  const VocabTrie& vocab_;
  std::vector<Bitset> masks_;
  std::vector<char> have_;
  size_t hits_ = 0, misses_ = 0, cached_ = 0;
};

}  // namespace cd
