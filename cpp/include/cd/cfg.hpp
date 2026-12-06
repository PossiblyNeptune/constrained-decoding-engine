#pragma once
// Earley recognizer for context-free grammars over bytes, with token masks.
// Port of python/cdengine/cfg.py (the oracle). Grammar symbols: ints >= 0 are nonterminals,
// negative ints index `classes` (class k is symbol -(k+1)).
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cd/mask.hpp"
#include "cd/vocab_trie.hpp"

namespace cd {

struct CfgGrammar {
  using ByteSet = std::array<uint64_t, 4>;
  std::vector<int> lhs;                    // per production
  std::vector<std::vector<int>> rhs;       // per production
  std::vector<ByteSet> classes;            // terminal byte classes
  std::vector<char> nullable;              // per nonterminal
  std::vector<std::vector<int>> by_lhs;    // productions of each nonterminal
  int start = 0;

  // Throws std::invalid_argument on inconsistent input or sizes beyond the item packing limits.
  CfgGrammar(std::vector<int> lhs, std::vector<std::vector<int>> rhs,
             std::vector<std::vector<int>> class_members, std::vector<char> nullable, int start);
  int num_nonterminals() const { return static_cast<int>(nullable.size()); }
};

class CfgMatcher {
 public:
  // max_set_items bounds the size of one Earley set; a larger set (ambiguous or pathological grammars)
  // throws std::length_error instead of exhausting memory or time.
  explicit CfgMatcher(std::shared_ptr<const CfgGrammar> g, size_t max_set_items = 1000000);
  // Consumes the bytes; on failure returns false and leaves the state unchanged.
  bool feed(const std::string& data);
  bool accepting() const;
  // Back to the empty input; keeps the mask cache, so reuse one matcher across generations.
  void reset();
  int length() const { return static_cast<int>(size_) - 1; }
  // Tokens that keep the output a viable prefix (empty tokens never allowed; EOS is the caller's).
  // Reference version: walks the whole vocabulary trie with the real state every call.
  Bitset mask(const VocabTrie& vocab);
  // Same result, faster: tokens whose fate does not depend on the parser stack are classified once per
  // "kernel" (the set of (production, dot) pairs of the current Earley set, origins dropped) and cached;
  // only tokens that would complete past the current frame are re-checked with the real state.
  Bitset mask_cached(const VocabTrie& vocab);
  // Threads used to build one kernel-cache entry on a miss (the stackless walk over the vocabulary trie is
  // split by first byte). 1 = single-threaded; the default is min(4, hardware threads). Entries are identical
  // for every setting.
  void set_threads(int n) { threads_ = n < 1 ? 1 : n; }
  int threads() const { return threads_; }
  struct CacheStats { size_t entries = 0, hits = 0, misses = 0, frontier_nodes = 0; };
  CacheStats cache_stats() const {
    size_t u = 0;
    for (const auto& kv : cache_) u += kv.second.frontier_nodes;
    return {cache_.size(), hits_, misses_, u};
  }

 private:
  struct Set {
    std::vector<uint64_t> items;                    // packed (prod, dot, origin)
    std::vector<std::pair<int, int>> waiting;       // (nonterminal awaited, item index), sorted
    CfgGrammar::ByteSet expect{};                   // bytes some item can scan
    bool popped = false;                            // stackless mode: an item completed past the frame
  };
  using Sets = std::vector<Set>;
  struct Scratch {                      // per-thread state of close()
    std::vector<uint32_t> predicted;    // stamp per nonterminal
    uint32_t stamp = 0;
    explicit Scratch(size_t nnt = 0) : predicted(nnt, 0) {}
  };
  struct Frontier {                      // a trie subtree whose fate depends on the stack
    int32_t node;                        // flat-trie node index (its subtree is [node, end))
    std::string prefix;                  // bytes from the root to node's parent
  };
  struct Entry {
    Bitset accept;                       // allowed whatever the stack is
    std::vector<Frontier> frontier;      // subtrees that need the real state
    size_t frontier_nodes = 0;           // total trie nodes under the frontier (a size measure)
  };
  void walk_real(const VocabTrie& vocab, int32_t begin, int32_t end, size_t base, Bitset& out);
  // Builds S[to] by scanning byte b from S[from]; false if no item can scan it.
  bool step_into(Sets& S, size_t from, unsigned char b, size_t to, Scratch& sc);
  void close(Sets& S, size_t pos, std::vector<uint64_t>& seeds, Scratch& sc);
  const Entry& entry_for(const VocabTrie& vocab);

  std::shared_ptr<const CfgGrammar> g_;
  std::vector<Set> sets_;   // pool; sets_[0..size_) are live
  size_t size_ = 0;
  size_t max_set_items_;
  std::map<std::vector<uint64_t>, Entry> cache_;
  uint64_t cache_vocab_uid_ = 0;      // VocabTrie::uid() of the vocabulary the cache entries belong to
  size_t hits_ = 0, misses_ = 0;
  Scratch scratch_;                  // the main thread's close() scratch
  int threads_ = 1;
  std::vector<uint64_t> seen_;       // scratch (sorted-insert free hash table)
};

}  // namespace cd
