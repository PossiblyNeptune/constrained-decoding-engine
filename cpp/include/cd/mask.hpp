#pragma once
// Token masks as packed bitsets: bit i set => token i is allowed.
#include <cstdint>
#include <string>
#include <vector>

#include "cd/dfa.hpp"
#include "cd/vocab_trie.hpp"

namespace cd {

using Bitset = std::vector<uint64_t>;

inline Bitset make_bitset(int n) { return Bitset((n + 63) / 64, 0); }
inline void set_bit(Bitset& b, int i) { b[i >> 6] |= (uint64_t{1} << (i & 63)); }
inline bool get_bit(const Bitset& b, int i) { return (b[i >> 6] >> (i & 63)) & 1; }

// Baseline: test every token against the DFA. O(vocab * token_len).
Bitset naive_mask(const Dfa& dfa, int state, const VocabTrie& vocab);

// Walks the flat (preorder) vocabulary trie, skipping dead subtrees with one jump.
Bitset trie_mask(const Dfa& dfa, int state, const VocabTrie& vocab);

// Same result via the pointer-style tree (earlier implementation). Kept so benchmarks
// can compare the two layouts; not used on the hot path.
Bitset trie_mask_tree(const Dfa& dfa, int state, const VocabTrie& vocab);

// Advance the DFA through all bytes of a token. Returns Dfa::kDead on failure.
int advance(const Dfa& dfa, int state, const std::string& token);

// True if the whole string leads from the start state to an accepting state.
bool accepts(const Dfa& dfa, const std::string& text);

}  // namespace cd
