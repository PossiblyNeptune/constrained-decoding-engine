#include "cd/mask.hpp"

#include <string>
#include <utility>

namespace cd {

int advance(const Dfa& dfa, int state, const std::string& token) {
  for (unsigned char c : token) {
    state = dfa.step(state, c);
    if (state == Dfa::kDead) return Dfa::kDead;
  }
  return state;
}

bool accepts(const Dfa& dfa, const std::string& text) {
  return dfa.accepting(advance(dfa, dfa.start(), text));
}

Bitset naive_mask(const Dfa& dfa, int state, const VocabTrie& vocab) {
  Bitset mask = make_bitset(vocab.vocab_size());
  const auto& toks = vocab.tokens();
  for (int id = 0; id < vocab.vocab_size(); ++id) {
    // Empty tokens are never allowed (they would make no progress).
    if (!toks[id].empty() && advance(dfa, state, toks[id]) != Dfa::kDead)
      set_bit(mask, id);
  }
  return mask;
}

Bitset trie_mask_tree(const Dfa& dfa, int state, const VocabTrie& vocab) {
  Bitset mask = make_bitset(vocab.vocab_size());
  std::vector<std::pair<int, int>> stack;  // (trie node, dfa state)
  stack.emplace_back(vocab.root(), state);
  while (!stack.empty()) {
    auto [n, s] = stack.back();
    stack.pop_back();
    const auto& node = vocab.node(n);
    if (n != vocab.root())
      for (int id : node.token_ids) set_bit(mask, id);
    for (const auto& [byte, child] : node.children) {
      int ns = dfa.step(s, byte);
      if (ns != Dfa::kDead) stack.emplace_back(child, ns);
    }
  }
  return mask;
}

Bitset trie_mask(const Dfa& dfa, int state, const VocabTrie& vocab) {
  Bitset mask = make_bitset(vocab.vocab_size());
  const auto& f = vocab.flat();
  const int n = static_cast<int>(f.nodes.size()) - 1;  // last entry is a sentinel
  std::vector<int> st(static_cast<size_t>(f.max_depth) + 1);
  st[0] = state;
  int i = 1;
  while (i < n) {
    const VocabTrie::FlatNode& node = f.nodes[static_cast<size_t>(i)];
    int s = dfa.step(st[static_cast<size_t>(node.depth) - 1], static_cast<unsigned char>(node.byte));
    if (s == Dfa::kDead) {
      i = node.end;  // skip the whole dead subtree
      continue;
    }
    st[static_cast<size_t>(node.depth)] = s;
    int32_t tb = node.tok_begin, te = f.nodes[static_cast<size_t>(i) + 1].tok_begin;
    for (int32_t k = tb; k < te; ++k) set_bit(mask, f.tok_ids[static_cast<size_t>(k)]);
    ++i;
  }
  return mask;
}

}  // namespace cd
