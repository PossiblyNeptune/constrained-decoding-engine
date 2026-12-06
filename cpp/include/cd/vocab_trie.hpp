#pragma once
// Trie over the tokenizer vocabulary (tokens as raw byte strings).
// If a token's prefix already kills the automaton, every token below that
// trie node is illegal, so whole branches are skipped during mask building.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cd {

class VocabTrie {
 public:
  struct Node {
    std::vector<std::pair<unsigned char, int>> children;
    std::vector<int32_t> token_ids;  // tokens whose bytes end exactly here
  };

  // Flat depth-first (preorder) layout of the same trie, built once. Node i's whole
  // subtree is the contiguous range [i, end), so a dead branch is skipped with one jump
  // and traversal is a cache-friendly linear scan. Index 0 is the root (never visited).
  struct FlatNode {
    int32_t end;        // one past the last node of this node's subtree
    int32_t tok_begin;  // tokens ending at this node: tok_ids[tok_begin .. next.tok_begin)
    int32_t depth;      // number of bytes from the root (>= 1 for non-root nodes)
    int32_t byte;       // the edge byte leading into this node
  };
  struct Flat {
    std::vector<FlatNode> nodes;    // nodes.size() == trie node count + 1 (sentinel at back)
    std::vector<int32_t> tok_ids;
    int max_depth = 0;
  };

  explicit VocabTrie(const std::vector<std::string>& tokens);
  const Flat& flat() const { return flat_; }

  const Node& node(int i) const { return nodes_[i]; }
  int root() const { return 0; }
  int vocab_size() const { return vocab_size_; }
  // Process-unique id of this trie instance (never reused, unlike its address); lets caches tell tries apart.
  uint64_t uid() const { return uid_; }
  const std::vector<std::string>& tokens() const { return tokens_; }

 private:
  std::vector<Node> nodes_;
  Flat flat_;
  std::vector<std::string> tokens_;
  int vocab_size_ = 0;
  uint64_t uid_ = 0;
};

}  // namespace cd
