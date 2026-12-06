#include "cd/vocab_trie.hpp"

#include <atomic>

#include <algorithm>

namespace cd {

VocabTrie::VocabTrie(const std::vector<std::string>& tokens)
    : tokens_(tokens), vocab_size_(static_cast<int>(tokens.size())) {
  static std::atomic<uint64_t> next_uid{1};
  uid_ = next_uid.fetch_add(1);
  nodes_.emplace_back();
  for (int id = 0; id < vocab_size_; ++id) {
    int cur = 0;
    for (unsigned char c : tokens[id]) {
      int next = -1;
      for (auto& [b, child] : nodes_[cur].children) {
        if (b == c) { next = child; break; }
      }
      if (next < 0) {
        next = static_cast<int>(nodes_.size());
        nodes_.emplace_back();
        nodes_[cur].children.emplace_back(c, next);
      }
      cur = next;
    }
    nodes_[cur].token_ids.push_back(id);
  }

  // Build the flat preorder layout (children visited in byte order, deterministic).
  for (auto& n : nodes_) std::sort(n.children.begin(), n.children.end());
  flat_.nodes.reserve(nodes_.size() + 1);
  struct Frame { int node; size_t next_child; size_t flat_index; };
  std::vector<Frame> stack;
  flat_.nodes.push_back({0, 0, 0, 0});  // root
  stack.push_back({0, 0, 0});
  while (!stack.empty()) {
    Frame& f = stack.back();
    const Node& n = nodes_[static_cast<size_t>(f.node)];
    if (f.next_child < n.children.size()) {
      auto [byte, child] = n.children[f.next_child++];
      size_t idx = flat_.nodes.size();
      int depth = static_cast<int>(stack.size());
      if (depth > flat_.max_depth) flat_.max_depth = depth;
      FlatNode fn;
      fn.end = 0;
      fn.tok_begin = static_cast<int32_t>(flat_.tok_ids.size());
      fn.depth = depth;
      fn.byte = byte;
      for (int32_t id : nodes_[static_cast<size_t>(child)].token_ids) flat_.tok_ids.push_back(id);
      flat_.nodes.push_back(fn);
      stack.push_back({child, 0, idx});
    } else {
      flat_.nodes[f.flat_index].end = static_cast<int32_t>(flat_.nodes.size());
      stack.pop_back();
    }
  }
  // Sentinel so tok_begin[i + 1] is always valid.
  flat_.nodes.push_back({static_cast<int32_t>(flat_.nodes.size()),
                         static_cast<int32_t>(flat_.tok_ids.size()), 0, 0});
}

}  // namespace cd
