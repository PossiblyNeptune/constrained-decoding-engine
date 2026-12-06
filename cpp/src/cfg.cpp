#include "cd/cfg.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <stdexcept>

namespace cd {
namespace {
// item packing: prod 24 bits | dot 16 bits | origin 24 bits
constexpr uint64_t kMaxProd = (1u << 24), kMaxDot = (1u << 16), kMaxPos = (1u << 24) - 1;
constexpr uint32_t kSentinel = 0xFFFFFF;  // stackless mode: origin meaning "somewhere below this frame"
inline uint64_t pack(uint64_t p, uint64_t d, uint64_t o) { return (p << 40) | (d << 24) | o; }
inline uint32_t prod_of(uint64_t it) { return static_cast<uint32_t>(it >> 40); }
inline uint32_t dot_of(uint64_t it) { return static_cast<uint32_t>((it >> 24) & 0xFFFF); }
inline uint32_t org_of(uint64_t it) { return static_cast<uint32_t>(it & 0xFFFFFF); }
inline bool has(const CfgGrammar::ByteSet& s, unsigned char b) { return (s[b >> 6] >> (b & 63)) & 1; }

// Open-addressing hash set of item keys, cleared cheaply per close().
struct ItemSet {
  std::vector<uint64_t> table;
  size_t count = 0;
  void reset(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2) cap <<= 1;
    table.assign(cap, ~uint64_t{0});
    count = 0;
  }
  bool insert(uint64_t k) {  // true if newly added
    if ((count + 1) * 2 > table.size()) grow();
    size_t mask = table.size() - 1, i = (k * 0x9E3779B97F4A7C15ull) >> 20 & mask;
    while (table[i] != ~uint64_t{0}) {
      if (table[i] == k) return false;
      i = (i + 1) & mask;
    }
    table[i] = k;
    ++count;
    return true;
  }
  void grow() {
    std::vector<uint64_t> old;
    old.swap(table);
    table.assign(old.size() * 2, ~uint64_t{0});
    count = 0;
    for (uint64_t k : old)
      if (k != ~uint64_t{0}) insert(k);
  }
};
}  // namespace

CfgGrammar::CfgGrammar(std::vector<int> l, std::vector<std::vector<int>> r,
                       std::vector<std::vector<int>> class_members, std::vector<char> nl, int st)
    : lhs(std::move(l)), rhs(std::move(r)), nullable(std::move(nl)), start(st) {
  if (lhs.size() != rhs.size()) throw std::invalid_argument("lhs/rhs size mismatch");
  if (lhs.size() >= kMaxProd) throw std::invalid_argument("too many productions");
  const int nnt = static_cast<int>(nullable.size());
  if (start < 0 || start >= nnt) throw std::invalid_argument("bad start symbol");
  for (const auto& m : class_members) {
    ByteSet s{};
    for (int b : m) {
      if (b < 0 || b > 255) throw std::invalid_argument("class byte out of range");
      s[b >> 6] |= uint64_t{1} << (b & 63);
    }
    classes.push_back(s);
  }
  by_lhs.assign(nnt, {});
  for (size_t p = 0; p < lhs.size(); ++p) {
    if (lhs[p] < 0 || lhs[p] >= nnt) throw std::invalid_argument("bad lhs");
    if (rhs[p].size() >= kMaxDot) throw std::invalid_argument("production too long");
    for (int s : rhs[p])
      if (s >= nnt || -s - 1 >= static_cast<int>(classes.size()))
        throw std::invalid_argument("bad symbol in production");
    by_lhs[lhs[p]].push_back(static_cast<int>(p));
  }
}

CfgMatcher::CfgMatcher(std::shared_ptr<const CfgGrammar> g, size_t max_set_items)
    : g_(std::move(g)), max_set_items_(max_set_items) {
  scratch_ = Scratch(static_cast<size_t>(g_->num_nonterminals()));
  threads_ = static_cast<int>(std::max(1u, std::min(4u, std::thread::hardware_concurrency())));
  reset();
}

void CfgMatcher::reset() {
  sets_.resize(1);
  size_ = 1;
  std::vector<uint64_t> seeds;
  for (int p : g_->by_lhs[g_->start]) seeds.push_back(pack(p, 0, 0));
  close(sets_, 0, seeds, scratch_);
}

void CfgMatcher::close(Sets& S, size_t pos, std::vector<uint64_t>& seeds, Scratch& sc) {
  if (pos >= kMaxPos) throw std::length_error("input too long for the Earley matcher");
  const CfgGrammar& g = *g_;
  Set& cur = S[pos];
  cur.popped = false;
  cur.items.clear();
  cur.waiting.clear();
  cur.expect = {};
  static thread_local ItemSet seen;
  seen.reset(seeds.size() * 2 + 16);
  ++sc.stamp;
  if (sc.stamp == 0) { std::fill(sc.predicted.begin(), sc.predicted.end(), 0); sc.stamp = 1; }

  auto add = [&](uint64_t it) {
    if (seen.insert(it)) {
      cur.items.push_back(it);
      if (cur.items.size() > max_set_items_) throw std::length_error("Earley set too large (grammar too ambiguous?)");
    }
  };
  for (uint64_t it : seeds) add(it);
  for (size_t w = 0; w < cur.items.size(); ++w) {
    const uint64_t it = cur.items[w];
    const uint32_t prod = prod_of(it), dot = dot_of(it), org = org_of(it);
    const auto& rhs = g.rhs[prod];
    if (dot == rhs.size()) {
      if (org == kSentinel) {
        cur.popped = true;  // stackless mode: completing here would pop into the parent frame
      } else if (org < pos) {  // completion; origin == pos only arises from nullable symbols (handled below)
        const int lhs = g.lhs[prod];
        const auto& wt = S[org].waiting;
        auto lo = std::lower_bound(wt.begin(), wt.end(), std::make_pair(lhs, -1));
        for (; lo != wt.end() && lo->first == lhs; ++lo) {
          const uint64_t it2 = S[org].items[lo->second];
          add(pack(prod_of(it2), dot_of(it2) + 1, org_of(it2)));
        }
      }
      continue;
    }
    const int sym = rhs[dot];
    if (sym < 0) {
      const auto& cls = g.classes[-sym - 1];
      for (int k = 0; k < 4; ++k) cur.expect[k] |= cls[k];
      continue;
    }
    if (g.nullable[sym]) add(pack(prod, dot + 1, org));  // Aycock-Horspool
    if (sc.predicted[sym] != sc.stamp) {
      sc.predicted[sym] = sc.stamp;
      for (int k : g.by_lhs[sym]) add(pack(k, 0, pos));
    }
  }
  for (size_t i = 0; i < cur.items.size(); ++i) {
    const uint64_t it = cur.items[i];
    const auto& rhs = g.rhs[prod_of(it)];
    if (dot_of(it) < rhs.size() && rhs[dot_of(it)] >= 0)
      cur.waiting.emplace_back(rhs[dot_of(it)], static_cast<int>(i));
  }
  std::sort(cur.waiting.begin(), cur.waiting.end());
}

bool CfgMatcher::step_into(Sets& S, size_t from, unsigned char b, size_t to, Scratch& sc) {
  const CfgGrammar& g = *g_;
  if (!has(S[from].expect, b)) return false;
  static thread_local std::vector<uint64_t> seeds;  // reused: avoids an allocation per trie node
  seeds.clear();
  for (uint64_t it : S[from].items) {
    const auto& rhs = g.rhs[prod_of(it)];
    const uint32_t d = dot_of(it);
    if (d < rhs.size() && rhs[d] < 0 && has(g.classes[-rhs[d] - 1], b))
      seeds.push_back(pack(prod_of(it), d + 1, org_of(it)));
  }
  if (S.size() <= to) S.resize(to + 1);
  close(S, to, seeds, sc);
  return true;
}

bool CfgMatcher::feed(const std::string& data) {
  size_t cur = size_;
  for (unsigned char b : data) {
    if (!step_into(sets_, cur - 1, b, cur, scratch_)) { return false; }  // sets beyond size_ are scratch only
    ++cur;
  }
  size_ = cur;
  return true;
}

bool CfgMatcher::accepting() const {
  const CfgGrammar& g = *g_;
  for (uint64_t it : sets_[size_ - 1].items) {
    const uint32_t p = prod_of(it);
    if (g.lhs[p] == g.start && dot_of(it) == g.rhs[p].size() && org_of(it) == 0) return true;
  }
  return false;
}

void CfgMatcher::walk_real(const VocabTrie& vocab, int32_t begin, int32_t end, size_t base, Bitset& out) {
  const auto& flat = vocab.flat();
  int32_t i = begin;
  while (i < end) {
    const auto& node = flat.nodes[i];
    const size_t at = base + node.depth - 1;  // set index this node's byte builds
    if (!step_into(sets_, at - 1, static_cast<unsigned char>(node.byte), at, scratch_)) {
      i = node.end;
      continue;
    }
    for (int32_t t = node.tok_begin; t < flat.nodes[i + 1].tok_begin; ++t) set_bit(out, flat.tok_ids[t]);
    ++i;
  }
}

Bitset CfgMatcher::mask(const VocabTrie& vocab) {
  Bitset out = make_bitset(vocab.vocab_size());
  walk_real(vocab, 1, static_cast<int32_t>(vocab.flat().nodes.size()) - 1, size_, out);
  return out;
}

const CfgMatcher::Entry& CfgMatcher::entry_for(const VocabTrie& vocab) {
  if (cache_vocab_uid_ != vocab.uid() || cache_.size() > 4096) {
    cache_.clear();
    cache_vocab_uid_ = vocab.uid();
  }
  std::vector<uint64_t> key;
  key.reserve(sets_[size_ - 1].items.size());
  // The stackless walk treats items that began at this very position (origin == frame) differently from older
  // ones, so that bit is part of the key; without it two different states can share one wrong entry.
  const uint32_t frame_pos = static_cast<uint32_t>(size_ - 1);
  for (uint64_t it : sets_[size_ - 1].items)
    key.push_back((((static_cast<uint64_t>(prod_of(it)) << 16) | dot_of(it)) << 1) | (org_of(it) == frame_pos ? 1u : 0u));
  std::sort(key.begin(), key.end());
  key.erase(std::unique(key.begin(), key.end()), key.end());
  auto found = cache_.find(key);
  if (found != cache_.end()) {
    ++hits_;
    return found->second;
  }
  ++misses_;
  // Stackless walk: the start set keeps every item but with the sentinel origin.
  Sets S(2);
  {
    std::vector<uint64_t> seeds;
    // Items that began at this very position (dot 0, or advanced over a nullable symbol) are inside the
    // frame: give them origin 0 so their completions are resolved normally. Everything older is "below
    // the frame": sentinel origin, whose completion is only flagged (see close()).
    const uint32_t frame = static_cast<uint32_t>(size_ - 1);
    for (uint64_t it : sets_[size_ - 1].items)
      seeds.push_back(pack(prod_of(it), dot_of(it), org_of(it) == frame ? 0 : kSentinel));
    close(S, 0, seeds, scratch_);
  }
  Entry e;
  e.accept = make_bitset(vocab.vocab_size());
  const auto& flat = vocab.flat();
  const int32_t n = static_cast<int32_t>(flat.nodes.size()) - 1;
  // The first-byte subtrees of the trie are independent: each worker walks whole subtrees with its own copy
  // of the (tiny) start sets, its own scratch and its own partial result; the partials are merged afterwards.
  std::vector<std::pair<int32_t, int32_t>> ranges;
  for (int32_t i = 1; i < n; i = flat.nodes[i].end) ranges.emplace_back(i, flat.nodes[i].end);
  struct Part {
    Bitset accept;
    std::vector<Frontier> frontier;
    size_t frontier_nodes = 0;
  };
  const size_t nthreads = (n < 20000) ? 1 : std::min<size_t>(static_cast<size_t>(threads_), ranges.size());
  std::vector<Part> parts(std::max<size_t>(nthreads, 1));
  std::atomic<size_t> next{0};
  std::exception_ptr failure;
  std::mutex failure_mu;
  auto work = [&](size_t wid) {
    try {
      Part& part = parts[wid];
      part.accept = make_bitset(vocab.vocab_size());
      Sets W = S;
      Scratch sc(static_cast<size_t>(g_->num_nonterminals()));
      std::string path(static_cast<size_t>(flat.max_depth) + 2, '\0');  // path[d] = byte at depth d
      for (size_t r = next.fetch_add(1); r < ranges.size(); r = next.fetch_add(1)) {
        int32_t i = ranges[r].first;
        const int32_t stop = ranges[r].second;
        while (i < stop) {
          const auto& node = flat.nodes[i];
          const size_t d = static_cast<size_t>(node.depth);
          path[d] = static_cast<char>(node.byte);
          if (!step_into(W, d - 1, static_cast<unsigned char>(node.byte), d, sc)) {
            i = node.end;  // dead without ever popping: no stack can revive it
            continue;
          }
          if (W[d].popped) {  // the stack decides everything at and below this node: leave it to the real state
            part.frontier.push_back({i, path.substr(1, d - 1)});
            part.frontier_nodes += static_cast<size_t>(node.end - i);
            i = node.end;
            continue;
          }
          for (int32_t t = node.tok_begin; t < flat.nodes[i + 1].tok_begin; ++t) set_bit(part.accept, flat.tok_ids[t]);
          ++i;
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(failure_mu);
      if (!failure) failure = std::current_exception();
      next.store(ranges.size());
    }
  };
  if (nthreads <= 1) {
    work(0);
  } else {
    std::vector<std::thread> pool;
    for (size_t t = 1; t < nthreads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();
  }
  if (failure) std::rethrow_exception(failure);
  for (Part& p : parts) {
    if (p.accept.empty()) continue;
    for (size_t w = 0; w < e.accept.size(); ++w) e.accept[w] |= p.accept[w];
    for (auto& f : p.frontier) e.frontier.push_back(std::move(f));
    e.frontier_nodes += p.frontier_nodes;
  }
  std::sort(e.frontier.begin(), e.frontier.end(), [](const Frontier& a, const Frontier& b) { return a.node < b.node; });
  return cache_.emplace(std::move(key), std::move(e)).first->second;
}

Bitset CfgMatcher::mask_cached(const VocabTrie& vocab) {
  const Entry& e = entry_for(vocab);
  Bitset out = e.accept;
  const auto& flat = vocab.flat();
  for (const Frontier& f : e.frontier) {
    size_t at = size_ - 1;
    bool ok = true;
    for (unsigned char b : f.prefix) {
      if (!step_into(sets_, at, b, at + 1, scratch_)) { ok = false; break; }
      ++at;
    }
    if (ok) walk_real(vocab, f.node, flat.nodes[f.node].end, size_, out);
  }
  return out;
}

}  // namespace cd
