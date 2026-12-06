#include "cd/regex.hpp"

#include <algorithm>
#include <bitset>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cd {
namespace {

using ByteSet = std::bitset<256>;

// ---------------------------------------------------------------- AST ------
struct Node {
  enum Type { kEmpty, kSet, kCat, kAlt, kStar, kPlus, kOpt, kRepeat } type = kEmpty;
  ByteSet set;
  std::vector<std::unique_ptr<Node>> kids;
  int lo = 0, hi = 0;  // kRepeat; hi == -1 means unbounded
};
using NodeP = std::unique_ptr<Node>;

NodeP make(Node::Type t) {
  auto n = std::make_unique<Node>();
  n->type = t;
  return n;
}

ByteSet single(unsigned char c) {
  ByteSet s;
  s.set(c);
  return s;
}

ByteSet range_set(int lo, int hi) {
  ByteSet s;
  for (int b = lo; b <= hi; ++b) s.set(static_cast<size_t>(b));
  return s;
}

// ------------------------------------------------------------- parser ------
class Parser {
 public:
  Parser(const std::string& s, int max_repeat) : s_(s), max_repeat_(max_repeat) {}

  NodeP parse() {
    if (s_.size() > (1u << 20)) fail("pattern too long");
    NodeP n = parse_alt();
    if (!eof()) fail("unmatched ')'");
    return n;
  }

 private:
  const std::string& s_;
  size_t pos_ = 0;
  int max_repeat_;
  int depth_ = 0;

  [[noreturn]] void fail(const std::string& msg) const {
    throw std::invalid_argument("regex: " + msg + " (at position " + std::to_string(pos_) + ")");
  }
  bool eof() const { return pos_ >= s_.size(); }
  unsigned char peek() const { return static_cast<unsigned char>(s_[pos_]); }

  NodeP parse_alt() {
    std::vector<NodeP> alts;
    alts.push_back(parse_cat());
    while (!eof() && peek() == '|') {
      ++pos_;
      alts.push_back(parse_cat());
    }
    if (alts.size() == 1) return std::move(alts[0]);
    auto n = make(Node::kAlt);
    n->kids = std::move(alts);
    return n;
  }

  NodeP parse_cat() {
    auto n = make(Node::kCat);
    while (!eof() && peek() != '|' && peek() != ')') n->kids.push_back(parse_repeat());
    if (n->kids.empty()) return make(Node::kEmpty);
    if (n->kids.size() == 1) return std::move(n->kids[0]);
    return n;
  }

  NodeP parse_repeat() {
    NodeP atom = parse_atom();
    int stacked = 0;
    while (!eof()) {
      unsigned char c = peek();
      NodeP r;
      if (c == '*') {
        ++pos_;
        r = make(Node::kStar);
      } else if (c == '+') {
        ++pos_;
        r = make(Node::kPlus);
      } else if (c == '?') {
        ++pos_;
        r = make(Node::kOpt);
      } else if (c == '{') {
        size_t save = pos_;
        int lo = 0, hi = 0;
        if (!parse_braces(lo, hi)) {
          pos_ = save;  // not a quantifier: '{' is a literal, handled by parse_atom
          break;
        }
        r = make(Node::kRepeat);
        r->lo = lo;
        r->hi = hi;
      } else {
        break;
      }
      if (++stacked > 32) fail("too many stacked quantifiers");
      // A '?' right after a quantifier makes it lazy; under full-match semantics lazy and
      // greedy accept the same language, so just consume it.
      if (!eof() && peek() == '?') ++pos_;
      // A '+' right after a quantifier would be a possessive quantifier.
      if (!eof() && peek() == '+') fail("possessive quantifiers are not supported");
      r->kids.push_back(std::move(atom));
      atom = std::move(r);
    }
    return atom;
  }

  // Parses {n}, {n,}, {n,m}, {,m}. Returns false (without throwing) if malformed.
  bool parse_braces(int& lo, int& hi) {
    ++pos_;  // '{'
    auto read_int = [&](int& out) -> bool {
      size_t start = pos_;
      long v = 0;
      while (!eof() && peek() >= '0' && peek() <= '9') {
        v = std::min(v * 10 + (peek() - '0'), 1000000000L);  // saturate; checked below
        ++pos_;
      }
      out = static_cast<int>(v);
      return pos_ > start;
    };
    bool has_lo = read_int(lo);
    if (eof()) return false;
    if (peek() == '}') {
      if (!has_lo) return false;
      ++pos_;
      hi = lo;
    } else if (peek() == ',') {
      ++pos_;
      bool has_hi = read_int(hi);
      if (eof() || peek() != '}') return false;
      ++pos_;
      if (!has_lo && !has_hi) return false;
      if (!has_lo) lo = 0;
      if (!has_hi) hi = -1;
    } else {
      return false;
    }
    if (lo > max_repeat_ || hi > max_repeat_) fail("repeat count exceeds max_repeat");
    if (hi != -1 && lo > hi) fail("min repeat greater than max repeat");
    return true;
  }

  NodeP set_node(const ByteSet& s) {
    auto n = make(Node::kSet);
    n->set = s;
    return n;
  }

  NodeP parse_atom() {
    unsigned char c = peek();
    switch (c) {
      case '(': {
        ++pos_;
        if (++depth_ > 200) fail("groups nested too deeply");
        if (!eof() && peek() == '?') {
          ++pos_;
          if (eof() || peek() != ':') fail("unsupported group syntax (only (?:...) allowed)");
          ++pos_;
        }
        NodeP inner = parse_alt();
        if (eof() || peek() != ')') fail("missing ')'");
        ++pos_;
        --depth_;
        return inner;
      }
      case '[':
        return parse_class();
      case '.': {
        ++pos_;
        ByteSet s;
        s.set();
        s.reset('\n');
        return set_node(s);
      }
      case '\\': {
        ++pos_;
        ByteSet s;
        int one = -1;
        parse_escape(s, one);
        return set_node(s);
      }
      case '^':
      case '$':
        fail("anchors are not supported (matching is always full-match)");
      case '*':
      case '+':
      case '?':
        fail("nothing to repeat");
      default:
        break;
    }
    // Literal. A multi-byte UTF-8 character is one atom so quantifiers apply to all of it.
    int len = 1;
    if (c >= 0xC0 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) len = 3;
    else if (c >= 0xF0 && c <= 0xF7) len = 4;
    else if (c >= 0x80) fail("invalid UTF-8 in pattern");
    if (pos_ + static_cast<size_t>(len) > s_.size()) fail("truncated UTF-8 in pattern");
    if (len == 1) {
      ++pos_;
      return set_node(single(c));
    }
    auto cat = make(Node::kCat);
    for (int i = 0; i < len; ++i) {
      unsigned char b = static_cast<unsigned char>(s_[pos_ + static_cast<size_t>(i)]);
      if (i > 0 && (b & 0xC0) != 0x80) fail("invalid UTF-8 in pattern");
      cat->kids.push_back(set_node(single(b)));
    }
    pos_ += static_cast<size_t>(len);
    return cat;
  }

  static int hexval(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }

  // Called after the backslash was consumed. Sets `out`; `one` is the byte value if
  // the escape denotes a single byte, else -1 (a class like \d).
  void parse_escape(ByteSet& out, int& one) {
    if (eof()) fail("trailing backslash");
    unsigned char c = peek();
    ++pos_;
    one = -1;
    switch (c) {
      case 'd': out = range_set('0', '9'); return;
      case 'D': out = ~range_set('0', '9'); return;
      case 'w': {
        ByteSet w = range_set('a', 'z') | range_set('A', 'Z') | range_set('0', '9');
        w.set('_');
        out = w;
        return;
      }
      case 'W': {
        ByteSet w = range_set('a', 'z') | range_set('A', 'Z') | range_set('0', '9');
        w.set('_');
        out = ~w;
        return;
      }
      case 's': {
        ByteSet s;
        for (char ch : std::string(" \t\n\r\f\v")) s.set(static_cast<unsigned char>(ch));
        out = s;
        return;
      }
      case 'S': {
        ByteSet s;
        for (char ch : std::string(" \t\n\r\f\v")) s.set(static_cast<unsigned char>(ch));
        out = ~s;
        return;
      }
      case 'n': one = '\n'; break;
      case 't': one = '\t'; break;
      case 'r': one = '\r'; break;
      case 'f': one = '\f'; break;
      case 'v': one = '\v'; break;
      case 'x': {
        if (pos_ + 2 > s_.size()) fail("incomplete \\x escape");
        int h = hexval(static_cast<unsigned char>(s_[pos_]));
        int l = hexval(static_cast<unsigned char>(s_[pos_ + 1]));
        if (h < 0 || l < 0) fail("invalid \\x escape");
        pos_ += 2;
        one = h * 16 + l;
        break;
      }
      default:
        if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
          fail(std::string("unsupported escape \\") + static_cast<char>(c));
        if (c >= 0x80) fail("non-ASCII character after backslash is not supported");
        one = c;  // escaped punctuation is literal
        break;
    }
    out = single(static_cast<unsigned char>(one));
  }

  NodeP parse_class() {
    ++pos_;  // '['
    bool negate = false;
    if (!eof() && peek() == '^') {
      negate = true;
      ++pos_;
    }
    ByteSet set;
    bool first = true;
    while (true) {
      if (eof()) fail("missing ']'");
      unsigned char c = peek();
      if (c == ']' && !first) {
        ++pos_;
        break;
      }
      first = false;
      int lo_byte = -1;
      ByteSet item;
      class_item(item, lo_byte);
      if (lo_byte >= 0 && pos_ + 1 < s_.size() && peek() == '-' &&
          static_cast<unsigned char>(s_[pos_ + 1]) != ']') {
        ++pos_;  // '-'
        ByteSet item2;
        int hi_byte = -1;
        class_item(item2, hi_byte);
        if (hi_byte < 0) fail("invalid range in character class");
        if (lo_byte > hi_byte) fail("bad character range");
        set |= range_set(lo_byte, hi_byte);
      } else {
        set |= item;
      }
    }
    if (negate) set = ~set;
    return set_node(set);
  }

  void class_item(ByteSet& out, int& one) {
    unsigned char c = peek();
    if (c == '\\') {
      ++pos_;
      parse_escape(out, one);
      return;
    }
    if (c >= 0x80) fail("non-ASCII characters inside [...] are not supported");
    ++pos_;
    one = c;
    out = single(c);
  }
};

// --------------------------------------------------------------- NFA -------
struct Nfa {
  struct State {
    std::vector<int> eps;
    std::vector<std::pair<int, int>> edges;  // (set index, target)
  };
  std::vector<State> st;
  std::vector<ByteSet> sets;
  std::map<std::string, int> set_idx;
  int max_states;

  explicit Nfa(int cap) : max_states(cap) {}

  int new_state() {
    if (static_cast<int>(st.size()) >= max_states)
      throw std::invalid_argument("regex: pattern too large (NFA state limit)");
    st.emplace_back();
    return static_cast<int>(st.size()) - 1;
  }
  int intern(const ByteSet& s) {
    std::string key = s.to_string();
    auto it = set_idx.find(key);
    if (it != set_idx.end()) return it->second;
    sets.push_back(s);
    set_idx[key] = static_cast<int>(sets.size()) - 1;
    return static_cast<int>(sets.size()) - 1;
  }
  void eps(int a, int b) { st[static_cast<size_t>(a)].eps.push_back(b); }
};

struct Frag {
  int start, accept;
};

Frag build(Nfa& nfa, const Node& n, int depth) {
  if (depth > 2000) throw std::invalid_argument("regex: pattern nested too deeply");
  switch (n.type) {
    case Node::kEmpty: {
      int s = nfa.new_state(), e = nfa.new_state();
      nfa.eps(s, e);
      return {s, e};
    }
    case Node::kSet: {
      int s = nfa.new_state(), e = nfa.new_state();
      nfa.st[static_cast<size_t>(s)].edges.emplace_back(nfa.intern(n.set), e);
      return {s, e};
    }
    case Node::kCat: {
      Frag first = build(nfa, *n.kids[0], depth + 1);
      int last = first.accept;
      for (size_t i = 1; i < n.kids.size(); ++i) {
        Frag f = build(nfa, *n.kids[i], depth + 1);
        nfa.eps(last, f.start);
        last = f.accept;
      }
      return {first.start, last};
    }
    case Node::kAlt: {
      int s = nfa.new_state(), e = nfa.new_state();
      for (const auto& k : n.kids) {
        Frag f = build(nfa, *k, depth + 1);
        nfa.eps(s, f.start);
        nfa.eps(f.accept, e);
      }
      return {s, e};
    }
    case Node::kStar: {
      int s = nfa.new_state(), e = nfa.new_state();
      Frag f = build(nfa, *n.kids[0], depth + 1);
      nfa.eps(s, f.start);
      nfa.eps(s, e);
      nfa.eps(f.accept, f.start);
      nfa.eps(f.accept, e);
      return {s, e};
    }
    case Node::kPlus: {
      int s = nfa.new_state(), e = nfa.new_state();
      Frag f = build(nfa, *n.kids[0], depth + 1);
      nfa.eps(s, f.start);
      nfa.eps(f.accept, f.start);
      nfa.eps(f.accept, e);
      return {s, e};
    }
    case Node::kOpt: {
      int s = nfa.new_state(), e = nfa.new_state();
      Frag f = build(nfa, *n.kids[0], depth + 1);
      nfa.eps(s, f.start);
      nfa.eps(s, e);
      nfa.eps(f.accept, e);
      return {s, e};
    }
    case Node::kRepeat: {
      // x{lo,hi} = x^lo followed by (hi-lo) copies of x?   (or x* if unbounded)
      int s = nfa.new_state();
      int last = s;
      for (int i = 0; i < n.lo; ++i) {
        Frag f = build(nfa, *n.kids[0], depth + 1);
        nfa.eps(last, f.start);
        last = f.accept;
      }
      if (n.hi == -1) {
        int ss = nfa.new_state(), ee = nfa.new_state();
        Frag f = build(nfa, *n.kids[0], depth + 1);
        nfa.eps(ss, f.start);
        nfa.eps(ss, ee);
        nfa.eps(f.accept, f.start);
        nfa.eps(f.accept, ee);
        nfa.eps(last, ss);
        last = ee;
      } else {
        for (int i = n.lo; i < n.hi; ++i) {
          int ss = nfa.new_state(), ee = nfa.new_state();
          Frag f = build(nfa, *n.kids[0], depth + 1);
          nfa.eps(ss, f.start);
          nfa.eps(ss, ee);
          nfa.eps(f.accept, ee);
          nfa.eps(last, ss);
          last = ee;
        }
      }
      return {s, last};
    }
  }
  throw std::logic_error("unreachable");
}

// ------------------------------------------------------ subset construction --
struct RawDfa {
  int num_classes = 0;
  std::vector<int> byte_class;               // 256 entries
  std::vector<std::vector<int>> trans;       // [state][class] -> state or -1
  std::vector<bool> accepting;
};

RawDfa subset_construct(const Nfa& nfa, int start, int accept, const RegexOptions& opts) {
  RawDfa dfa;
  // Byte equivalence classes: bytes that no NFA set distinguishes.
  std::vector<int> cls(256, 0);
  int ncls = 1;
  for (const ByteSet& s : nfa.sets) {
    std::map<std::pair<int, bool>, int> remap;
    int next = 0;
    std::vector<int> ncl(256);
    for (int b = 0; b < 256; ++b) {
      auto key = std::make_pair(cls[static_cast<size_t>(b)], s.test(static_cast<size_t>(b)));
      auto it = remap.find(key);
      if (it == remap.end()) it = remap.emplace(key, next++).first;
      ncl[static_cast<size_t>(b)] = it->second;
    }
    cls = ncl;
    ncls = next;
  }
  std::vector<int> rep(static_cast<size_t>(ncls), -1);
  for (int b = 255; b >= 0; --b) rep[static_cast<size_t>(cls[static_cast<size_t>(b)])] = b;
  dfa.num_classes = ncls;
  dfa.byte_class = cls;

  // Only NFA states that have byte edges (or are the accept state) matter in a DFA state.
  std::vector<unsigned> seen(nfa.st.size(), 0);  // stamp array: avoids O(N) clears
  unsigned stamp = 0;
  auto closure = [&](const std::vector<int>& seeds) {
    ++stamp;
    std::vector<int> stack = seeds, out;
    for (int x : seeds) seen[static_cast<size_t>(x)] = stamp;
    while (!stack.empty()) {
      int x = stack.back();
      stack.pop_back();
      const auto& st = nfa.st[static_cast<size_t>(x)];
      if (!st.edges.empty() || x == accept) out.push_back(x);
      for (int y : st.eps)
        if (seen[static_cast<size_t>(y)] != stamp) {
          seen[static_cast<size_t>(y)] = stamp;
          stack.push_back(y);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
  };

  std::map<std::vector<int>, int> index;
  std::vector<std::vector<int>> sets;
  long long total_elements = 0;
  auto intern = [&](std::vector<int> v) {
    auto it = index.find(v);
    if (it != index.end()) return it->second;
    if (static_cast<int>(sets.size()) >= opts.max_dfa_states)
      throw std::invalid_argument("regex: DFA too large (state limit)");
    total_elements += static_cast<long long>(v.size());
    if (total_elements > opts.max_set_elements ||
        static_cast<long long>(sets.size() + 1) * ncls > opts.max_dfa_cells)
      throw std::invalid_argument("regex: DFA too large (memory budget)");
    int id = static_cast<int>(sets.size());
    index.emplace(v, id);
    sets.push_back(std::move(v));
    return id;
  };

  intern(closure({start}));
  for (size_t i = 0; i < sets.size(); ++i) {
    std::vector<int> row(static_cast<size_t>(ncls), -1);
    bool acc = std::binary_search(sets[i].begin(), sets[i].end(), accept);
    for (int c = 0; c < ncls; ++c) {
      int byte = rep[static_cast<size_t>(c)];
      std::vector<int> targets;
      for (int x : sets[i])
        for (const auto& [si, to] : nfa.st[static_cast<size_t>(x)].edges)
          if (nfa.sets[static_cast<size_t>(si)].test(static_cast<size_t>(byte))) targets.push_back(to);
      if (targets.empty()) continue;
      std::sort(targets.begin(), targets.end());
      targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
      std::vector<int> cl = closure(targets);
      if (cl.empty()) continue;
      row[static_cast<size_t>(c)] = intern(std::move(cl));
    }
    dfa.trans.push_back(std::move(row));
    dfa.accepting.push_back(acc);
  }
  return dfa;
}

// Keep only states that can still reach an accepting state.
// Returns old->new id map (-1 if removed); rewrites dfa in place. Start must be state 0.
bool trim(RawDfa& dfa) {
  size_t n = dfa.trans.size();
  std::vector<std::vector<int>> rev(n);
  for (size_t s = 0; s < n; ++s)
    for (int t : dfa.trans[s])
      if (t >= 0) rev[static_cast<size_t>(t)].push_back(static_cast<int>(s));
  std::vector<char> live(n, 0);
  std::vector<int> stack;
  for (size_t s = 0; s < n; ++s)
    if (dfa.accepting[s]) {
      live[s] = 1;
      stack.push_back(static_cast<int>(s));
    }
  while (!stack.empty()) {
    int x = stack.back();
    stack.pop_back();
    for (int p : rev[static_cast<size_t>(x)])
      if (!live[static_cast<size_t>(p)]) {
        live[static_cast<size_t>(p)] = 1;
        stack.push_back(p);
      }
  }
  if (!live[0]) return false;  // language is empty
  std::vector<int> remap(n, -1);
  int next = 0;
  for (size_t s = 0; s < n; ++s)
    if (live[s]) remap[s] = next++;
  RawDfa out;
  out.num_classes = dfa.num_classes;
  out.byte_class = dfa.byte_class;
  for (size_t s = 0; s < n; ++s) {
    if (!live[s]) continue;
    std::vector<int> row = dfa.trans[s];
    for (int& t : row) t = (t >= 0 && live[static_cast<size_t>(t)]) ? remap[static_cast<size_t>(t)] : -1;
    out.trans.push_back(std::move(row));
    out.accepting.push_back(dfa.accepting[s]);
  }
  dfa = std::move(out);
  return true;
}

// Hopcroft partition refinement, O(C * N log N). The trimmed DFA has partial transitions,
// so an implicit sink state (index n) completes it. Returns the block id of each real state.
// Every real state is live, so none can share a block with the sink.
std::vector<int> minimize_partition(const RawDfa& dfa) {
  const size_t n = dfa.trans.size();
  const size_t C = static_cast<size_t>(dfa.num_classes);
  const size_t N = n + 1;
  auto next = [&](size_t s, size_t c) -> size_t {
    if (s == n) return n;
    int t = dfa.trans[s][c];
    return t < 0 ? n : static_cast<size_t>(t);
  };

  // Inverse transitions, one CSR table per symbol class.
  std::vector<std::vector<int>> inv_start(C, std::vector<int>(N + 1, 0)), inv_list(C);
  for (size_t c = 0; c < C; ++c) {
    auto& st = inv_start[c];
    for (size_t s = 0; s < N; ++s) ++st[next(s, c) + 1];
    for (size_t t = 0; t < N; ++t) st[t + 1] += st[t];
    inv_list[c].resize(N);
    std::vector<int> fill(st.begin(), st.end() - 1);
    for (size_t s = 0; s < N; ++s) inv_list[c][static_cast<size_t>(fill[next(s, c)]++)] = static_cast<int>(s);
  }

  std::vector<int> block(N), pos(N);
  std::vector<std::vector<int>> members(2);
  for (size_t s = 0; s < N; ++s) {
    int b = (s < n && dfa.accepting[s]) ? 1 : 0;
    block[s] = b;
    pos[s] = static_cast<int>(members[static_cast<size_t>(b)].size());
    members[static_cast<size_t>(b)].push_back(static_cast<int>(s));
  }
  if (members[1].empty()) return std::vector<int>(n, 0);

  std::vector<std::vector<char>> in_w(2, std::vector<char>(C, 0));
  std::vector<std::pair<int, int>> work;
  auto add_work = [&](int b, size_t c) {
    in_w[static_cast<size_t>(b)][c] = 1;
    work.emplace_back(b, static_cast<int>(c));
  };
  int smaller = members[0].size() <= members[1].size() ? 0 : 1;
  for (size_t c = 0; c < C; ++c) add_work(smaller, c);

  std::vector<unsigned> mark(N, 0);
  unsigned stamp = 0;
  std::vector<int> slot(N, -1);  // block id -> index into `touched` for the current round
  while (!work.empty()) {
    auto [A, ci] = work.back();
    work.pop_back();
    size_t c = static_cast<size_t>(ci);
    in_w[static_cast<size_t>(A)][c] = 0;

    // X = all states with a transition on c into block A (snapshot before any split).
    ++stamp;
    std::vector<int> X;
    for (int t : members[static_cast<size_t>(A)]) {
      for (int k = inv_start[c][static_cast<size_t>(t)]; k < inv_start[c][static_cast<size_t>(t) + 1]; ++k) {
        int p = inv_list[c][static_cast<size_t>(k)];
        if (mark[static_cast<size_t>(p)] != stamp) {
          mark[static_cast<size_t>(p)] = stamp;
          X.push_back(p);
        }
      }
    }
    std::vector<int> touched;
    std::vector<std::vector<int>> hits;
    for (int p : X) {
      int b = block[static_cast<size_t>(p)];
      if (slot[static_cast<size_t>(b)] < 0) {
        slot[static_cast<size_t>(b)] = static_cast<int>(touched.size());
        touched.push_back(b);
        hits.emplace_back();
      }
      hits[static_cast<size_t>(slot[static_cast<size_t>(b)])].push_back(p);
    }
    for (size_t i = 0; i < touched.size(); ++i) {
      int Y = touched[i];
      slot[static_cast<size_t>(Y)] = -1;
      std::vector<int>& H = hits[i];
      if (H.size() == members[static_cast<size_t>(Y)].size()) continue;  // whole block: no split
      int Z = static_cast<int>(members.size());
      members.emplace_back();
      in_w.emplace_back(C, 0);
      auto& my = members[static_cast<size_t>(Y)];
      auto& mz = members[static_cast<size_t>(Z)];
      for (int p : H) {  // O(|H|): swap-remove from Y, append to Z
        int idx = pos[static_cast<size_t>(p)];
        int last = my.back();
        my[static_cast<size_t>(idx)] = last;
        pos[static_cast<size_t>(last)] = idx;
        my.pop_back();
        block[static_cast<size_t>(p)] = Z;
        pos[static_cast<size_t>(p)] = static_cast<int>(mz.size());
        mz.push_back(p);
      }
      for (size_t d = 0; d < C; ++d) {
        if (in_w[static_cast<size_t>(Y)][d]) add_work(Z, d);
        else add_work(my.size() <= mz.size() ? Y : Z, d);
      }
    }
  }
  return std::vector<int>(block.begin(), block.begin() + static_cast<std::ptrdiff_t>(n));
}

}  // namespace

Dfa compile_regex(const std::string& pattern, const RegexOptions& opts) {
  Parser parser(pattern, opts.max_repeat);
  NodeP ast = parser.parse();

  Nfa nfa(opts.max_nfa_states);
  Frag f = build(nfa, *ast, 0);
  RawDfa raw = subset_construct(nfa, f.start, f.accept, opts);

  Dfa out;
  if (!trim(raw)) {
    // Empty language: one non-accepting state with no edges.
    out.add_state(false);
    out.set_start(0);
    return out;
  }

  std::vector<int> part;
  if (opts.minimize) {
    part = minimize_partition(raw);
  } else {
    part.resize(raw.trans.size());
    for (size_t s = 0; s < part.size(); ++s) part[s] = static_cast<int>(s);
  }

  // Renumber partitions in BFS order from the start state (start becomes state 0).
  std::map<int, int> new_id;
  std::vector<size_t> order;  // representative old state for each new id
  std::vector<size_t> queue = {0};
  new_id[part[0]] = 0;
  order.push_back(0);
  for (size_t qi = 0; qi < queue.size(); ++qi) {
    size_t s = queue[qi];
    for (int t : raw.trans[s]) {
      if (t < 0) continue;
      int p = part[static_cast<size_t>(t)];
      if (new_id.find(p) == new_id.end()) {
        new_id[p] = static_cast<int>(order.size());
        order.push_back(static_cast<size_t>(t));
        queue.push_back(static_cast<size_t>(t));
      }
    }
  }
  for (size_t id = 0; id < order.size(); ++id) out.add_state(raw.accepting[order[id]]);
  for (size_t id = 0; id < order.size(); ++id) {
    const auto& row = raw.trans[order[id]];
    for (int b = 0; b < 256; ++b) {
      int t = row[static_cast<size_t>(raw.byte_class[static_cast<size_t>(b)])];
      if (t >= 0) out.add_edge(static_cast<int>(id), static_cast<unsigned char>(b), new_id[part[static_cast<size_t>(t)]]);
    }
  }
  out.set_start(0);
  return out;
}

}  // namespace cd
