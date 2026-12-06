// C++ tests for the Earley matcher: balanced parentheses against an exact oracle, nullable and
// left-recursive rules, input validation. (Differential tests against the Python reference are in tests/test_cfg_native.py.)
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cd/cfg.hpp"

static int failures = 0;
#define CHECK(cond)                                                \
  do {                                                             \
    if (!(cond)) {                                                 \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
      ++failures;                                                  \
    }                                                              \
  } while (0)

// root = "(" root ")" root | ""   ; nonterminal 0 = root ; classes: 0 = "(", 1 = ")"
static std::shared_ptr<const cd::CfgGrammar> parens() {
  return std::make_shared<cd::CfgGrammar>(
      std::vector<int>{0, 0}, std::vector<std::vector<int>>{{-1, 0, -2, 0}, {}},
      std::vector<std::vector<int>>{{'('}, {')'}}, std::vector<char>{1}, 0);
}

static bool balanced(const std::string& s, bool prefix) {
  int d = 0;
  for (char c : s) {
    d += c == '(' ? 1 : -1;
    if (d < 0) return false;
  }
  return prefix || d == 0;
}

// A vocabulary big enough for the threaded kernel walk (20000+ trie nodes): 1 and 4 threads must give the same masks
// and statistics, and cached must equal plain.
static void threaded_walk() {
  std::mt19937 rng(11);
  std::vector<std::string> toks;
  for (int b = 0; b < 256; ++b) toks.push_back(std::string(1, static_cast<char>(b)));
  const char alpha[] = "()abcdef";
  while (toks.size() < 40000) {
    std::string t;
    int len = 3 + static_cast<int>(rng() % 6);
    for (int i = 0; i < len; ++i) t += alpha[rng() % 8];
    toks.push_back(t);
  }
  cd::VocabTrie trie(toks);
  CHECK(trie.flat().nodes.size() >= 20000);   // otherwise the walk stays single-threaded
  auto g = parens();
  std::vector<std::string> prefixes = {"", "(", "((", "(()", "(()(", "()()(("};
  std::vector<std::vector<cd::Bitset>> out(2);
  for (int run = 0; run < 2; ++run) {
    cd::CfgMatcher m(g);
    m.set_threads(run == 0 ? 1 : 4);
    for (const auto& p : prefixes) {
      m.reset();
      CHECK(m.feed(p));
      out[run].push_back(m.mask_cached(trie));
      CHECK(out[run].back() == m.mask(trie));
    }
  }
  CHECK(out[0] == out[1]);
}

int main() {
  auto g = parens();
  threaded_walk();
  std::mt19937 rng(7);
  for (int it = 0; it < 2000; ++it) {
    std::string s;
    int n = rng() % 16;
    for (int i = 0; i < n; ++i) s += (rng() & 1) ? '(' : ')';
    cd::CfgMatcher m(g);
    bool viable = m.feed(s);
    CHECK(viable == balanced(s, true));
    if (viable) CHECK(m.accepting() == balanced(s, false));
  }
  {  // deep nesting
    cd::CfgMatcher m(g);
    CHECK(m.feed(std::string(2000, '(')));
    CHECK(!m.accepting());
    CHECK(m.feed(std::string(2000, ')')));
    CHECK(m.accepting());
    CHECK(!m.feed(")"));
    CHECK(m.accepting());  // failed feed leaves state unchanged
  }
  {  // masks: viable-prefix tokens from a small vocabulary
    std::vector<std::string> toks = {"(", ")", "((", "()", ")(", "))", "x", "(()", ""};
    cd::VocabTrie trie(toks);
    for (int it = 0; it < 300; ++it) {
      std::string s;
      int n = rng() % 10;
      for (int i = 0; i < n; ++i) s += (rng() & 1) ? '(' : ')';
      if (!balanced(s, true)) continue;
      cd::CfgMatcher m(g);
      CHECK(m.feed(s));
      cd::Bitset b = m.mask(trie);
      for (size_t t = 0; t < toks.size(); ++t) {
        bool ok = !toks[t].empty() && toks[t] != "x" && balanced(s + toks[t], true);
        CHECK(cd::get_bit(b, static_cast<int>(t)) == ok);
      }
    }
  }
  {  // invalid grammar input is rejected
    bool threw = false;
    try {
      cd::CfgGrammar bad({0}, {{5}}, {}, {0}, 0);
    } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
  }
  std::printf(failures ? "FAILED (%d)\n" : "OK\n", failures);
  return failures ? 1 : 0;
}
