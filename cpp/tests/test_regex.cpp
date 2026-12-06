#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cd/dfa.hpp"
#include "cd/mask.hpp"
#include "cd/mask_cache.hpp"
#include "cd/vocab_trie.hpp"
#include "cd/regex.hpp"

static int failures = 0;
#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);     \
      ++failures;                                                     \
    }                                                                 \
  } while (0)

static void expect(const std::string& pat, const std::vector<std::string>& yes,
                   const std::vector<std::string>& no) {
  cd::Dfa d = cd::compile_regex(pat);
  for (const auto& s : yes)
    if (!cd::accepts(d, s)) { std::printf("FAIL /%s/ should accept \"%s\"\n", pat.c_str(), s.c_str()); ++failures; }
  for (const auto& s : no)
    if (cd::accepts(d, s)) { std::printf("FAIL /%s/ should reject \"%s\"\n", pat.c_str(), s.c_str()); ++failures; }
}

static void expect_error(const std::string& pat) {
  try {
    cd::compile_regex(pat);
    std::printf("FAIL /%s/ should be rejected\n", pat.c_str());
    ++failures;
  } catch (const std::invalid_argument&) {
  }
}

int main() {
  expect("abc", {"abc"}, {"", "ab", "abcd", "xabc"});
  expect("a|b|cd", {"a", "b", "cd"}, {"", "c", "d", "ab"});
  expect("a*", {"", "a", "aaaa"}, {"b", "ab"});
  expect("a+", {"a", "aaa"}, {"", "b"});
  expect("ab?c", {"ac", "abc"}, {"abbc", "a"});
  expect("(ab)+", {"ab", "abab"}, {"", "a", "aba"});
  expect("[0-9]+", {"0", "123"}, {"", "a", "1a"});
  expect("[^0-9]", {"a", " "}, {"1", ""});
  expect("\\d{3}-\\d{2}", {"123-45"}, {"12-45", "123-4", "123-456"});
  expect("a{2,4}", {"aa", "aaa", "aaaa"}, {"", "a", "aaaaa"});
  expect("a{2,}", {"aa", "aaaaaa"}, {"", "a"});
  expect("a{,2}", {"", "a", "aa"}, {"aaa"});
  expect("\\w+@\\w+\\.com", {"bob@site.com"}, {"bob@site.org", "@x.com"});
  expect("(?:yes|no)", {"yes", "no"}, {"ye", "maybe"});
  expect("[a\\-z]", {"a", "-", "z"}, {"b"});
  expect("[]a]", {"]", "a"}, {"b"});
  expect("\\x41\\x42", {"AB"}, {"ab"});
  expect("a.c", {"abc", "a c"}, {"a\nc", "ac"});
  expect("x{", {"x{"}, {"x"});            // '{' that is not a quantifier is literal
  expect("\\{\\}", {"{}"}, {"{", "}"});
  // UTF-8: quantifier applies to the whole character, not its last byte.
  expect("\xC3\xA9+", {"\xC3\xA9", "\xC3\xA9\xC3\xA9"}, {"", "\xC3", "\xA9"});
  expect("", {""}, {"a"});
  expect("(a|)", {"", "a"}, {"aa"});

  // Lazy quantifiers accept the same language as greedy ones (reviewer-found bug: a+? used to
  // accept the empty string).
  expect("a+?", {"a", "aa"}, {""});
  expect("a*?", {"", "aa"}, {"b"});
  expect("a??", {"", "a"}, {"aa"});
  expect("a{3}?", {"aaa"}, {"", "a", "aa", "aaaa"});
  expect("a{1,2}?", {"a", "aa"}, {"", "aaa"});
  expect("a{2,}?", {"aa", "aaa"}, {"", "a"});
  // A number that is not a complete quantifier is a literal, however large.
  expect("a{99999999999x", {"a{99999999999x"}, {"a"});

  // Errors
  for (const char* bad : {"(", ")", "a)", "[a", "*a", "a**+", "^a", "a$", "\\1", "\\b", "(?=a)",
                          "a{3,2}", "a{2000}", "a{99999999999}", "[\xC3\xA9]", "\\"})
    expect_error(bad);

  // Empty language: [^\x00-\xff] matches nothing.
  {
    cd::Dfa d = cd::compile_regex("[^\\x00-\\xff]");
    CHECK(d.num_states() == 1);
    CHECK(!cd::accepts(d, ""));
    CHECK(d.edges(0).empty());
  }

  // Minimization: (a|b)*abb has a 4-state minimal DFA.
  {
    cd::Dfa d = cd::compile_regex("(a|b)*abb");
    CHECK(d.num_states() == 4);
    cd::RegexOptions o;
    o.minimize = false;
    cd::Dfa u = cd::compile_regex("(a|b)*abb", o);
    CHECK(u.num_states() >= d.num_states());
    for (const char* s : {"abb", "aabb", "babb", "ab", "abba"})
      CHECK(cd::accepts(d, s) == cd::accepts(u, s));
  }

  // Trimmed: from every reachable state some accepting state is reachable.
  {
    cd::Dfa d = cd::compile_regex("(foo|bar)+baz");
    std::vector<char> seen(static_cast<size_t>(d.num_states()), 0);
    std::vector<int> stack = {d.start()};
    seen[static_cast<size_t>(d.start())] = 1;
    std::vector<int> order;
    while (!stack.empty()) {
      int s = stack.back();
      stack.pop_back();
      order.push_back(s);
      for (auto [b, t] : d.edges(s))
        if (!seen[static_cast<size_t>(t)]) { seen[static_cast<size_t>(t)] = 1; stack.push_back(t); }
    }
    for (int s : order) {
      // BFS to an accepting state
      std::vector<char> v(static_cast<size_t>(d.num_states()), 0);
      std::vector<int> q = {s};
      v[static_cast<size_t>(s)] = 1;
      bool ok = false;
      for (size_t i = 0; i < q.size() && !ok; ++i) {
        if (d.accepting(q[i])) ok = true;
        for (auto [b, t] : d.edges(q[i]))
          if (!v[static_cast<size_t>(t)]) { v[static_cast<size_t>(t)] = 1; q.push_back(t); }
      }
      CHECK(ok);
    }
  }

  // Out-of-range / empty automata never crash: they behave as dead.
  {
    cd::Dfa empty;
    CHECK(!cd::accepts(empty, ""));
    CHECK(!cd::accepts(empty, "a"));
    CHECK(empty.step(0, 'a') == cd::Dfa::kDead);
    cd::Dfa d = cd::compile_regex("ab");
    CHECK(d.step(1000000, 'a') == cd::Dfa::kDead);
    CHECK(d.step(-5, 'a') == cd::Dfa::kDead);
    CHECK(!d.accepting(1000000) && !d.accepting(-1));
    CHECK(cd::advance(d, 99999, "a") == cd::Dfa::kDead);
    cd::VocabTrie trie({"a", "ab", "b"});
    for (int bad : {-1, 100000}) {
      auto m1 = cd::trie_mask(d, bad, trie), m2 = cd::naive_mask(d, bad, trie);
      CHECK(m1 == m2 && m1[0] == 0);
    }
  }

  // MaskCache must not index past its size if the automaton grows after construction.
  {
    cd::Dfa d;
    d.add_state(true);
    cd::VocabTrie trie({"a"});
    cd::MaskCache cache(d, trie);
    for (int i = 0; i < 2000; ++i) d.add_state(false);
    bool threw = false;
    try { cache.get(1500); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);
  }

  // Minimization scales: a 10k-state chain used to take quadratic time (16 s).
  {
    auto t0 = std::chrono::steady_clock::now();
    cd::Dfa d = cd::compile_regex("([ab]{500}){20}");
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(d.num_states() == 10001);
    CHECK(secs < 5.0);
    std::printf("  minimize 10k-state chain: %.2fs\n", secs);
  }

  // Resource budgets: pathological patterns fail cleanly instead of exhausting memory.
  {
    auto t0 = std::chrono::steady_clock::now();
    bool threw = false;
    try { cd::compile_regex("(\\w+\\s*){1000}"); } catch (const std::invalid_argument&) { threw = true; }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(threw);
    std::printf("  budget case rejected after %.2fs\n", secs);
  }

  if (failures == 0) std::puts("all regex tests passed");
  return failures ? 1 : 0;
}
