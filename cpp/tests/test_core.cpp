// Minimal dependency-free test runner (no gtest needed for stage 0).
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cd/dfa.hpp"
#include "cd/mask.hpp"
#include "cd/mask_cache.hpp"
#include "cd/vocab_trie.hpp"

static int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

// DFA for the regex  [0-9]+  (state 0 start, state 1 accepting)
static cd::Dfa digits_dfa() {
  cd::Dfa d;
  int s0 = d.add_state(false), s1 = d.add_state(true);
  d.add_range(s0, '0', '9', s1);
  d.add_range(s1, '0', '9', s1);
  d.set_start(s0);
  return d;
}

int main() {
  cd::Dfa dfa = digits_dfa();
  std::vector<std::string> vocab = {"1", "12", "123", "a", "1a", "", "999", " ", "0"};
  cd::VocabTrie trie(vocab);

  auto m = cd::trie_mask(dfa, dfa.start(), trie);
  CHECK(cd::get_bit(m, 0));   // "1"
  CHECK(cd::get_bit(m, 1));   // "12"
  CHECK(cd::get_bit(m, 2));   // "123"
  CHECK(!cd::get_bit(m, 3));  // "a"
  CHECK(!cd::get_bit(m, 4));  // "1a"
  CHECK(!cd::get_bit(m, 5));  // ""
  CHECK(cd::get_bit(m, 6));   // "999"
  CHECK(!cd::get_bit(m, 7));  // " "
  CHECK(cd::get_bit(m, 8));   // "0"

  // Property test: trie mask == naive mask on random vocab / states.
  std::mt19937 rng(123);
  std::string alphabet = "0123456789ab";
  for (int trial = 0; trial < 200; ++trial) {
    std::vector<std::string> v;
    int n = 1 + rng() % 200;
    for (int i = 0; i < n; ++i) {
      std::string t;
      int len = rng() % 6;
      for (int j = 0; j < len; ++j) t += alphabet[rng() % alphabet.size()];
      v.push_back(t);
    }
    cd::VocabTrie tr(v);
    for (int s = 0; s < dfa.num_states(); ++s)
      CHECK(cd::naive_mask(dfa, s, tr) == cd::trie_mask(dfa, s, tr));
    for (int s = 0; s < dfa.num_states(); ++s)
      CHECK(cd::naive_mask(dfa, s, tr) == cd::trie_mask_tree(dfa, s, tr));
  }

  // MaskCache: same masks as trie_mask, counts hits/misses.
  {
    cd::MaskCache cache(dfa, trie);
    CHECK(cache.get(0) == cd::trie_mask(dfa, 0, trie));
    CHECK(cache.get(1) == cd::trie_mask(dfa, 1, trie));
    CHECK(cache.get(0) == cd::trie_mask(dfa, 0, trie));
    CHECK(cache.misses() == 2 && cache.hits() == 1 && cache.cached_states() == 2);
    CHECK(cache.memory_bytes() > 0);
    bool threw = false;
    try { cache.get(99); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);
    cache.clear();
    CHECK(cache.cached_states() == 0 && cache.memory_bytes() == 0);
  }

  // MaskCache::precompute: parallel fill equals lazy masks, for several thread counts (run under TSan too).
  {
    std::mt19937 rng(11);
    std::vector<std::string> v;
    for (int i = 0; i < 3000; ++i) {
      std::string t;
      int len = 1 + static_cast<int>(rng() % 5);
      for (int j = 0; j < len; ++j) t += static_cast<char>('0' + rng() % 10);
      v.push_back(t);
    }
    cd::VocabTrie tr(v);
    for (int threads : {1, 3, 8}) {
      cd::MaskCache cache(dfa, tr);
      CHECK(cache.precompute(threads) == static_cast<size_t>(dfa.num_states()));
      CHECK(cache.precompute(threads) == 0);
      for (int s = 0; s < dfa.num_states(); ++s) CHECK(cache.get(s) == cd::trie_mask(dfa, s, tr));
    }
  }

  if (failures == 0) std::puts("all core tests passed");
  return failures ? 1 : 0;
}
