// Micro-benchmark on a SYNTHETIC random vocabulary: naive vs tree-trie vs flat-trie masks.
// "digits" prunes almost everything; "lower" keeps a large share of the vocabulary alive.
// Synthetic data: use it as a regression check, not as a result (see bench/ for real vocabs).
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "cd/dfa.hpp"
#include "cd/mask.hpp"
#include "cd/regex.hpp"
#include "cd/vocab_trie.hpp"

int main() {
  std::mt19937 rng(7);
  std::string alphabet = "0123456789abcdefghijklmnopqrstuvwxyz ";
  std::vector<std::string> vocab;
  for (int i = 0; i < 100000; ++i) {
    std::string t;
    int len = 1 + static_cast<int>(rng() % 8);
    for (int j = 0; j < len; ++j) t += alphabet[rng() % alphabet.size()];
    vocab.push_back(t);
  }
  cd::VocabTrie trie(vocab);

  auto time_us = [&](auto fn) {
    const int reps = 20;
    size_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) sink += fn()[0];
    auto t1 = std::chrono::steady_clock::now();
    if (sink == 1) std::puts("");  // keep the optimizer honest
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
  };

  std::printf("synthetic vocab=%zu tokens\n", vocab.size());
  for (const char* pat : {"[0-9]+", "[a-z0-9]+", "[a-z0-9 ]+"}) {
    cd::Dfa dfa = cd::compile_regex(pat);
    double n = time_us([&] { return cd::naive_mask(dfa, 0, trie); });
    double t = time_us([&] { return cd::trie_mask_tree(dfa, 0, trie); });
    double f = time_us([&] { return cd::trie_mask(dfa, 0, trie); });
    std::printf("%-12s naive %8.1f us | tree %8.1f us | flat %8.1f us\n", pat, n, t, f);
  }
}
