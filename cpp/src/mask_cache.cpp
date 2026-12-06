#include "cd/mask_cache.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace cd {

MaskCache::MaskCache(const Dfa& dfa, const VocabTrie& vocab)
    : dfa_(dfa),
      vocab_(vocab),
      masks_(static_cast<size_t>(dfa.num_states())),
      have_(static_cast<size_t>(dfa.num_states()), 0) {}

const Bitset& MaskCache::get(int state) {
  // Checked against the size at construction: the cache is sized once, so a Dfa that grew
  // afterwards must not index past it.
  if (state < 0 || static_cast<size_t>(state) >= masks_.size())
    throw std::out_of_range("MaskCache: bad state (was the Dfa modified after the cache was built?)");
  size_t i = static_cast<size_t>(state);
  if (have_[i]) {
    ++hits_;
    return masks_[i];
  }
  ++misses_;
  masks_[i] = trie_mask(dfa_, state, vocab_);
  have_[i] = 1;
  ++cached_;
  return masks_[i];
}

size_t MaskCache::precompute(int threads) {
  std::vector<size_t> todo;
  for (size_t i = 0; i < masks_.size(); ++i)
    if (!have_[i]) todo.push_back(i);
  if (todo.empty()) return 0;
  size_t n = threads > 0 ? static_cast<size_t>(threads) : std::max<size_t>(1, std::thread::hardware_concurrency());
  n = std::min(n, todo.size());
  std::atomic<size_t> next{0};
  std::exception_ptr failure;
  std::mutex failure_mu;
  auto work = [&]() {
    try {
      for (size_t k = next.fetch_add(1); k < todo.size(); k = next.fetch_add(1))
        masks_[todo[k]] = trie_mask(dfa_, static_cast<int>(todo[k]), vocab_);  // distinct slots, read-only inputs
    } catch (...) {  // never let an exception escape a thread (that would call std::terminate)
      std::lock_guard<std::mutex> lock(failure_mu);
      if (!failure) failure = std::current_exception();
      next.store(todo.size());  // stop the other workers
    }
  };
  std::vector<std::thread> pool;
  for (size_t t = 1; t < n; ++t) pool.emplace_back(work);
  work();
  for (auto& th : pool) th.join();
  if (failure) std::rethrow_exception(failure);  // masks_ slots written so far stay unmarked (have_ unchanged)
  for (size_t i : todo) have_[i] = 1;
  cached_ += todo.size();
  misses_ += todo.size();
  return todo.size();
}

size_t MaskCache::memory_bytes() const {
  size_t total = 0;
  for (const auto& m : masks_) total += m.size() * sizeof(uint64_t);
  return total;
}

void MaskCache::clear() {
  for (auto& m : masks_) Bitset().swap(m);
  std::fill(have_.begin(), have_.end(), 0);
  hits_ = misses_ = cached_ = 0;
}

}  // namespace cd
