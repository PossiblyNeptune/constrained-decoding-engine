#include "cd/dfa.hpp"

#include <stdexcept>

namespace cd {

int Dfa::add_state(bool accepting) {
  std::array<int, 256> row;
  row.fill(kDead);
  trans_.push_back(row);
  accepting_.push_back(accepting);
  return num_states() - 1;
}

void Dfa::set_accepting(int state, bool accepting) {
  if (state < 0 || state >= num_states()) throw std::out_of_range("bad state");
  accepting_[state] = accepting;
}

void Dfa::add_edge(int from, unsigned char byte, int to) {
  if (from < 0 || from >= num_states() || to < 0 || to >= num_states())
    throw std::out_of_range("bad state");
  trans_[from][byte] = to;
}

void Dfa::add_range(int from, unsigned char lo, unsigned char hi, int to) {
  for (int b = lo; b <= hi; ++b) add_edge(from, static_cast<unsigned char>(b), to);
}

std::vector<std::pair<int, int>> Dfa::edges(int state) const {
  std::vector<std::pair<int, int>> out;
  if (state < 0 || state >= num_states()) return out;
  for (int b = 0; b < 256; ++b)
    if (trans_[state][b] != kDead) out.emplace_back(b, trans_[state][b]);
  return out;
}

}  // namespace cd
