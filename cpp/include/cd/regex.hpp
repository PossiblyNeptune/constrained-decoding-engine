#pragma once
// Regex -> byte-level DFA compiler.
//
// Supported: literals, '.', escapes (\d \D \w \W \s \S \n \t \r \f \v \xHH and
// escaped punctuation), classes [a-z] / [^...], groups ( ) and (?: ), alternation
// '|', quantifiers * + ? {n} {n,} {n,m}. A '?' right after a quantifier (lazy) is
// consumed and ignored: greedy and lazy match the same language under full match.
// \xHH is a raw byte value (0x80-0xFF are single bytes, not Unicode code points).
// Not supported (throws std::invalid_argument): anchors ^ $, backreferences,
// lookaround, named/other group syntax, possessive quantifiers, \b \B \A \Z,
// non-ASCII characters inside [...] classes.
// Semantics: the DFA accepts exactly the byte strings that fully match. \d \w \s
// are ASCII-only. '.' is any byte except '\n' (not UTF-8 aware).
// The result is trimmed: every state can reach an accepting state, so a mask built
// from it never allows a dead-end token.
#include <string>

#include "cd/dfa.hpp"

namespace cd {

struct RegexOptions {
  int max_repeat = 1000;          // upper bound allowed in {n,m}
  int max_nfa_states = 500000;    // guard against pattern blow-up
  int max_dfa_states = 200000;
  // Budgets that keep pathological patterns from exhausting memory or time:
  long long max_dfa_cells = 20000000;     // DFA states x byte classes
  long long max_set_elements = 12000000;  // total NFA-state entries across DFA states
  bool minimize = true;
};

Dfa compile_regex(const std::string& pattern, const RegexOptions& opts = RegexOptions());

}  // namespace cd
