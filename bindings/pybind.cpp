#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "cd/cfg.hpp"
#include "cd/dfa.hpp"
#include "cd/mask.hpp"
#include "cd/mask_cache.hpp"
#include "cd/regex.hpp"
#include "cd/vocab_trie.hpp"

namespace py = pybind11;

// Masks cross the Python boundary as raw bytes holding the packed uint64 words
// (little-endian). numpy.frombuffer(..., dtype=uint64) reads them zero-copy.
static py::bytes to_bytes(const cd::Bitset& b) {
  return py::bytes(reinterpret_cast<const char*>(b.data()), b.size() * sizeof(uint64_t));
}

PYBIND11_MODULE(_core, m) {
  m.doc() = "constrained decoding core (C++)";

  py::class_<cd::Dfa>(m, "Dfa")
      .def(py::init<>())
      .def("add_state", &cd::Dfa::add_state, py::arg("accepting") = false)
      .def("set_accepting", &cd::Dfa::set_accepting)
      .def("add_edge", [](cd::Dfa& d, int from, int byte, int to) {
        d.add_edge(from, static_cast<unsigned char>(byte), to);
      })
      .def("add_range", [](cd::Dfa& d, int from, int lo, int hi, int to) {
        d.add_range(from, static_cast<unsigned char>(lo), static_cast<unsigned char>(hi), to);
      })
      .def("set_start", &cd::Dfa::set_start)
      .def("start", &cd::Dfa::start)
      .def("num_states", &cd::Dfa::num_states)
      .def("step", [](const cd::Dfa& d, int s, int byte) {
        return d.step(s, static_cast<unsigned char>(byte));
      })
      .def("accepting", &cd::Dfa::accepting)
      .def("edges", &cd::Dfa::edges);

  py::class_<cd::VocabTrie>(m, "VocabTrie")
      .def(py::init([](const std::vector<py::bytes>& toks) {
        std::vector<std::string> v;
        v.reserve(toks.size());
        for (const auto& t : toks) v.emplace_back(std::string(t));
        return new cd::VocabTrie(v);
      }))
      .def("vocab_size", &cd::VocabTrie::vocab_size);

  py::class_<cd::MaskCache>(m, "MaskCache")
      .def(py::init<const cd::Dfa&, const cd::VocabTrie&>(), py::keep_alive<1, 2>(),
           py::keep_alive<1, 3>())
      .def("get", [](cd::MaskCache& c, int state) { return to_bytes(c.get(state)); })
      .def("hits", &cd::MaskCache::hits)
      .def("misses", &cd::MaskCache::misses)
      .def("cached_states", &cd::MaskCache::cached_states)
      .def("memory_bytes", &cd::MaskCache::memory_bytes)
      .def("precompute", &cd::MaskCache::precompute, py::arg("threads") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("clear", &cd::MaskCache::clear);

  m.def("naive_mask", [](const cd::Dfa& d, int s, const cd::VocabTrie& v) {
    return to_bytes(cd::naive_mask(d, s, v));
  });
  m.def("trie_mask", [](const cd::Dfa& d, int s, const cd::VocabTrie& v) {
    return to_bytes(cd::trie_mask(d, s, v));
  });
  m.def("trie_mask_tree", [](const cd::Dfa& d, int s, const cd::VocabTrie& v) {
    return to_bytes(cd::trie_mask_tree(d, s, v));
  });
  m.def("compile_regex",
        [](const std::string& pattern, bool minimize, int max_repeat) {
          cd::RegexOptions o;
          o.minimize = minimize;
          o.max_repeat = max_repeat;
          return cd::compile_regex(pattern, o);
        },
        py::arg("pattern"), py::arg("minimize") = true, py::arg("max_repeat") = 1000);
  m.def("accepts", [](const cd::Dfa& d, const py::bytes& text) {
    return cd::accepts(d, std::string(text));
  });
  m.def("advance", [](const cd::Dfa& d, int s, const py::bytes& tok) {
    return cd::advance(d, s, std::string(tok));
  });

  py::class_<cd::CfgGrammar, std::shared_ptr<cd::CfgGrammar>>(m, "CfgGrammar")
      .def(py::init([](std::vector<int> lhs, std::vector<std::vector<int>> rhs,
                       std::vector<std::vector<int>> classes, const std::vector<int>& nullable,
                       int start) {
             return std::make_shared<cd::CfgGrammar>(std::move(lhs), std::move(rhs), std::move(classes),
                                                     std::vector<char>(nullable.begin(), nullable.end()), start);
           }),
           py::arg("lhs"), py::arg("rhs"), py::arg("classes"), py::arg("nullable"), py::arg("start"));

  py::class_<cd::CfgMatcher>(m, "CfgMatcher")
      .def(py::init<std::shared_ptr<const cd::CfgGrammar>, size_t>(), py::arg("grammar"),
           py::arg("max_set_items") = 1000000)
      .def("feed", [](cd::CfgMatcher& c, const py::bytes& d) { return c.feed(std::string(d)); })
      .def("accepting", &cd::CfgMatcher::accepting)
      .def("reset", &cd::CfgMatcher::reset)
      .def("set_threads", &cd::CfgMatcher::set_threads)
      .def("threads", &cd::CfgMatcher::threads)
      .def("length", &cd::CfgMatcher::length)
      .def("mask", [](cd::CfgMatcher& c, const cd::VocabTrie& v) { return to_bytes(c.mask(v)); })
      .def("mask_cached", [](cd::CfgMatcher& c, const cd::VocabTrie& v) { return to_bytes(c.mask_cached(v)); })
      .def("cache_stats", [](const cd::CfgMatcher& c) {
        auto s = c.cache_stats();
        return py::make_tuple(s.entries, s.hits, s.misses, s.frontier_nodes);
      });
}
