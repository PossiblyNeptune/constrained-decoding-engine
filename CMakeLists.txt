cmake_minimum_required(VERSION 3.18)
project(constrained_decoding LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CD_BUILD_TESTS "Build C++ tests and benchmarks" ON)
option(CD_BUILD_PYTHON "Build the Python extension" ON)
option(CD_SANITIZE "Enable ASan/UBSan (GCC/Clang only)" OFF)

add_library(cdcore STATIC
  cpp/src/dfa.cpp
  cpp/src/vocab_trie.cpp
  cpp/src/mask.cpp
  cpp/src/regex.cpp
  cpp/src/mask_cache.cpp
  cpp/src/cfg.cpp)
target_include_directories(cdcore PUBLIC cpp/include)
find_package(Threads REQUIRED)
target_link_libraries(cdcore PUBLIC Threads::Threads)

if(MSVC)
  target_compile_options(cdcore PRIVATE /W4)
else()
  target_compile_options(cdcore PRIVATE -Wall -Wextra -Wpedantic)
  if(CD_SANITIZE)
    target_compile_options(cdcore PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(cdcore PUBLIC -fsanitize=address,undefined)
  endif()
endif()

if(CD_BUILD_TESTS)
  enable_testing()
  add_executable(test_core cpp/tests/test_core.cpp)
  target_link_libraries(test_core PRIVATE cdcore)
  add_test(NAME test_core COMMAND test_core)

  add_executable(test_regex cpp/tests/test_regex.cpp)
  target_link_libraries(test_regex PRIVATE cdcore)
  add_test(NAME test_regex COMMAND test_regex)

  add_executable(test_cfg cpp/tests/test_cfg.cpp)
  target_link_libraries(test_cfg PRIVATE cdcore)
  add_test(NAME test_cfg COMMAND test_cfg)

  add_executable(bench_mask cpp/tests/bench_mask.cpp)
  target_link_libraries(bench_mask PRIVATE cdcore)
endif()

if(CD_BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core bindings/pybind.cpp)
  target_link_libraries(_core PRIVATE cdcore)
  install(TARGETS _core DESTINATION cdengine)
endif()
