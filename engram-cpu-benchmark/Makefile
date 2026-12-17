CXX := g++
CXXFLAGS := -std=c++20 -O3 -march=native -Wall -Wextra -Wno-unused-parameter -Wno-maybe-uninitialized

.PHONY: all test bench clean

all: test_parity benchmark

test_parity: test_parity.cpp engram_core.hpp traces.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_parity.cpp

benchmark: benchmark.cpp engram_core.hpp traces.hpp
	$(CXX) $(CXXFLAGS) -o $@ benchmark.cpp

test: test_parity
	./test_parity

bench: benchmark
	./benchmark

clean:
	rm -f test_parity benchmark results.csv
