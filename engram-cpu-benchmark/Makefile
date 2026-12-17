CXX := g++
CXXFLAGS := -std=c++20 -O3 -march=native -Wall -Wextra -Wno-unused-parameter -Wno-maybe-uninitialized
OMPFLAGS := -fopenmp

.PHONY: all test bench test-loop2 bench-loop2 clean

all: test_parity benchmark test_parity_loop2 benchmark_loop2

test_parity: test_parity.cpp engram_core.hpp traces.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_parity.cpp

benchmark: benchmark.cpp engram_core.hpp traces.hpp
	$(CXX) $(CXXFLAGS) -o $@ benchmark.cpp

test_parity_loop2: test_parity_loop2.cpp engram_loop2.hpp engram_core.hpp traces.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ test_parity_loop2.cpp

benchmark_loop2: benchmark_loop2.cpp engram_loop2.hpp engram_core.hpp traces.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ benchmark_loop2.cpp

test: test_parity test_parity_loop2
	./test_parity
	./test_parity_loop2

bench: benchmark
	./benchmark

bench-loop2: benchmark_loop2
	./benchmark_loop2

clean:
	rm -f test_parity benchmark test_parity_loop2 benchmark_loop2 results.csv results_loop2.csv
