CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Iinclude
BUILD_TS := $(shell date -u +%Y-%m-%dT%H:%M:%SZ)
DEFS     := -DQHAL_BUILD='"$(BUILD_TS)"'
PREFIX   ?= /usr/local

all: qhal_research qhal_research_tests qhal_research_abi_test qhal_research_fw_test

qhal_research: src/main.cpp $(wildcard include/qhal/*.hpp)
	$(CXX) $(CXXFLAGS) $(DEFS) src/main.cpp -o $@

qhal_research_tests: tests/test_all.cpp $(wildcard include/qhal/*.hpp)
	$(CXX) $(CXXFLAGS) tests/test_all.cpp -o $@

qhal_research_abi_test: tests/test_c_api.cpp src/research_c.cpp $(wildcard include/qhal/*.hpp include/qhal/*.h)
	$(CXX) $(CXXFLAGS) tests/test_c_api.cpp src/research_c.cpp -o $@

qhal_research_fw_test: tests/test_framework.cpp $(wildcard include/qhal/*.hpp)
	$(CXX) $(CXXFLAGS) tests/test_framework.cpp -o $@

test: qhal_research_tests qhal_research_abi_test qhal_research_fw_test qhal_research
	./qhal_research_tests
	./qhal_research_abi_test
	./qhal_research_fw_test
	./qhal_research selftest

clean:
	rm -f qhal_research qhal_research_tests qhal_research_abi_test qhal_research_fw_test

install: qhal_research
	install -m 0755 qhal_research $(PREFIX)/bin/

.PHONY: all test clean install
