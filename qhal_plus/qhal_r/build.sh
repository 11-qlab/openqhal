#!/usr/bin/env bash
# Build without CMake. Uses g++, clang++, or the Zig toolchain (zig c++),
# whichever is on PATH.
set -euo pipefail
cd "$(dirname "$0")"

if command -v g++ >/dev/null 2>&1; then CXX=g++
elif command -v clang++ >/dev/null 2>&1; then CXX=clang++
elif command -v zig >/dev/null 2>&1; then CXX="zig c++"
else echo "no C++ compiler found (need g++, clang++, or zig)" >&2; exit 1; fi

STAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "compiler: $CXX  build: $STAMP"
$CXX -O2 -std=c++20 -Wall -Wextra -Iinclude -DQHAL_BUILD="\"$STAMP\"" src/main.cpp -o qhal_research
$CXX -O2 -std=c++20 -Wall -Wextra -Iinclude tests/test_all.cpp -o qhal_research_tests
$CXX -O2 -std=c++20 -Wall -Wextra -Iinclude tests/test_c_api.cpp src/research_c.cpp -o qhal_research_abi_test
$CXX -O2 -std=c++20 -Wall -Wextra -Iinclude tests/test_framework.cpp -o qhal_research_fw_test
$CXX -O2 -std=c++20 -Wall -Wextra -Iinclude tests/test_layers.cpp -o qhal_research_layers_test
echo "built ./qhal_research, ./qhal_research_tests, ./qhal_research_abi_test, ./qhal_research_fw_test, ./qhal_research_layers_test"
