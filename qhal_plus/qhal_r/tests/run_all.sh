#!/usr/bin/env bash
# Build and run every per-module suite.
set -uo pipefail
cd "$(dirname "$0")/.."
if command -v g++ >/dev/null 2>&1; then CXX=g++
elif command -v clang++ >/dev/null 2>&1; then CXX=clang++
elif command -v zig >/dev/null 2>&1; then CXX="zig c++"
else echo "no C++ compiler found" >&2; exit 1; fi

fail=0
for src in tests/test_*.cpp; do
  name=$(basename "$src" .cpp)
  extra=""
  [ "$name" = "test_c_api" ] && extra="src/research_c.cpp"
  if ! $CXX -O2 -std=c++20 -Wall -Wextra -Iinclude -Itests "$src" $extra -o "/tmp/$name" 2>/tmp/$name.log; then
    echo "BUILD FAIL $name"; sed -n '1,6p' /tmp/$name.log; fail=1; continue
  fi
  "/tmp/$name" || fail=1
done
exit $fail
