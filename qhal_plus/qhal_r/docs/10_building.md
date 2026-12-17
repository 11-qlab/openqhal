# Building

| Path | Command |
|---|---|
| script | `./build.sh` |
| CMake | `cmake -B build && cmake --build build && ctest --test-dir build` |
| make | `make && make test` |

`build.sh` picks g++, clang++ or `zig c++`. The build stamp is supplied by the
build system via `-DQHAL_BUILD=...`, not `__DATE__`, which some compilers
reject as non-reproducible.

Requires C++20. No external dependencies.
