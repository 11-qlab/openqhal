#!/usr/bin/env bash
# One-shot verification: build, then run every suite and every external
# reference check, printing PASS/FAIL per item.
set -uo pipefail
cd "$(dirname "$0")"

pass=0
fail=0
run() {
    local name="$1"; shift
    local out
    if out=$("$@" 2>&1); then
        pass=$((pass + 1)); printf "PASS  %s\n" "$name"
    else
        fail=$((fail + 1)); printf "FAIL  %s\n" "$name"
        printf "%s\n" "$out" | tail -6 | sed 's/^/      /'
    fi
}

echo "== build =="
./build.sh || { echo "build failed - stopping"; exit 1; }

echo
echo "== test suites =="
run "physics unit tests"     ./qhal_research_tests
run "framework tests"        ./qhal_research_fw_test
run "C API test"             ./qhal_research_abi_test
run "layer tests v3"         ./qhal_research_layers_test
run "CLI golden values"      ./qhal_research selftest
run "per-module suites"      ./tests/run_all.sh

echo
echo "== external references =="
run "qiskit circuits"        ./qhal_research corpus corpus
run "qiskit mid-circuit"     ./qhal_research midcirc corpus_mid
run "qiskit conditionals"    ./qhal_research condcirc corpus_cond
run "qutip physics"          ./qhal_research physics corpus_physics/physics_cases.json
run "qutip qec"              ./qhal_research qecphys corpus_qec/qec_cases.json
run "qutip two-qubit"        ./qhal_research twoqphys corpus_twoq/twoq_cases.json
run "scipy calibration"      ./qhal_research calibphys corpus_calib/calib_cases.json
run "exact decoder"          ./qhal_research decoderphys corpus_decoder/decoder_cases.json
run "circuit decoder d3 p.008" ./qhal_research circuitdec corpus_circuit/d3_r3_p0.008.json
run "circuit decoder d3 p.015" ./qhal_research circuitdec corpus_circuit/d3_r3_p0.015.json
run "circuit decoder d5"       ./qhal_research circuitdec corpus_circuit/d5_r5_p0.008.json
run "density-matrix cond"      ./qhal_research dmcond corpus_cond
run "density-matrix midcirc"   ./qhal_research dmcond corpus_mid

echo
echo "== new layers =="
run "classical feed-forward" ./qhal_research feedforward
run "scheduler"              ./qhal_research sched
run "planner sweep"          ./qhal_research sweep
run "drift tracking"         ./qhal_research drift
run "device model"           ./qhal_research device
run "analysis (layer 8)"     ./qhal_research analysis
run "hardware round-trip"    ./qhal_research hw roundtrip /tmp/qhal_hw_verify.json
run "hardware compare"       ./qhal_research hw compare /tmp/qhal_hw_verify.json

echo
printf "%d passed, %d failed\n" "$pass" "$fail"
[ "$fail" -eq 0 ] || exit 1
