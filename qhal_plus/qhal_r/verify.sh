#!/usr/bin/env bash
# One-shot verification: build, then run every suite and every external
# reference check, printing PASS/FAIL per item.
set -uo pipefail
cd "$(dirname "$0")"

# Fast by default; the expensive physics sweeps are opt-in so the everyday
# loop stays quick without any check being deleted.
#   ./verify.sh            fast verification
#   ./verify.sh --physics  adds the physics sweeps
#   ./verify.sh --all      everything
MODE=""
FULL=""
case "${1:-}" in
    --physics|--all) MODE="--physics"; FULL="1" ;;
esac
if [ -z "$FULL" ]; then
    echo "(fast mode: ./verify.sh --physics adds the expensive sweeps)"
fi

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

echo "== syntax (no compiler needed) =="
python3 tools/syntax_check.py || { echo "syntax errors - stopping"; exit 1; }
echo
echo "== build =="
# A build failure has two very different causes: the code is broken, or the
# sandbox cannot fork.  Repeated compiles leak child processes that this
# environment never reaps, and once the process table fills the compiler fails
# with "Resource temporarily unavailable" - which looks exactly like a code
# failure and is not one.  Distinguish them before blaming the source.
zombies=0
for d in /proc/[0-9]*; do
    read -r line < "$d/stat" 2>/dev/null || continue
    set -- $line
    [ "${3:-}" = "Z" ] && zombies=$((zombies + 1))
done
# A fork test alone is too late: the table can have room when verify.sh starts
# and fill during the build, which is exactly what happened.  Count the zombies
# and refuse up front while there is still room to say so clearly.
# The real limit is the cgroup pids ceiling, not a guess.  Read it when it is
# there: pids.max = 4096 with 4091 zombies leaves five slots, which is enough to
# fork a shell and not enough to spawn a compiler.
limit=""
current=""
[ -r /sys/fs/cgroup/pids.max ] && limit=$(cat /sys/fs/cgroup/pids.max 2>/dev/null)
[ -r /sys/fs/cgroup/pids.current ] && current=$(cat /sys/fs/cgroup/pids.current 2>/dev/null)
near_full=0
case "$limit" in
    ''|*[!0-9]*) near_full=0 ;;
    *) [ -n "$current" ] && [ $((limit - current)) -lt 200 ] && near_full=1 ;;
esac
if [ "${QHAL_SKIP_BUILD:-0}" = "1" ]; then
    # No build, so the process table does not matter.  The preflight used to run
    # before this branch, which meant the escape hatch it advertised could never
    # be used - the script exited 2 before reading the flag.
    echo "skipped (QHAL_SKIP_BUILD=1): verifying the binaries already on disk"
else
    if [ "$near_full" = "1" ] || [ "$zombies" -gt 4000 ] || ! sh -c ':' 2>/dev/null; then
        echo "CANNOT BUILD: the process table is nearly exhausted (${zombies} zombie processes${current:+, ${current} of ${limit} pids in use})."
        echo "This is the environment, not the code. Nothing was built or checked."
        echo "Options: run on a fresh sandbox, or set QHAL_SKIP_BUILD=1 to verify"
        echo "the binaries already on disk."
        exit 2
    fi
    ./build.sh || { echo "build failed - stopping"; exit 1; }
fi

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
run "gate metrics"           ./qhal_research gate
run "convergence"            ./qhal_research converge
run "drive leakage"          ./qhal_research drive
run "leakage resonance"      ./qhal_research leakscan
run "DRAG"                   ./qhal_research drag
if [ -n "$FULL" ]; then
run "iSWAP"                  ./qhal_research iswap
fi
run "cross-resonance CX model" ./qhal_research cx
run "anomaly discovery"       ./qhal_research discover
run "null calibration"        ./qhal_research calibrate
run "mechanism test"          ./qhal_research mechanism
run "rare-event discovery"    ./qhal_research rare
run "simultaneous coverage"   ./qhal_research coverage
run "blind benchmark"         ./qhal_research blind
run "readout confounding"     python3 tools/readout_confounding.py
run "hardware round-trip"    ./qhal_research hw roundtrip /tmp/qhal_hw_verify.json
run "hardware compare"       ./qhal_research hw compare /tmp/qhal_hw_verify.json

echo
printf "%d passed, %d failed\n" "$pass" "$fail"
[ "$fail" -eq 0 ] || exit 1
