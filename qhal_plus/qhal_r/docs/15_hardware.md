# Hardware backend adapter (Layer 7)

## Why the framework does not speak HTTP

The C++ framework has no external dependencies. Adding a TLS stack to submit
a circuit would break that, and would put credentials inside the binary.

Instead the network boundary is a **file**:

```
C++  --(qhal_research hw export)-->  circuit.qasm
                                          |
                              tools/openquantum_submit.py
                                          |
                                     result.json
                                          |
C++  --(qhal_research hw import)-->  Result
```

The framework writes OpenQASM 2.0 (which it already produces) and reads counts
back as JSON. Nothing in the framework stores, logs or transmits a secret.

## Credentials

Never in this repository, never in a source file, never in a commit.

The bridge reads them in this order:

1. `OPENQUANTUM_CLIENT_ID` + `OPENQUANTUM_CLIENT_SECRET` environment variables
2. `OPENQUANTUM_SDK_KEY` — path to the provider's key file
3. `~/.openquantum_sdk_key.json`

The organization id comes from `OPENQUANTUM_ORGANIZATION_ID`. It is not
hardcoded here because it identifies the account.

The bridge prints only the credential *shape* (prefix, lengths), never the
secret, so a malformed key is caught without exposing it.

## Usage

```sh
./qhal_research hw export circuit.qasm
python3 tools/openquantum_submit.py circuit.qasm -o result.json
./qhal_research hw import result.json
```

`openquantum_submit.py` defaults to `--backend qr:sim --engine SCARLET_CPU`,
both of which are free simulators on the provider's public plan. A QPU backend
takes minutes per call because the provider's `submit_job` blocks until the
job finishes.

## What is verified and what is not

**Verified offline:** the round-trip. `hw roundtrip` simulates a Bell circuit,
writes the bridge's JSON, reads it back and asserts the counts and shots are
identical and the distribution distance is zero. A malformed file (counts that
do not sum to the shot count) is rejected rather than silently accepted.

```
./qhal_research hw roundtrip
shots 4000 -> 4000   counts identical: yes
distribution distance: 0.000e+00
```

**Live submission — verified once, on a simulator backend.**

The first end-to-end run succeeded on 2026-12-21 against `qr:sim`:

```
job dc4bb8cc-9397-41cb-ba29-6a741c688832   1024 shots
counts: {'00': 522, '11': 502}
```

Analysis:

| check | result |
|---|---|
| deviation from 50/50 | +10 counts = **+0.62 sigma** |
| ideal runs at least this far from 512 | 57.4% of 2000 simulated |
| `01` or `10` events | **0 of 1024** |

The counts are consistent with an ideal Bell state, and the complete absence
of `01`/`10` is the signature of real entanglement: a product state would put
roughly 512 shots there.

What this proves: the whole path works — QASM export, credential handling,
submission, result download, JSON import, and the framework's own parsing of
the provider's counts.

What it does not prove: **`qr:sim` is a simulator, not a QPU.** This validates
the plumbing, not the platform's hardware noise. No QPU job has been run.

The submitter's failure paths were executed in the build sandbox; its success
path (a real submission) was performed on the user's machine, since the sandbox
cannot reach the provider.

**Bridge error paths — executed.** With `openquantum-sdk` 1.2.3 installed
and correctly-shaped dummy credentials, every failure path was run against the
build sandbox's blocked network:

| case | behaviour | exit |
|---|---|---|
| wrong credential shape | caught before any network call | 1 |
| missing organization id | says to set it; never hardcoded | 1 |
| missing circuit file | `no such circuit file: ...` | 1 |
| no arguments | usage | 1 |
| auth fails (network) | names the host, gives the cause, prints `Nothing was submitted and no credits were spent.` | 2 |
| `--dry-run` past auth | prints the job config, sends nothing | 0 |

The sandbox cannot reach the auth host, so these runs fail at the TLS
handshake rather than authenticating — which is exactly the path that needed
exercising. `--list-backends` reaches the same auth gate and fails the same
way.

## Running on a QPU

The default backend `qr:sim` is a simulator and is free. A QPU costs credits
and, because the provider's `submit_job` blocks until the job finishes, a
single call can sit for minutes of queue time.

Do it in this order, and nothing spends by accident:

```sh
# 1. what can this account see, and what does each backend need?
python3 tools/openquantum_submit.py --list-backends

# 2. validate credentials, org and circuit without submitting
python3 tools/openquantum_submit.py circuit.qasm --backend iqm:emerald \
        --engine <engine-from-step-1> --dry-run

# 3. submit (this spends credits and blocks)
python3 tools/openquantum_submit.py circuit.qasm --backend iqm:emerald \
        --engine <engine-from-step-1> -o result.json

# 4. score it
./qhal_research hw compare result.json
```

`--dry-run` authenticates and validates but sends nothing, so a wrong engine
name or a missing organization id is caught before any credit is spent.

`hw compare` scores a result against the ideal Bell distribution that
`hw export` produces: per-outcome sigma, total variation distance, and a
chi-square. On the first live `qr:sim` run it reported:

```
bits      count   observed      ideal    sigma
00          522     0.5098     0.5000    +0.62
11          502     0.4902     0.5000    -0.62
total variation distance: 0.0098
chi-square vs ideal:      0.781 (2 dof)
verdict: consistent with an ideal Bell state
```

On a QPU expect a larger distance — that is the hardware noise this layer
exists to measure, not a failure.

## When it fails

### `Temporary failure in name resolution` / `NameResolutionError`

The auth host is `id.openquantum.com` (the platform's Keycloak base). If DNS
cannot resolve it, no credential will work, however valid:

```sh
getent hosts id.openquantum.com          # should print an address
curl -sS -o /dev/null -w '%{http_code}\n' https://id.openquantum.com
```

A VPN, a restricted network, a broken `/etc/resolv.conf`, or simply being
offline all produce this. It is not a credential problem and not an SDK
problem. The bridge now reports it as such instead of dumping a traceback, and
exits 2 without submitting anything.

### `error: hardware: cannot open ...` or `counts sum to N but shots is M`

The CLI reports these and exits 1. It used to abort with `std::terminate`,
which is a bug that was fixed: any thrown error now prints `error: <what>` and
returns a non-zero status.

## Attribution

The provider's public plan requires citation of results in any publication.
The platform states this at submission time and points to its citation
guidelines. Check the provider's current policy before publishing numbers that
came from it; this applies to the `qr:sim` result recorded above.
