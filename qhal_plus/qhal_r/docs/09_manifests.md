# Manifests

Every run can emit a JSON record:

```json
{"schema":"qhal.experiment/1","timestamp_utc":"...","software":{...},
 "backend":{"name":"...","shots":4000,"seed":99},
 "circuit":{"n_qubits":3,"depth":4,"gates":6,"qasm":"OPENQASM 2.0;..."},
 "counts":[{"bits":"000","count":1909}],
 "metrics":[{"name":"cx_leakage","value":0.0}]}
```

The writer is dependency-free and escapes control characters. The record is
enough to re-run the experiment and to audit which backend produced it.
