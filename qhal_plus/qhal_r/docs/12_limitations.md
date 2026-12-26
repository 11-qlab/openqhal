# Limitations

- The pulse backend is not a multi-qubit pulse simulation. Gates are budgeted
  individually and the errors drive a density-matrix run.
- Leakage is converted to depolarising noise, which is optimistic.
- The CZ and CX models have no drive and cannot produce leakage of their own:
  their error comes from T1/T2. `cr_drive_error` does produce leakage but has
  no target gate, so it reports a population deficit rather than a process
  error. The backend adds a coherent term from one to a leakage term from the
  other.
- The density-matrix backend runs shot by shot when a circuit has a
  conditional or a mid-circuit measurement, so it is exact but O(shots) slower
  than the vectorised fast path used for trailing measurements.
- The repetition code is a single syndrome round with no ancilla reset.
- Surface-code logical-error curves need a real decoder and are not here.
- No hardware backend is validated.
