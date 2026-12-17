# Backends

```cpp
class Backend {
    virtual Capabilities capabilities() const = 0;
    virtual Result run(const Circuit&, int shots, std::uint64_t seed) = 0;
};
```

`validate()` checks the circuit against the declared capabilities and throws
with a message naming the backend. `Result` carries counts, per-shot memory,
the seed, the backend name and a metrics map.

Built in: `StatevectorBackend` (ideal), `DensityMatrixBackend` (noise),
`PulseBackend` (pulse-derived noise).
