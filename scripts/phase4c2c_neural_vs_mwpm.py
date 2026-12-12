"""Phase 4C.2c (novel): 3D-CNN neural decoder vs MWPM on identical shots.

Why this works where the orphaned weights did not:
  - Stim exposes `circuit.get_detector_coordinates()`, giving (t, x, y)
    for every detector. We scatter detector events into a (T, H, W)
    voxel grid WITHOUT needing the missing preprocessing code.
  - We train a small 3D CNN from scratch (pure torch, no
    torch_geometric needed on aarch64).
  - Both decoders are evaluated on the SAME held-out shots,
    with Wilson 95% CIs.

Honest expectation from the literature: a CNN of this size may match or
modestly beat MWPM at d=5 (~20% LER reduction reported for larger
models, Phys. Rev. 2025). An MLP alone does not beat MWPM. If the
measured gap is ~0, that is the result — small models do not capture
the correlations MWPM already exploits.
"""
from __future__ import annotations

import math
import numpy as np
import stim
import stabilizer_qec as sq
import torch
import torch.nn as nn


# ---- Voxelization via Stim detector coordinates --------------------------

def build_voxel_mapper(circuit: stim.Circuit):
    """Return a function that maps detection_events -> (T, H, W) grid."""
    coords = circuit.get_detector_coordinates()
    # coords: {det_idx: [t, x, y]}
    ts = [v[0] for v in coords.values()]
    xs = [v[1] for v in coords.values()]
    ys = [v[2] for v in coords.values()]
    t_min, t_max = int(min(ts)), int(max(ts))
    x_min, x_max = int(min(xs)), int(max(xs))
    y_min, y_max = int(min(ys)), int(max(ys))
    shape = (t_max - t_min + 1, x_max - x_min + 1, y_max - y_min + 1)
    idxs = np.array([det for det in sorted(coords.keys())], dtype=np.int64)
    grid = np.zeros((len(idxs), 3), dtype=np.int64)
    for row, det in enumerate(idxs):
        t, x, y = coords[det]
        grid[row] = (int(t) - t_min, int(x) - x_min, int(y) - y_min)

    def mapper(events_batch: np.ndarray) -> np.ndarray:
        # events_batch: (n_shots, n_detectors)
        vox = np.zeros((events_batch.shape[0], 1, *shape), dtype=np.float32)
        for row in range(events_batch.shape[0]):
            fired = np.nonzero(events_batch[row])[0]
            for det in fired:
                t, x, y = grid[det]
                vox[row, 0, t, x, y] = 1.0
        return vox

    return mapper, shape


# ---- 3D CNN ---------------------------------------------------------------

class CNN3D(nn.Module):
    def __init__(self, in_ch: int = 1, hidden: int = 32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(in_ch, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv3d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv3d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.body(x).squeeze(-1)


# ---- Helpers ---------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def sample(circuit: stim.Circuit, shots: int, seed: int):
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)
    return dets, obs[:, 0].astype(np.int64)


def mwpm_errors(circuit, dets, obs):
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = sq.Matching(dem, enable_correlations=False)
    pred = matching.decode_batch(dets, threads=0)
    return int(np.sum((pred[:, 0] != obs)))


# ---- Main ------------------------------------------------------------------

def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    # Standard d=5 rotated surface code, r=5, SD6 noise at p=0.01
    p = 0.01
    d = 5
    r = 5

    circuit = sq.memory_circuit(distance=d, rounds=r, p=p)
    mapper, voxel_shape = build_voxel_mapper(circuit)
    print(f"== Neural vs MWPM: d={d}, r={r}, p={p} ==")
    print(f"  voxel shape (T,H,W) = {voxel_shape}")

    # Generate data
    n_train, n_test = 20_000, 10_000
    train_dets, train_obs = sample(circuit, n_train, seed=1)
    test_dets, test_obs = sample(circuit, n_test, seed=2)

    print(f"  train: {n_train} shots, MWPM LER = "
          f"{mwpm_errors(circuit, train_dets, train_obs)/n_train:.4e}")
    print(f"  test : {n_test} shots, MWPM LER = "
          f"{mwpm_errors(circuit, test_dets, test_obs)/n_test:.4e}")

    # Build voxels (memory-heavy for d=5 r=5 — do in chunks if OOM)
    print("  voxelizing ...")
    X_train = mapper(train_dets)
    X_test = mapper(test_dets)
    y_train = torch.from_numpy(train_obs.astype(np.float32))
    y_test = torch.from_numpy(test_obs.astype(np.float32))

    # Train
    device = "cpu"
    model = CNN3D(in_ch=1, hidden=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    batch = 256
    epochs = 8

    X_t = torch.from_numpy(X_train).to(device)
    print(f"  training {epochs} epochs, batch={batch} ...")
    for ep in range(epochs):
        perm = torch.randperm(X_t.size(0))
        total = 0.0
        n_batches = 0
        for i in range(0, X_t.size(0), batch):
            idx = perm[i:i + batch]
            xb = X_t[idx]
            yb = y_train[idx].to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += loss.item()
            n_batches += 1
        print(f"    epoch {ep+1:2d}/{epochs}  loss={total/n_batches:.4f}")

    # Evaluate neural on held-out test
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, X_test.shape[0], batch):
            xb = torch.from_numpy(X_test[i:i + batch]).to(device)
            logits = model(xb)
            preds.append((logits > 0).long().cpu())
    pred_nn = torch.cat(preds).numpy()
    nn_errors = int(np.sum(pred_nn != test_obs))
    nn_rate = nn_errors / n_test
    nn_lo, nn_hi = wilson(nn_errors, n_test)

    mwpm_errors_test = mwpm_errors(circuit, test_dets, test_obs)
    mwpm_rate = mwpm_errors_test / n_test
    mwpm_lo, mwpm_hi = wilson(mwpm_errors_test, n_test)

    print()
    print("== Held-out test results ==")
    print(f"  MWPM : {mwpm_errors_test}/{n_test}  LER={mwpm_rate:.4e}  "
          f"[{mwpm_lo:.2e},{mwpm_hi:.2e}]")
    print(f"  CNN3D: {nn_errors}/{n_test}  LER={nn_rate:.4e}  "
          f"[{nn_lo:.2e},{nn_hi:.2e}]")

    # Verdict: use non-overlapping CIs only
    if nn_hi < mwpm_lo:
        verdict = f"neural < MWPM (CIs separate, ~{mwpm_rate/nn_rate:.2f}x lower LER)"
    elif nn_lo > mwpm_hi:
        verdict = f"neural > MWPM (CIs separate, ~{nn_rate/mwpm_rate:.2f}x higher LER)"
    else:
        verdict = "CIs overlap — no statistically significant difference"
    print(f"  Verdict: {verdict}")
    print()
    print("  Honest scope: this is ONE d=5 code, ONE p, ONE seed, small CNN.")
    print("  Literature reports ~20% lower LER for larger NN decoders at d=5")
    print("  (Phys. Rev. 2025). If this CNN does not beat MWPM, the likely")
    print("  reasons are model capacity, training data size, and the fact that")
    print("  MWPM is already near-optimal for depolarizing noise.")


if __name__ == "__main__":
    main()
