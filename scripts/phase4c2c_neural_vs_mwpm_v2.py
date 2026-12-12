"""Neural vs MWPM: fixed regime (below threshold) and architecture."""
from __future__ import annotations
import math
import numpy as np
import stim
import stabilizer_qec as sq
import torch
import torch.nn as nn


def build_voxel_mapper(circuit):
    coords = circuit.get_detector_coordinates()
    ts = [v[0] for v in coords.values()]
    xs = [v[1] for v in coords.values()]
    ys = [v[2] for v in coords.values()]
    t0, x0, y0 = int(min(ts)), int(min(xs)), int(min(ys))
    shape = (int(max(ts))-t0+1, int(max(xs))-x0+1, int(max(ys))-y0+1)
    grid = np.zeros((len(coords), 3), dtype=np.int64)
    for det, (t, x, y) in coords.items():
        grid[det] = (int(t)-t0, int(x)-x0, int(y)-y0)
    def mapper(events):
        vox = np.zeros((events.shape[0], 1, *shape), dtype=np.float32)
        for row in range(events.shape[0]):
            for det in np.nonzero(events[row])[0]:
                t, x, y = grid[det]
                vox[row, 0, t, x, y] = 1.0
        return vox
    return mapper, shape


class CNN3D(nn.Module):
    def __init__(self, shape, hidden=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(1, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv3d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv3d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        flat = hidden * shape[0] * shape[1] * shape[2]
        self.head = nn.Sequential(nn.Linear(flat, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


CKPT_DIR = "qhal_plus/error_correction/checkpoints/cnn3d"
import os
os.makedirs(CKPT_DIR, exist_ok=True)


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k/n; denom = 1+z*z/n
    c = (p+z*z/(2*n))/denom
    m = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return (max(0, c-m), min(1, c+m))


def main():
    torch.manual_seed(0); np.random.seed(0)
    p = 0.005   # BELOW threshold: d=5 should work
    d, r = 5, 5
    circuit = sq.memory_circuit(distance=d, rounds=r, p=p)
    mapper, shape = build_voxel_mapper(circuit)
    print(f"== Fair neural vs MWPM: d={d}, r={r}, p={p} (below threshold) ==")
    print(f"  voxel shape = {shape}")

    n_train, n_test = 50_000, 10_000
    sampler_tr = circuit.compile_detector_sampler(seed=1)
    tr_d, tr_o = sampler_tr.sample(n_train, separate_observables=True)
    sampler_te = circuit.compile_detector_sampler(seed=2)
    te_d, te_o = sampler_te.sample(n_test, separate_observables=True)
    tr_o = tr_o[:, 0].astype(np.int64)
    te_o = te_o[:, 0].astype(np.int64)

    dem = circuit.detector_error_model(decompose_errors=True)
    m = sq.Matching(dem, enable_correlations=False)
    mwpm_test_errors = int(np.sum((m.decode_batch(te_d, threads=0)[:, 0] != te_o)))
    print(f"  MWPM LER on test: {mwpm_test_errors/n_test:.4e}")

    X_tr = mapper(tr_d); X_te = mapper(te_d)
    ckpt_path = os.path.join(CKPT_DIR, f"cnn_d{d}_r{r}_p{p:.4f}_v2.pt")

    model = CNN3D(shape, hidden=64)
    if os.path.exists(ckpt_path):
        print(f"  LOADING cached checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.BCEWithLogitsLoss()
        X_t = torch.from_numpy(X_tr); y_t = torch.from_numpy(tr_o.astype(np.float32))
        batch = 128; epochs = 25
        for ep in range(epochs):
            perm = torch.randperm(X_t.size(0))
            loss_sum = 0.0; nb = 0
            for i in range(0, X_t.size(0), batch):
                idx = perm[i:i+batch]
                opt.zero_grad()
                out = model(X_t[idx])
                loss = loss_fn(out, y_t[idx])
                loss.backward(); opt.step()
                loss_sum += loss.item(); nb += 1
            if (ep+1) % 5 == 0:
                print(f"  epoch {ep+1:2d}/{epochs}  loss={loss_sum/nb:.4f}")
        torch.save({"state_dict": model.state_dict(),
                    "shape": shape, "hidden": 64},
                   ckpt_path)
        print(f"  SAVED checkpoint: {ckpt_path}")

    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, X_te.shape[0], batch):
            logits = model(torch.from_numpy(X_te[i:i+batch]))
            preds.append((logits > 0).long())
    pred = torch.cat(preds).numpy()
    nn_err = int(np.sum(pred != te_o))
    nn_lo, nn_hi = wilson(nn_err, n_test)
    mw_lo, mw_hi = wilson(mwpm_test_errors, n_test)

    print()
    print("== Results ==")
    print(f"  MWPM : {mwpm_test_errors}/{n_test}  [{mw_lo:.2e},{mw_hi:.2e}]")
    print(f"  CNN3D: {nn_err}/{n_test}  [{nn_lo:.2e},{nn_hi:.2e}]")
    if nn_hi < mw_lo:
        print(f"  Verdict: neural < MWPM by {mwpm_test_errors/max(nn_err,1):.2f}x (CIs separate)")
    elif nn_lo > mw_hi:
        print(f"  Verdict: neural > MWPM by {nn_err/max(mwpm_test_errors,1):.2f}x")
    else:
        print("  Verdict: CIs overlap — no significant difference")


if __name__ == "__main__":
    main()
