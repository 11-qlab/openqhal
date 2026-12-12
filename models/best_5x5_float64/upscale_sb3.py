#!/usr/bin/env python3
"""
upscale_sb3.py - grow a Stable-Baselines3 policy trained on an N x N grid into
a policy for a larger grid, with no training and no environment rollouts.

Weight-space programming only:
  * every conv kernel, norm, MLP, action head and value head is copied verbatim;
  * the one place the grid size is baked into the weights - the features
    extractor's flattening Linear, in_features = channels*N*N + extra - is
    re-laid-out by a nearest-neighbour cell map;
  * the archive metadata (observation space, grid_size kwarg, _last_obs) is
    rewritten so PPO.load() accepts it.

Nothing here can invent new knowledge: the larger policy is a well-formed,
exactly-reproducible re-layout of the small one. See "What is guaranteed".

Usage
-----
  python upscale_sb3.py sb3_5x5_stage3_final.zip --grids 10 20
  python upscale_sb3.py in.zip --grid 10 -o out_10.zip --verify
  python upscale_sb3.py in.zip --grid 20 --head-scale none   # no rescaling

  --verify needs `pip install stable-baselines3 gymnasium` and the project that
  defines the custom features extractor (qhal.rl.features.AtomGridCNN) on
  PYTHONPATH; without it the archive is still written, just not reload-tested.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pickle
import shutil
import sys
import tempfile
import types
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# --------------------------------------------------------------------------
# archive io
# --------------------------------------------------------------------------
class Archive:
    def __init__(self, path: str):
        self.path = path
        self.files: Dict[str, bytes] = {}
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                self.files[n] = z.read(n)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for n, b in self.files.items():
                z.writestr(n, b)
        os.replace(tmp, path)

    # -- pickled blobs inside `data` --------------------------------------
    def data(self) -> dict:
        return json.loads(self.files["data"].decode())

    def set_data(self, d: dict) -> None:
        self.files["data"] = json.dumps(d).encode()

    def policy_sd(self) -> Dict[str, torch.Tensor]:
        return torch.load(io.BytesIO(self.files["policy.pth"]), map_location="cpu",
                          weights_only=False)


def torch_bytes(obj) -> bytes:
    """torch.save to a temp file: saving a big state straight into BytesIO trips
    'unexpected pos' inside torch's zip writer."""
    fd, tmp = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        with open(tmp, "rb") as f:
            return f.read()
    finally:
        os.unlink(tmp)


def unpickle_blob(obj: dict):
    return pickle.loads(base64.b64decode(obj[":serialized:"]))


def pickle_blob(value) -> dict:
    return {":type:": f"<class '{type(value).__module__}.{type(value).__qualname__}'>",
            ":serialized:": base64.b64encode(pickle.dumps(value)).decode()}


def _install_stub_package(dotted: str) -> None:
    """Make `qhal.rl.features.AtomGridCNN` resolvable without importing the real
    project: pickling a dict that merely *refers* to the class then writes the
    correct module path back out."""
    class _Stub(types.ModuleType):
        def __getattr__(self, name):
            cls = type(name, (), {"__module__": self.__name__, "__qualname__": name})
            setattr(self, name, cls)
            return cls

    parts = dotted.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        if name not in sys.modules:
            sys.modules[name] = _Stub(name)


# --------------------------------------------------------------------------
# structure
# --------------------------------------------------------------------------
class Head:
    """One features extractor: conv stack + flattening Linear."""

    def __init__(self, prefix: str, convs: List[str], head_key: str,
                 sd: Dict[str, torch.Tensor], n_old: int, extra: int):
        self.prefix = prefix
        self.convs = convs
        self.head_key = head_key
        self.out_ch = sd[convs[-1]].shape[0]
        self.in_ch = sd[convs[0]].shape[1]
        self.n_old = n_old            # spatial cells per channel
        self.extra = extra            # non-spatial columns appended to the head


def find_heads(sd: Dict[str, torch.Tensor]) -> List[Head]:
    convs = [k for k, v in sd.items() if v.dim() == 4 and k.endswith(".weight")]
    if not convs:
        raise SystemExit("no 2-D conv weights found in policy.pth")
    prefixes = sorted({k.rsplit(".cnn.", 1)[0] for k in convs})
    heads = []
    for p in prefixes:
        ck = sorted([k for k in convs if k.rsplit(".cnn.", 1)[0] == p],
                    key=lambda k: int(k.split(".")[-2]))
        lin = [k for k, v in sd.items()
               if v.dim() == 2 and k.startswith(p + ".linear.") and k.endswith(".weight")]
        if not lin:
            raise SystemExit(f"{p}: no flattening Linear found under .linear.*")
        heads.append((p, ck, sorted(lin, key=lambda k: int(k.split(".")[-2]))[0]))
    return heads


def grid_from_metadata(data: dict, obs_dim: int, in_ch: int, head_in: int, out_ch: int,
                       override: Optional[int]) -> Tuple[int, int]:
    """Return (grid, extra) and check the whole layout adds up."""
    grid = override
    if grid is None:
        try:
            kw = unpickle_blob(data["policy_kwargs"])
            grid = kw.get("features_extractor_kwargs", {}).get("grid_size")
        except Exception:
            grid = None
    if grid is None:
        side = int(round((head_in / out_ch) ** 0.5))
        grid = side if side * side * out_ch <= head_in else int(round((obs_dim / in_ch) ** 0.5))
    extra = obs_dim - in_ch * grid * grid
    if extra < 0 or head_in != out_ch * grid * grid + extra:
        raise SystemExit(
            f"layout check failed: obs_dim={obs_dim}, in_ch={in_ch}, grid={grid}, "
            f"head_in={head_in}, out_ch={out_ch}. Expected head_in == "
            f"out_ch*grid^2 + (obs_dim - in_ch*grid^2). Pass --src-grid if the "
            f"grid size was recorded wrongly.")
    return int(grid), int(extra)


# --------------------------------------------------------------------------
# the re-layout
# --------------------------------------------------------------------------
def _nn_map(side_old: int, side_new: int) -> torch.Tensor:
    i = torch.arange(side_new)
    old = torch.clamp((i * side_old) // side_new, max=side_old - 1)
    return (old[:, None] * side_old + old[None, :]).reshape(-1)


def retile_head(W: torch.Tensor, out_ch: int, n_old: int, n_new: int, extra: int,
                factor: float) -> torch.Tensor:
    """(out, out_ch*n_old + extra) -> (out, out_ch*n_new + extra)."""
    out_dim = W.shape[0]
    Ws = W[:, : out_ch * n_old].reshape(out_dim, out_ch, n_old)
    Wo = W[:, out_ch * n_old:]
    side_old, side_new = int(round(n_old ** 0.5)), int(round(n_new ** 0.5))
    idx = _nn_map(side_old, side_new)
    Ws_new = Ws[:, :, idx] * factor
    return torch.cat([Ws_new.reshape(out_dim, out_ch * n_new), Wo], dim=1).contiguous()


def upscale(arch: Archive, new_grid: int, head_scale: str = "auto",
            src_grid: Optional[int] = None) -> Tuple[Archive, dict]:
    data = arch.data()
    sd = arch.policy_sd()

    obs = unpickle_blob(data["observation_space"])
    obs_dim = int(np.prod(obs.shape))
    raw_heads = find_heads(sd)
    p0, ck0, lin0 = raw_heads[0]
    out_ch, in_ch = sd[ck0[-1]].shape[0], sd[ck0[0]].shape[1]
    head_in = sd[lin0].shape[1]
    grid, extra = grid_from_metadata(data, obs_dim, in_ch, head_in, out_ch, src_grid)

    n_old, n_new = grid * grid, new_grid * new_grid
    factor = {"auto": n_old / n_new, "none": 1.0}[head_scale] if isinstance(head_scale, str) \
        else float(head_scale)

    new_sd = {k: v.clone() for k, v in sd.items()}
    touched = []
    for p, convs, lin in raw_heads:
        oc = sd[convs[-1]].shape[0]
        if sd[lin].shape[1] != oc * n_old + extra:
            raise SystemExit(f"{p}: head shape {tuple(sd[lin].shape)} does not match "
                             f"{oc}*{n_old}+{extra}")
        new_sd[lin] = retile_head(sd[lin], oc, n_old, n_new, extra, factor)
        touched.append(lin)

    out = Archive.__new__(Archive)
    out.path = arch.path
    out.files = dict(arch.files)
    out.files["policy.pth"] = torch_bytes(new_sd)
    del new_sd, sd
    import gc; gc.collect()          # keep the peak low for big grids

    # --- observation space ------------------------------------------------
    import gymnasium as gym
    new_obs_dim = in_ch * n_new + extra
    new_space = gym.spaces.Box(low=np.float32(-1.0), high=np.float32(1.0),
                               shape=(new_obs_dim,), dtype=np.float32)
    data["observation_space"] = pickle_blob(new_space)

    # --- policy_kwargs.grid_size -----------------------------------------
    try:
        kw = unpickle_blob(data["policy_kwargs"])
        if "features_extractor_kwargs" in kw:
            kw["features_extractor_kwargs"]["grid_size"] = int(new_grid)
        data["policy_kwargs"] = pickle_blob(kw)
    except Exception as e:
        _install_stub_package("qhal.rl.features")
        kw = unpickle_blob(data["policy_kwargs"])
        if "features_extractor_kwargs" in kw:
            kw["features_extractor_kwargs"]["grid_size"] = int(new_grid)
        data["policy_kwargs"] = pickle_blob(kw)
        print(f"[warn] policy_kwargs re-pickled with a stub class ({type(e).__name__})")

    # --- stale rollout state ---------------------------------------------
    if "_last_obs" in data and data["_last_obs"] is not None:
        data["_last_obs"] = pickle_blob(np.zeros((1, new_obs_dim), dtype=np.float32))
    if data.get("_last_original_obs") is not None:
        data["_last_original_obs"] = pickle_blob(np.zeros((1, new_obs_dim), dtype=np.float32))
    out.set_data(data)

    # --- optimizer moments that belong to the resized head ----------------
    # SB3 2.9 requires this file to exist, so it is always written back.
    opt_note = "untouched"
    if "policy.optimizer.pth" in out.files:
        old_shape = tuple(arch.policy_sd()[touched[0]].shape)
        new_head_shape = (old_shape[0], out_ch * n_new + extra)
        opt = torch.load(io.BytesIO(arch.files["policy.optimizer.pth"]),
                         map_location="cpu", weights_only=False)
        n_fixed = 0
        try:
            for st in opt.get("state", {}).values():
                for k, v in list(st.items()):
                    if torch.is_tensor(v) and tuple(v.shape) == old_shape:
                        st[k] = retile_head(v, out_ch, n_old, n_new, extra, factor)
                        n_fixed += 1
                gc.collect()
            opt_note = f"{n_fixed} moment tensors re-tiled"
        except Exception as e:
            # memory or shape trouble: fresh (zero) Adam moments, same shape
            for st in opt.get("state", {}).values():
                for k, v in list(st.items()):
                    if torch.is_tensor(v) and tuple(v.shape) == old_shape:
                        st[k] = torch.zeros(new_head_shape, dtype=v.dtype)
            opt_note = f"moments zeroed ({type(e).__name__})"
        out.files["policy.optimizer.pth"] = torch_bytes(opt)
        del opt; gc.collect()

    info = {"from_grid": grid, "to_grid": new_grid, "extra_features": extra,
            "head_in": (head_in, out_ch * n_new + extra), "head_scale": factor,
            "heads": [t for t in touched], "obs_dim": (obs_dim, new_obs_dim),
            "optimizer": opt_note}
    return out, info


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
def check_layout(src: Archive, made: Archive, info: dict) -> bool:
    sd0, sd1 = src.policy_sd(), made.policy_sd()
    ok = True
    if list(sd0) != list(sd1):
        print("[check] key order changed"); ok = False
    for k, v in sd0.items():
        if v.shape == sd1[k].shape:
            same = torch.equal(v, sd1[k])
            if not same:
                print(f"[check] {k}: same shape but values differ"); ok = False
        else:
            print(f"[check] {k}: {tuple(v.shape)} -> {tuple(sd1[k].shape)} (re-laid-out)")
    # conv weights must be untouched
    convs = [k for k, v in sd0.items() if v.dim() == 4]
    ok &= all(torch.equal(sd0[k], sd1[k]) for k in convs)
    print(f"[check] {len(convs)} conv kernels bit-identical: "
          f"{all(torch.equal(sd0[k], sd1[k]) for k in convs)}")

    # head: tail columns untouched, mean response preserved
    n_old = info["from_grid"] ** 2
    n_new = info["to_grid"] ** 2
    for k in info["heads"]:
        W0, W1 = sd0[k].float(), sd1[k].float()
        extra = info["extra_features"]
        tail0 = W0[:, -extra:] if extra else None
        tail1 = W1[:, -extra:] if extra else None
        tail_ok = bool(torch.equal(tail0, tail1)) if extra else True
        oc = (W0.shape[1] - extra) // n_old
        F = torch.randn(oc, n_old)
        e = torch.randn(extra) if extra else torch.zeros(0)
        y0 = F.reshape(-1) @ W0[:, : oc * n_old].T
        if extra:
            y0 = y0 + e @ tail0.T
        Fn = F[:, _nn_map(int(n_old ** 0.5), int(n_new ** 0.5))]
        y1 = (Fn.reshape(-1) @ W1[:, : oc * n_new].T)
        if extra:
            y1 = y1 + e @ tail1.T
        rel = (y1.mean() - y0.mean()).abs().item() / max(y0.mean().abs().item(), 1e-12)
        print(f"[check] {k}: tail columns identical={tail_ok}, "
              f"head mean response rel.diff={rel:.2e}")
        ok &= tail_ok and rel < 1e-5
    return ok


def check_loadable(path: str, obs_dim: int) -> bool:
    try:
        from stable_baselines3 import PPO
    except Exception as e:
        print(f"[check] reload skipped: stable-baselines3 not importable ({e})")
        return False
    try:
        model = PPO.load(path, device="cpu")
    except Exception as e:
        print(f"[check] reload FAILED: {type(e).__name__}: {e}")
        return False
    obs = np.zeros((1, obs_dim), dtype=np.float32)
    obs[0, : obs_dim - 1] = np.random.randint(0, 2, obs_dim - 1)
    obs[0, obs_dim - 1] = 0.5
    try:
        act, _ = model.predict(obs, deterministic=True)
        v = model.policy.predict_values(torch.as_tensor(obs)).item()
    except Exception as e:
        print(f"[check] reload ok but forward FAILED: {type(e).__name__}: {e}")
        return False
    print(f"[check] PPO.load + predict ok: obs {model.observation_space.shape}, "
          f"action {int(act[0])}/{model.action_space.n}, value {v:+.3f}")
    return bool(0 <= int(act[0]) < model.action_space.n) and np.isfinite(v)


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive", help="source .zip (PPO/A2C save)")
    p.add_argument("--grids", nargs="+", type=int, help="target grids, e.g. 10 20")
    p.add_argument("--grid", type=int, help="one target grid")
    p.add_argument("--src-grid", type=int, help="override the recorded source grid")
    p.add_argument("-o", "--out", help="output .zip (single target only)")
    p.add_argument("--outdir", default=".", help="output directory")
    p.add_argument("--head-scale", default="auto",
                   help="'auto' (default) keeps the head's mean response, "
                        "'none' copies columns untouched, or a number")
    p.add_argument("--verify", action="store_true",
                   help="check the result and try a real PPO.load()")
    a = p.parse_args(argv)

    targets = ([a.grid] if a.grid else []) + list(a.grids or [])
    if not targets:
        p.error("give --grid or --grids")
    if a.out and len(targets) > 1:
        p.error("-o takes one target; use --outdir for several")

    src = Archive(a.archive)
    base = os.path.splitext(os.path.basename(a.archive))[0]
    print(f"source : {a.archive}")
    all_ok = True
    for g in targets:
        made, info = upscale(src, g, head_scale=a.head_scale, src_grid=a.src_grid)
        out = a.out or os.path.join(a.outdir, f"{base}_{g}x{g}.zip")
        made.save(out)
        print(f"-> {out}")
        print(f"   grid {info['from_grid']}x{info['from_grid']} -> {g}x{g}; "
              f"obs {info['obs_dim'][0]} -> {info['obs_dim'][1]} "
              f"({info['extra_features']} non-spatial features kept); "
              f"head {info['head_in'][0]} -> {info['head_in'][1]}; "
              f"scale {info['head_scale']:.4g}; optimizer {info['optimizer']}")
        if a.verify:
            all_ok &= check_layout(src, made, info)
            made.files = {}          # free the archive bytes before reloading it
            import gc; gc.collect()
            all_ok &= check_loadable(out, info["obs_dim"][1])
    if a.verify:
        print("[verify] PASS" if all_ok else "[verify] FAIL")
        return 0 if all_ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
