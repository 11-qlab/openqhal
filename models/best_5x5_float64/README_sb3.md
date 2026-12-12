# Upscaling the 5×5 PPO policy to 10×10 and 20×20 — no training, no rollouts

`sb3_5x5_stage3_final.zip` is a PPO policy (SB3 2.9.0) whose features extractor
`qhal.rl.features.AtomGridCNN` bakes the grid size into one place: the
flattening `Linear(64·N² + 1 → 256)`. Everything else — the two 3×3 convs, the
policy/value MLPs, the action and value heads — is grid-size free.

That single fact is what makes the upscale possible with weight-space
programming only.

## What is in the archive (recovered from the weights, not from your source)

| item | value |
|---|---|
| observation | `Box(-1, 1, (76,), float32)` = 3 binary planes of 5×5 + **1 scalar** (0.1538 in the saved `_last_obs`, i.e. a time fraction) |
| extractor | `Conv2d(3→32, 3×3, pad=1) → ReLU → Conv2d(32→64, 3×3, pad=1) → ReLU → Flatten → Linear(1601→256) → ReLU` |
| head width | 1601 = 64·25 + 1 — this is the only grid-dependent tensor |
| extractors | three copies (`features_extractor`, `pi_…`, `vf_…`), all identical weights |
| trunk | `policy_net 256→128`, `value_net 256→128` (Tanh), `action_net 128→40`, `value_net 128→1` |
| action | `Discrete(40)` |
| dtype | **float64** throughout |

## What the tool does

For each of the three extractors: conv kernels, norms and every MLP are copied
verbatim; the 1600 spatial columns of the head are re-tiled with a
nearest-neighbour 5×5 → N×N cell map and scaled by 25/N² (so the head's mean
response is preserved), while the **1 non-spatial column is copied untouched**.
Then the archive metadata is rewritten: `observation_space` (76 → 301 → 1201),
`policy_kwargs['features_extractor_kwargs']['grid_size']`, stale `_last_obs`,
and the Adam moments that belong to the resized head.

## Usage

```bash
python upscale_sb3.py sb3_5x5_stage3_final.zip --grids 10 20
python upscale_sb3.py in.zip --grid 10 -o out_10.zip --verify
python upscale_sb3.py in.zip --grid 20 --head-scale none      # no rescaling
```

`--verify` reloads the written zip with a real `PPO.load()` and runs `predict()`.
It needs `stable-baselines3`, `gymnasium`, and your `qhal` package on
`PYTHONPATH` — the extractor class is referenced by the archive, so SB3 must be
able to import it.

## What was checked

* 6 conv kernels + every MLP/head tensor: **bit-identical**.
* head: the 1 non-spatial column identical, mean response preserved to 3e-7 (10×10) and 2e-6 (20×20).
* `PPO.load()` + `predict()` on the written zips: obs (301,) → action 23/40, value −14.56; obs (1201,) → action 19/40, value −18.36.
* behaviour against the 5×5 policy on 64 random 5×5 observations upsampled to 10×10: feature cos-similarity **0.964**, per-sample action-logit correlation **0.887**, value correlation **0.728** (mean |Δv| 1.85 against mean |v| 15.8), argmax agreement 42%, and the 5×5 action sits on average **4.4th of 40** in the 10×10 logits.

That last line is the honest summary: the 10×10 policy is a *close neighbour* of
the 5×5 one, not the same policy. The grid genuinely changed, so identical
behaviour is not available without training.

## Two things this cannot do — read before training

**1. The action head is still 40-way.** `Discrete(40)` was sized for a 5×5 grid
(40 = 8 directions × 5, or whatever your wrapper encodes). A 10×10 grid needs
80 actions and 20×20 needs 160 if the encoding is (direction × row). This tool
does not invent them: it keeps the 40 logits. If your action encoding is
structured like that, tell me the layout and the head can be tiled the same way
(nearest-neighbour rows, rescaled) — that is a weight-space operation too, and
it is the piece that makes the upscaled policy actually controllable.

**2. Accuracy is unmeasured.** No environment ran here, so there is no success
rate for the 10×10 or 20×20 policy. Expect a drop, then fine-tune from these
weights — Adam moments are already resized, so `PPO.load(...).learn(...)` picks
up where the 5×5 run left off rather than from scratch.

Also note: on a 20×20 grid each conv output sees only a 9×9 window (two 3×3
convs), so the extractor's receptive field covers under a quarter of the grid.
That is the main structural reason to expect the 20×20 policy to need
fine-tuning more than the 10×10 one.
