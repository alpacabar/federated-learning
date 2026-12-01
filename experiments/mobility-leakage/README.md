# Experiment: mobility-driven multi-round leakage in hierarchical FL

Tests whether **client mobility** (devices moving between edge servers across rounds)
lets an honest-but-curious cloud invert secure-aggregation outputs and recover
individual client updates in hierarchical FedAvg.

Background idea: [../../ideas/hfl-structural-leakage-dp.md](../../ideas/hfl-structural-leakage-dp.md)

## The threat model
Secure aggregation (SA) is modelled, not cryptographic: the observer (cloud) sees,
per round per edge, only the **weighted sum** of that edge's device updates, plus the
membership and device weights `n_i`. Individual updates are never revealed to the
attack — they are saved to disk only as ground truth for evaluation.

The attack stacks edge sums across a window of rounds into `H = A · X`, where `A` is
the (edge-round × device) membership matrix and `X` the per-device updates, and solves
least squares for each device's **time-averaged** update. A static tree gives `rank(A) = #edges < #devices`
(not solvable); mobility raises the rank to `#devices` and the system inverts.

## Files
- `data.py` — CIFAR-10 + Dirichlet non-IID split across devices
- `model.py` — small CNN (~0.27 M params)
- `hfl.py` — hierarchical FedAvg with mobility; writes `log_p*.npz` (edge sums, membership, n_i, true_avg)
- `attack.py` — multi-round least-squares reconstruction; writes `attack.png`
- `run.sh` — four mobility settings (p = 0, 0.05, 0.1, 0.3) then the attack
- `verify_download_subset.py`, `verify_linear.py` — in-workspace sanity check on a
  CIFAR-10 subset with a linear softmax model (no GPU). Produces `results/hfl_mobility_leakage.png`.

## Run (GPU pod)
```bash
pip install --break-system-packages matplotlib      # torch + torchvision already in the pytorch image
python hfl.py --rounds 3 --move_prob 0.1 --out smoke.npz   # smoke test first
python attack.py --logs smoke.npz --labels smoke --out smoke.png
bash run.sh                                          # full experiment
```
CIFAR-10 auto-downloads; `cs.toronto.edu` is slow (~30 kB/s) but it's one-time and
caches to `./data`. Each `log_p*.npz` is a few hundred MB (stores every edge-sum vector).

## Preliminary result (verification, linear model, CIFAR-10 non-IID α=0.3, 20 devices / 4 edges)
See `results/hfl_mobility_leakage.png`. Recovery = median cosine between the recovered
and the true time-averaged per-device update.

| move prob p | rank(A) | cos (T=80) | note |
|---|---|---|---|
| 0.0 (static tree) | 4 / 20 | ~0.35 | not solvable — safe (acyclic tree, case 1) |
| 0.05 | 20 / 20 | ~0.86 | solvable within ~40–60 rounds |
| 0.1  | 20 / 20 | ~0.92 | |
| 0.3  | 20 / 20 | ~0.90 | |

Control (frozen updates, no drift): cos = 1.000 — confirms the linear algebra is exact.
Round-to-round drift here is large (per-round deviation ≈ 86% of update size) yet the
**time-averaged** update is still recovered at cos ≈ 0.9, i.e. drift does not protect the client.

## Caveats
- Recovers the time-averaged update over the window, not any single round's update.
- Observer is assumed to know membership and `n_i`; hiding these is the defense direction.
- The GPU CNN run will shift the exact numbers vs this linear check; the shape should hold.
