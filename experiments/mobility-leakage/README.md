# Mobility-driven reconstruction in hierarchical FL

**Question.** In Cloud–Edge–Device hierarchical FL with secure aggregation, does
*client mobility* — devices re-associating with different edge servers across rounds —
let an honest-but-curious cloud reconstruct individual client updates?

**Short answer so far.** A *static* hierarchy is safe (the observation system is
rank-deficient), but even light mobility makes it solvable, and the recovered
time-averaged update stays accurate despite large round-to-round drift.

Umbrella idea: [`../../ideas/hfl-structural-leakage-dp.md`](../../ideas/hfl-structural-leakage-dp.md) ·
Motivating paper: [`../../papers/yu2026-topology-betrays-privacy.md`](../../papers/yu2026-topology-betrays-privacy.md)

---

## 1. Hypotheses

- **H1 — Multi-round leakage is *easier* in HFL than in DFL.** Yu et al. (CCS 2026) recover
  updates in decentralized FL only at `t = 0`, because across rounds the mixing
  coefficients compound into `Wᵏ` and stop being small. HFL re-synchronizes every round
  from the global model the cloud broadcasts, so the per-round coefficients never
  compound — the obstacle that limits Yu et al. to one round disappears.
- **H2 — Dynamics flip sign between DFL and HFL.** Time-varying topology is reported to
  *help* privacy in DFL, but in HFL mobility creates overlapping groups across rounds,
  which should *hurt* privacy. _(DFL half not yet tested here.)_

## 2. Threat model

- **Adversary:** honest-but-curious cloud (optionally colluding edges). It follows the
  protocol and only observes aggregates.
- **Secure aggregation (modelled, not cryptographic):** per round `t`, per edge `e`, the
  observer learns **only** the weighted sum of that edge's device updates, never an
  individual update. It also knows the membership `a(i,t)` and the per-device weights
  `n_i` (FedAvg sample counts).
- **Out of scope (defense directions):** hiding membership or `n_i`, and adding
  edge-level noise — see the idea note.

## 3. Method

![Method: mobility turns hierarchical secure aggregation into a solvable linear system](results/method.svg)


Each round `t`, device `i` starts from the broadcast global model `w⁽ᵗ⁾`, trains locally,
and produces an update `Δᵢ⁽ᵗ⁾ = wᵢ⁽ᵗ⁾ − w⁽ᵗ⁾`. The observer collects, for every edge `e`,

$$S_e^{(t)} = \sum_{i \,:\, a(i,t)=e} n_i\, \Delta_i^{(t)}.$$

Stack all `(t, e)` observations over a window of `T` rounds into `H`, and define the
membership matrix `A` with rows indexed by `(t, e)` and columns by device:
`A[(t,e), i] = n_i` if `a(i,t)=e`, else `0`. Then

$$H = A\,X, \qquad X_i = \text{(the device's update)}.$$

Treating each `Xᵢ` as constant over the window, the attacker solves the least-squares
system `X̂ = argmin ‖AX − H‖` and is evaluated by the cosine similarity between `X̂ᵢ`
and the **true time-averaged** update `(1/T)·Σₜ Δᵢ⁽ᵗ⁾`.

**Why a static tree is safe.** With fixed assignment, each device sits under one edge in
every round, so its column in `A` is a constant multiple of that edge's indicator across
all rows → `rank(A) = #edges < #devices`, and the system is underdetermined. Mobility
diversifies the rows and raises `rank(A)` toward `#devices`, at which point every client
is solvable.

| Grouping regime | Example | Leaks? |
|---|---|---|
| Disjoint, static | static HFL tree, single-round SA | No — `rank(A) = #edges` |
| Overlapping, same round | sparse DFL (Yu et al. 2026) | Yes |
| Same group, equal weights | fully-connected uniform DFL; So et al. fixed batches | No — identical rows |
| **Overlapping across rounds** | **HFL with mobility** | **Yes, unless updates change fast** |

## 4. Results

### 4.1 Preliminary verification — linear model, CPU _(done)_

Purpose: confirm the attack survives **real, correlated** FedAvg drift (not random
vectors) before committing GPU time. Setup: 1,499-image CIFAR-10 subset, linear softmax,
20 devices / 4 edges, Dirichlet non-IID `α = 0.3`, window `T = 80`. Figure:
[`results/hfl_mobility_leakage.png`](results/hfl_mobility_leakage.png).

| move prob `p` | `rank(A)` | median cosine | reading |
|:--:|:--:|:--:|---|
| 0.00 | 4 / 20 | ~0.35 | static tree — **not solvable (safe)** |
| 0.05 | 20 / 20 | ~0.86 | solvable within ~40–60 rounds |
| 0.10 | 20 / 20 | ~0.92 | |
| 0.30 | 20 / 20 | ~0.90 | |

- **Drift does not protect the client.** Per-round drift here is ~86% of the update's own
  norm, yet the time-averaged update is recovered at cosine ≈ 0.9.
- **Control (frozen updates, no drift):** cosine = 1.000 — the linear algebra is exact.

### 4.2 Main experiment — small CNN, GPU _(pending)_

Full hierarchical FedAvg, `SmallCNN` on full CIFAR-10, same grid. Results table to be
filled from `attack.png` / `run.log`:

| move prob `p` | `rank(A)` | median cosine | min cosine |
|:--:|:--:|:--:|:--:|
| 0.00 | _tbd_ | _tbd_ | _tbd_ |
| 0.05 | _tbd_ | _tbd_ | _tbd_ |
| 0.10 | _tbd_ | _tbd_ | _tbd_ |
| 0.30 | _tbd_ | _tbd_ | _tbd_ |

## 5. Files

| File | Role |
|---|---|
| `data.py` | CIFAR-10 load + Dirichlet non-IID split |
| `model.py` | `SmallCNN` (~0.27 M params) + flatten/unflatten helpers |
| `hfl.py` | hierarchical FedAvg with mobility → writes `log_p*.npz` (edge sums, membership, `n_i`, `true_avg`) |
| `attack.py` | multi-round least-squares reconstruction → `attack.png` |
| `run.sh` | runs `p ∈ {0, 0.05, 0.1, 0.3}` then the attack |
| `verify_download_subset.py`, `verify_linear.py` | §4.1 CPU verification (no GPU, no full download) |
| `results/` | figures |

## 6. Reproduce (GPU pod)

```bash
pip install --break-system-packages matplotlib      # torch + torchvision ship in the pytorch image
python hfl.py --rounds 3 --move_prob 0.1 --out smoke.npz    # smoke test (expect rank 7/20 — underdetermined)
python attack.py --logs smoke.npz --labels smoke --out smoke.png
nohup bash run.sh > run.log 2>&1 &                  # full run, detached
```

CIFAR-10 auto-downloads (`cs.toronto.edu` is slow, ~30 kB/s, one-time, cached in `./data`).
Each `log_p*.npz` is a few hundred MB.

## 7. Limitations

- Recovers the **time-averaged** update over the window, not a single round's — still
  enough for membership and property inference.
- SA is modelled by what the observer learns, not implemented cryptographically.
- Observer knows membership and `n_i`; hiding them is the defense to test next.
- Drift here is a random-walk / real-gradient proxy; the sign-flip half of H2 (DFL with
  changing topology) is not yet run.

## 8. Next steps

1. Fill §4.2 from the GPU run; compare against §4.1.
2. Sharper non-IID (`α = 0.1`) as a second data point.
3. Hidden weights → lattice attack (mHLCP), extending Yu et al. across rounds.
4. Defense: edge-level DP and/or mobility-aware batch-consistent clustering.
