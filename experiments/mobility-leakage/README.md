# Mobility-driven reconstruction in hierarchical FL

**Question.** In Cloud–Edge–Device hierarchical FL with secure aggregation, does
*client mobility* — devices re-associating with different edge servers across rounds —
let an honest-but-curious cloud reconstruct individual client updates?

**Short answer.** A *static* hierarchy is safe (the observation system is
rank-deficient), but even 5% client mobility per round makes it solvable, and recovery
of each client's time-averaged update rises with mobility. On a CNN the fidelity is
lower than on a linear model (cosine 0.59–0.85 vs ~0.9), but it still **leaks a real
property**: at `p = 0.3` the attack infers a client's dominant class as accurately as the
true update would (0.50, 5× random). Leakage scales with mobility and needs the system to
be well-conditioned, not merely full-rank (§4.3).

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
- **Cloud sync:** one edge aggregation per cloud round (`K_edge = 1`); clients always
  restart from the broadcast global model. `K_edge > 1` is an ablation (§9C).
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

### 4.2 Main experiment — small CNN, GPU _(done, 2026-12-02)_

Full hierarchical FedAvg, `SmallCNN` (0.27 M params) on full CIFAR-10, 20 devices / 4 edges,
Dirichlet `α = 0.3`, 80 rounds, final test accuracy ≈ 0.66 across all settings.

![CNN results](results/cnn_attack_summary.png)

| move prob `p` | `rank(A)` | median cosine | min cosine |
|:--:|:--:|:--:|:--:|
| 0.00 | **4 / 20** | 0.37 | 0.03 |
| 0.05 | 20 / 20 | 0.59 | 0.21 |
| 0.10 | 20 / 20 | 0.72 | 0.11 |
| 0.30 | 20 / 20 | 0.85 | 0.28 |

- **Control holds:** the static tree stays rank-4 (cosine 0.37 ≈ chance) — mobility is
  necessary and sufficient to break the system.
- **Dose-response:** median recovery rises monotonically with mobility (0.59 → 0.72 → 0.85).
  Crucially, `rank(A)` is already full (20) at *every* `p > 0`, so the gain is **not** about
  rank — it reflects the **conditioning** of `A`: more mobility → better-conditioned system
  → higher-fidelity recovery. Rank is necessary; conditioning drives fidelity.
- **Non-linearity costs the attacker (risk B, confirmed):** the CNN recovers below the
  linear proxy (0.59–0.85 vs ~0.9 at the same `T`), because the 80 updates sit at 80
  different parameter points. The worst-device cosine is low and noisy (0.03–0.28), so
  per-device leakage is uneven. This is exactly why a downstream metric (§9B) is needed to
  turn "cosine" into "leakage".

_Figure regenerated from the four `run.log` summary points by `results/make_cnn_fig.py`;
the full per-round curve (`attack.png`) is produced on the cluster by `attack.py`._

### 4.3 Downstream leakage — property inference _(done, 2026-12-02)_

Does a *recovered* update reveal a client's private property? Readout (assumption-light):
the final layer's per-class weight-update magnitude is larger for the classes a client
trained on, so we predict each client's **dominant class** from its recovered vector and
compare against inference from the true update (oracle) and a random baseline. Reuses the
saved logs, no retraining (`property_inference.py`).

![Property inference](results/property_inference.png)

| move prob `p` | recovered (attack) | true update (oracle) | random |
|:--:|:--:|:--:|:--:|
| 0.00 | 0.20 | 0.55 | 0.10 |
| 0.05 | 0.20 | 0.60 | 0.10 |
| 0.10 | 0.40 | 0.50 | 0.10 |
| 0.30 | **0.50** | 0.50 | 0.10 |

- **Leakage is real (answers §9B).** At `p = 0.3` the attack infers the dominant class as
  well as if it held the true update (0.50 = oracle, 5× random) — the recovered vector
  carries a private property, not just a high cosine.
- **Conditioning, not rank, drives leakage.** At `p = 0.05` the system is already full-rank
  (cosine 0.59) yet property inference is only 0.20: the recovered vector has the right
  shape but not enough fine structure. Leakage climbs with mobility (0.20 → 0.40 → 0.50),
  mirroring the conditioning trend in §4.2.
- **These are a lower bound.** The oracle itself is only ~0.5–0.6 because the fc2-magnitude
  readout is deliberately crude; a trained readout would lift both oracle and recovered.
- **Caveat:** `N = 20` makes accuracy coarse (steps of 0.05) and noisy — repeat over seeds
  for error bars before publishing.

### 4.4 Defense attempt — edge-level DP _(done, 2026-12-02)_

Does adding Gaussian noise to each released edge sum (`H -> H + E`, aggregate-level DP at
the edge) stop the attack? Swept as noise-to-signal ratio NSR = noise std / RMS(edge sums);
reuses the logs, no retraining (`edge_dp.py`).

![Edge-DP](results/edge_dp.png)

| NSR | 0 | 0.01 | 0.03 | 0.1 | 0.3 | 1.0 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| p=0.3 cosine | 0.85 | 0.85 | 0.85 | 0.85 | 0.84 | 0.72 |
| p=0.3 property acc | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| p=0.1 cosine | 0.72 | 0.72 | 0.72 | 0.72 | 0.70 | 0.61 |
| p=0.1 property acc | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 | 0.45 |

- **The attack is strongly noise-tolerant.** Edge noise equal to the full signal (NSR=1.0)
  only drops cosine 0.85 -> 0.72 and leaves dominant-class inference at the oracle (0.50).
  At NSR <= 0.3 it is essentially unaffected.
- **Why:** the multi-round system is ~16x overdetermined (`T*K = 320` equations for 20
  unknowns), so least squares averages i.i.d. per-release noise down by ~4x; and the target
  is a time-average, which is inherently noise-robust.
- **Implication:** naive edge-DP with fixed per-release noise does **not** defend — the
  noise needed would be several times the signal, destroying utility (training is already
  wrecked at NSR=1.0, yet the class still leaks). A principled defense must **scale noise
  with the number of releases** (DP composition over rounds) — the bridge to proper DP
  accounting (Fed RDT).
- **Note:** this NSR sweep is not (eps,delta)-calibrated. The calibrated version — noise set via
  a clip bound `C`, (eps,delta) under T-round composition, and the utility cost — is **§4.5**, and
  it shows the complementary failure: noise large enough to matter destroys utility at any budget.
  This empirically tempers the "aggregate DP -> 0%" claim: here heavy aggregate noise does not
  even reach 25%.

### 4.5 Defense attempt — calibrated client-level DP _(done, 2026-12-03)_

The principled version of §4.4: train with a real DP mechanism and measure the attack **and**
utility at the same (eps, delta). Uniform weighting, so one client's L2 sensitivity to its edge
sum is exactly the clip `C`; edge noise `N(0,(z*C)^2)` per coordinate gives noise multiplier `z`;
T=80 rounds, full participation -> T-fold RDP composition (`hfl_dp.py`, `dp_tradeoff.py`).
delta = 1e-5.

![DP trade-off](results/dp_tradeoff.png)

| z | 0 | 0.25 | 0.5 | 1.0 | 2.0 | 3.42 | 6.2 | 11.6 |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| eps | inf | 1291 | 331 | 91 | 31 | 16 | 8.0 | 4.0 |
| property leak (recovered) | 0.45 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| property leak (oracle) | 0.60 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| utility (test acc) | **0.694** | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |

- **There is no usable (eps, delta).** Any `z > 0` — even `eps ~ 1291`, a vacuous budget —
  collapses test accuracy to chance (0.10 on CIFAR-10). The model survives only at `z = 0`.
- **This is the `sqrt(P)/N` penalty, not an untuned clip.** `norm_probe.py` shows per-client
  update norms sit at median ~0.9, max ~1.86 — **below `C = 2.0`, so clipping never binds** and
  the noise is already at the floor the sensitivity allows. Analytically, the injected noise norm
  is `sqrt(K)*z*C/N * sqrt(P)`; with P ~= 270k and N = 20, even a tuned `C = 0.9` and the smallest
  worthwhile `z = 0.1` put the noise at **~15x the per-round aggregate signal** (norm ~0.3).
  Noise only matches signal at `z ~= 0.006` — i.e. effectively no noise, infinite eps.
- **Why it matters.** In the small-cohort HFL regime (few clients per edge, realistic for
  cross-silo / edge-server deployments), coordinate-wise DP strong enough to mask the structural
  leak injects noise orders of magnitude larger than the signal and destroys utility. Clip tuning
  cannot close the gap; only a much larger `N` or a lower-dimensional model would move the frontier.
- **Combined with §4.4, both forms of payload noise fail:** small per-release noise is averaged
  out by the overdetermined multi-round system (§4.4); noise large enough to matter wrecks training
  (§4.5). Perturbing the *payloads* is a dead end here — which is the motivation for perturbing the
  *structure* (anonymizing the routing), tested next in §4.6.

_Caveat: utility is a single seed; the `sqrt(P)/N` argument is the general claim. Scaling N to the
hundreds, or using pretrained / lower-dim features, would shift the privacy-utility frontier and is
left to future work._

### 4.6 Hidden membership — de-anonymization _(synthetic feasibility done, 2026-12-02)_

The flagship question: if the cloud is **not told** who is grouped with whom (membership
hidden — the natural "anonymize routing" defense), can it still break privacy? In the uniform
setting the membership matrix is binary, so with persistent per-client signatures this is a
noisy Hidden Subset Sum Problem. **Attack:** alternating membership<->signature recovery
(guess membership -> solve each client's signature by least squares -> re-assign each round's
devices to groups to match the observed sums -> repeat); `hidden_a_synth.py`.

![Hidden-A synthetic](results/hidden_a_synth.png)

Synthetic (N=20, K=4, random groupings, persistent signature + per-round drift; accuracy =
fraction of (round, device) assignments recovered, random = 0.25):

| drift | T=30 | T=60 | T=120 |
|:--:|:--:|:--:|:--:|
| 0.00 | 1.00 | 1.00 | 1.00 |
| 0.05 | 0.70 | 1.00 | 1.00 |
| 0.10 | 0.62 | 0.82 | 0.99 |
| 0.30 | 0.47 | 0.50 | 0.47 |
| 0.60+ | ~0.45 | ~0.45 | ~0.45 |

- **Hidden membership IS recoverable** at low-to-moderate drift, and **more rounds compensate
  for drift** (drift 0.1: T=120 -> 0.99). This is first evidence that anonymizing the routing
  does not, by itself, stop the attack — the flagship claim.
- It degrades to better-than-random-but-unreliable (~0.45) once drift >= 0.3.
- **Make-or-break next:** the *effective* drift of real CIFAR signatures. The full update drifts
  ~0.86 (§4.2, failure zone), but the distinctive fc2 class-direction is likely far more stable.
  Step 2 (`hidden_a_real.py`) runs the attack on the fc2 slice of a real uniform log.

## 5. Files

| File | Role |
|---|---|
| `data.py` | CIFAR-10 load + Dirichlet non-IID split |
| `model.py` | `SmallCNN` (~0.27 M params) + flatten/unflatten helpers |
| `hfl.py` | hierarchical FedAvg with mobility → writes `log_p*.npz` (edge sums, membership, `n_i`, `true_avg`) |
| `attack.py` | multi-round least-squares reconstruction → `attack.png` |
| `property_inference.py` | dominant-class leakage from recovered updates (reuses logs, no retraining) → `property_inference.png` |
| `edge_dp.py` | defense test: edge-DP recovery-vs-noise curve (reuses logs, no retraining) → `edge_dp.png` |
| `eps_dp.py` | ⚠ post-hoc ε-DP; noise mis-scaled under n_i-weighting (superseded by `hfl_dp.py`) — keep for the RDP helper |
| `hfl_dp.py` | DP training variant (clip + calibrated noise, uniform weighting); stores final test acc; measures attack AND utility at a real ε |
| `norm_probe.py` | diagnostic: per-client update-norm distribution (to set clip `C` sensibly) |
| `dp_tradeoff.py` | §4.5 leak-vs-utility curve on one ε axis (reads `hfl_dp.py` logs) → `dp_tradeoff.png` |
| `hidden_a_synth.py` | hidden-membership (de-anonymization) attack — synthetic feasibility → `hidden_a_synth.png` |
| `hidden_a_real.py` | de-anonymization attack on the fc2 slice of a real uniform log (§4.6 Step 2) |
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
2. ~~Downstream privacy metric~~ **done (§4.3):** dominant-class inference reaches the oracle
   at `p = 0.3`. Next: a *trained* readout (lift the oracle) and multiple seeds for error
   bars; then membership inference.
3. Sharper non-IID (`α = 0.1`) as a second data point.
4. Hidden membership → mHSSP; hidden weights are large (`n_i` ∈ 100s–1000s) so are **not** a free port of Yu's small-entry lattice attack (§9A).
5. ~~Edge-DP recovery-vs-noise curve~~ **done (§4.4):** attack is noise-tolerant; naive
   edge-DP fails.
6. ~~(eps,delta)-calibrated DP + utility~~ **done (§4.5):** no usable budget — the `sqrt(P)/N`
   penalty collapses utility at any ε; payload noise is a dead end. Motivates structural defense.
7. **Structural defense (flagship):** `hidden_a_real.py` on a real uniform log — does hiding the
   routing stop the attack? `K_edge > 1` ablation (§9C); mobility-aware batch-consistent clustering.

## 9. Reviewer questions to address

**A. Known `A` (least squares) vs hidden `A` (lattice).** The current threat model gives
the attacker membership `a(i,t)` and weights `n_i`, so recovery is ordinary least squares —
structurally like SHARE's multi-round re-clustering or Dekker et al.'s summation systems,
inviting *"why not just anonymize device-to-edge routing?"*. Hiding `A` answers this, but
note the regime: hiding **membership only** gives a binary matrix (mHSSP, clean analogue of
Yu et al.); hiding **weights too** makes the entries the sample counts `n_i` ∈ 100s–1000s,
which violate the *small-entry* assumption lattice reduction needs. So step 3 is **not** a
free port of Yu's attack — recover binary membership (mHSSP) and handle weights separately,
or quantize. This is both the answer to the objection and an honest limit of the attack.

**B. Time-averaged updates on a non-linear CNN (most important).** Cosine ≈ 0.9 to the
time-averaged update `(1/T)Σ_t Δ_i^{(t)}` on a *linear* model (§4.1) need not transfer to
`SmallCNN`, where the 80 updates are gradients at 80 different parameter points and the
average may be a smeared object that resists inversion. **Mitigation (required for a strong
claim):** pair the reconstruction with a downstream privacy metric — property inference
under the Dirichlet split first, then membership inference (as Lam et al. did on FedAvg) —
to show the cosine translates to real leakage.

**C. Cloud-sync frequency `K_edge`.** The method assumes every round restarts from the
cloud model `w^{(t)}` (`K_edge = 1`), which this code does. Practical HFL (Wainakh et al.,
Shahid et al.) often runs several edge-only aggregations before a cloud sync. With
`K_edge > 1`, a cloud-level attacker loses the clean per-round reset (localized mixing
returns), **but a colluding edge still observes every sub-step**, so the attack persists at
the edge. State `K_edge = 1` in the setup and test `K_edge > 1` as an ablation.

**D. Defenses vs literature.**
- **Edge-level DP.** Yu et al.: local DP leaves the structure intact (`A(X+E)`), while
  aggregate-level DP breaks the *exact* attack — but their noise-tolerant variant still
  recovers ~25–50%, **not 0%**. So test edge-DP as a **recovery-vs-σ curve** against the
  least-squares attack, not as a clean defeat.
- **Mobility-aware batch-consistent clustering.** Mirrors So et al. (2023): constrain
  participation sets across rounds so `rank(A)` stays deficient — i.e. force the system back
  into the "disjoint / repeated-rows" regime that does not leak.
