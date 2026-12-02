# 🚧 Developing idea: structural leakage of grouped secure aggregation in HFL, and whether hierarchical DP stops it

_Status: **active — first attack result in (2026-12-02), see Results below** · exploring defense + other options · Possible fit: ITRC 2세부 (2027)_

Combines two candidate areas (anonymous clustering and hierarchical DP) into one possible attack → defense paper. Everything here is provisional.

---

## Core concept
Grouping updates into smaller aggregates (sparse DFL neighbourhoods, HFL clusters, SHARE's random clusters) turns secure aggregation into a **system of linear equations**:

> When groups **overlap** and give enough **independent equations on the same unknowns**, the system can be inverted to expose private updates. Disjoint groups, symmetric weights, or fast-changing updates block it.

| Case | Example | Leaks? |
|---|---|---|
| 1. Disjoint groups | Static HFL tree, single-round SHARE | No: no shared unknowns |
| 2. Overlapping groups, same round | Sparse DFL (Yu et al.); **SHARE with repeated re-clustering** | **Yes** |
| 3. Same group, equal weights | Fully connected uniform DFL; So et al.'s fixed batches | No: identical rows (already a known defense, Multi-RoundSecAgg) |
| 4. Overlap only across rounds | HFL with client mobility; partial participation | Only if updates change slowly (or values are constant, as in federated analytics) |

---

## Area 1: Grouping leaks, and hiding membership may not fix it

### Key finding (to verify)
SHARE (arXiv 2110.02940, §4): *"in every global epoch, all participating clients are clustered randomly into groups … the server only learns the average within the cluster … we can repeat this process multiple times in a global epoch to aid in reducing variance."*
→ Repeating within one epoch means **the same updates averaged over different random groups**, which is case 2. With N clients, cluster size k and R repetitions, there are about R·N/k equations on N unknowns, so exact recovery is likely once R ≈ k.
- [ ] Check Algorithm 1: does the server know the cluster assignments?

### Original proposal (anonymous / topology-oblivious clustering)
Hide cluster sizes, overlapping memberships and participation counts from both upper-tier and group servers (building on Wainakh et al. 2020 and So et al. 2023).

**Concerns found:**
- **Prior work:** FedCAPrivacy (arXiv 2503.23292) uses an oblivious shuffle to hide participants during clustering. AnoFel (PoPETs 2025) offers anonymous dynamic participation. The novelty would have to be the **hierarchical** version.
- **The edge server sees physical connections** (radio, IP, base station). Hiding sizes from it needs dummy traffic or anonymous channels, which conflicts with the 경량화 goal. AnoFel notes participation anonymity is impossible without network-layer anonymity.
- **Hiding membership may be insufficient:** with roughly constant values, the hidden binary membership matrix is mHSSP-structured, so the lattice attack may recover it.
- [ ] Verify the "Anonymous Random Walk" mention in Wainakh et al. (EuroS&P Workshops 2020, 4-page vision paper) before citing it.

---

## Area 2: Group-level (CDP) vs local DP in HFL

### Gap as originally stated
Wainakh et al.: users in trusted groups relax local noise while group servers add noise to aggregates. Yu et al.: LDP doesn't stop lattice recovery, CDP does.

### Corrections
- ⚠️ **Not "CDP → 0%".** CDP breaks the **exact** lattice attack, but Yu et al.'s **noise-tolerant variant** (§5.5, augmented basis) still recovers **about 25–50%** of true vectors.
- ⚠️ **Hierarchical DP is not new:** Chandrasekaran et al., "Hierarchical FL with Privacy" (IEEE BigData 2024; HFL sits between LDP and CDP, and they claim robustness to reconstruction), and Lin & Brinton, H2FDP (MobiHoc).

### The likely real gap
DP covers these attacks in theory (post-processing), *if ε is meaningful*. The open questions are about the theory–practice gap:
- **a. Attack-breaking noise vs DP noise:** the minimum σ that defeats (i) SHARE-style multi-grouping decoding and (ii) the noise-tolerant lattice attack, compared with the σ needed for a meaningful ε. Either outcome is interesting. (Links to my Fed RDT accounting work: reported ε can be badly off.)
- **b. Re-grouping composition:** SHARE's R repetitions reduce variance but each spends privacy budget (about √R composition). What is the best R for a given budget?
- **c. Noise source / trust:** SHARE has no trusted group server, so the noise must come from **distributed DP** (client noise shares plus SA). An HFL edge adding noise must be trusted. State who is protected from whom.
- ⚠️ "Lattice-breaking noise" has **no formal guarantee**: present it as an empirical lower bound next to the formal DP upper bound.

---

## Results so far (updated 2026-12-02)
Multi-round attack on HFL mobility — full write-up and figures in
[../experiments/mobility-leakage/](../experiments/mobility-leakage/). CIFAR-10 non-IID
(Dirichlet α=0.3), 20 devices / 4 edges, 80 rounds.

1. **Verification (linear model):** static tree unsolvable (rank 4/20); ≥5% mobility →
   full rank; time-averaged update recovered at cos ≈ 0.86–0.92 despite ~86% per-round
   drift. Drift does **not** protect the client.
2. **Main run (SmallCNN):** same control (rank 4, cos 0.37), mobility makes it solvable,
   recovery rises with mobility (cos 0.59 → 0.72 → 0.85 for p = 0.05/0.1/0.3). Lower than
   the linear proxy — the 80 updates sit at 80 parameter points (expected). Rank is full at
   every p>0, so **conditioning, not rank, drives fidelity**.
3. **Downstream leakage (property inference):** dominant-class inference from the
   *recovered* update reaches the true-update oracle at p = 0.3 (0.50, 5× random) — the
   recovered vector carries a real private property, not just a high cosine. Confirms the
   attack matters, with honest caveats (crude readout = lower bound; N=20 is coarse).

**Takeaway:** in HFL, client mobility turns secure aggregation into a solvable, leaky
system across rounds — the hierarchy's per-round global sync keeps the structure invertible,
unlike DFL where coefficients compound. Next: harden property inference (trained readout +
seeds), then the defense side (edge-level DP curve, mobility-aware clustering).

## Possible combined plan (small steps)
| Step | What | Output |
|---|---|---|
| 1 | Attack SHARE's repeated re-clustering with no noise: repetitions needed for exact recovery | Attack result; could be a short paper on its own |
| 2 | Add noise (distributed / group-level): find the σ that stops linear decoding and the noise-tolerant lattice attack | Attack-breaking noise threshold |
| 3 | Compare with formal (ε, δ) and its composition over R re-groupings | Theory vs practice gap |
| 4 | Utility under non-IID data (MedMNIST setup from Fed RDT?) | Trade-off curves |

Working title: *"Does hierarchical DP really stop structural attacks on grouped secure aggregation?"*

---

## Other options still on the table
1. **Lattice gradient disaggregation without side channels:** Lam et al. (ICML 2021) needed side channels for the participation matrix. With constant values, `H = A·X` with binary A is mHSSP, so it might be recoverable from aggregates alone. Novelty check: Li et al. 2024 (arXiv 2409.14260).
2. **Drift vs leakage (rate-distortion lens):** reconstruction error vs per-round drift δ and rounds T, and the per-round noise needed. Fits Fed RDT.
3. **HFL with mobility:** SA guarantees when *physics* (handovers) chooses the groups; rank-growth under Markov mobility; batch-consistent hierarchical aggregation. See [hfl-secure-aggregation-leakage.md](hfl-secure-aggregation-leakage.md).
4. **Is hiding membership enough?** Lattice recovery of hidden binary membership (follow-up to option 1, overlaps with Area 1).

## References
- Yu, Ji, Bjerva, Li. When Topology Betrays Privacy. CCS 2026. [arXiv 2609.08476](https://arxiv.org/abs/2609.08476)
- Velicheti et al. SHARE: Secure Byzantine-Robust Distributed Learning via Clustering. [arXiv 2110.02940](https://arxiv.org/abs/2110.02940)
- Wainakh, Sanchez Guinea, Grube, Mühlhäuser. Enhancing Privacy via Hierarchical FL. EuroS&P Workshops 2020. [arXiv 2004.11361](https://arxiv.org/abs/2004.11361)
- So et al. Securing Secure Aggregation (Multi-RoundSecAgg). AAAI 2023. [arXiv 2106.03328](https://arxiv.org/abs/2106.03328)
- Chandrasekaran et al. Hierarchical FL with Privacy. IEEE BigData 2024. [arXiv 2206.05209](https://arxiv.org/abs/2206.05209)
- Lin & Brinton. Differentially-Private Hierarchical FL (H2FDP). [arXiv 2401.11592](https://arxiv.org/abs/2401.11592)
- FedCAPrivacy: Anonymous Adaptive Clustering. [arXiv 2503.23292](https://arxiv.org/abs/2503.23292)
- AnoFel: Supporting Anonymity for Privacy-Preserving FL. PoPETs 2025. [arXiv 2306.06825](https://arxiv.org/abs/2306.06825)
- Lam et al. Gradient Disaggregation. ICML 2021. [arXiv 2106.06089](https://arxiv.org/abs/2106.06089)
- Dekker, Erkin, Conti. Topology-Based Reconstruction Prevention for Decentralised Learning. PoPETs 2025. [arXiv 2312.05248](https://arxiv.org/abs/2312.05248)
