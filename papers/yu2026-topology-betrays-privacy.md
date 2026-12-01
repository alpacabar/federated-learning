# When Topology Betrays Privacy: Lattice-Based Reconstruction Attacks on Secure Aggregation in DFL

**Authors:** Wenrui Yu, Changlong Ji, Johannes Bjerva, Qiongxiu Li (Aalborg U. / IP Paris)
**Venue:** ACM CCS 2026 · [arXiv 2609.08476](https://arxiv.org/abs/2609.08476)
**Read:** 2026-11-27 · Slides: [Paper reading deck, slide 1](https://claude.ai/artifact/WHReNFxEVtywj9CxqT39gt) (private)

## Background
- In decentralized FL, secure aggregation (SA) is **local**: each node only learns the weighted sum of its neighbours' states.
- In **sparse graphs**, neighbourhoods overlap unevenly, so colluders see different linear mixes of the same honest states.
- Both the states and the mixing weights are hidden, which makes recovery a **Hidden Subset Sum Problem**.

## Threat model
- Colluding **semi-honest** nodes pool their views.
- They know topology priors (neighbour IDs, degrees), but not honest states or weights.
- Single round; exact recovery only at t = 0 (known initialization).
- Necessary condition: colluders ≥ honest nodes in the core subgraph, and the topology must be asymmetric (a fully connected graph with uniform weights is rank-deficient).

## Attack, step by step
1. **Observe:** colluder i sees `s_i = Σ_{j ∈ N(i)} w_ij x_j`.
2. **Stack:** after scaling weights to integers, `H ≡ A · X (mod Q)`.
   - `A ∈ {0,1}` → **mHSSP** (uniform weights)
   - `A ∈ {0,…,c}` → **mHLCP** (bounded non-uniform weights)
3. **Recover:**
   - *Trivial attack:* colluder k with exactly one honest neighbour h computes `x_h = (s_k − Σ_{j ∈ C} w_kj x_j) / w_kh`. In directed (Push-Sum) graphs this narrows to a finite candidate set.
   - Prune those nodes to get the **core subgraph**, then apply **lattice reduction plus structural filtering** to `H` to recover `A`, then `X`.
   - The recovered updates then feed standard gradient inversion.

## Defenses (as reported)
| Defense | Effect |
|---|---|
| Local DP, `A(X+E)` | Weak: the algebraic structure survives |
| Aggregate-level DP, `AX + E` | Breaks exact recovery; a noise-tolerant variant still recovers 25–50% of true vectors |
| Topology design | Avoid single-honest-neighbour nodes; high girth (Dekker et al., PoPETs 2025) |
| Structured participation / info-theoretic DSA | So et al. (AAAI 2023); Zhang et al. (2025) |

## Limitations / open
- Exact recovery only in the first round. Multi-round attacks are future work.
- Permutation ambiguity: a recovered update can be matched to the wrong node.
- Noise-tolerant lattice attacks, and how DP interacts with lattice methods.

## My notes
- Possible extension to **hierarchical FL**: an edge aggregator sees asymmetric partial sums, much like a sparse DFL graph (ITRC 2세부).
- See the gap analysis in [../privacy/secure-aggregation-attacks.md](../privacy/secure-aggregation-attacks.md).

## Worked example: how lattice reduction recovers A and X
Core subgraph with 3 colluders (C1–C3) and 2 honest nodes (H1, H2). Each colluder first subtracts the terms it already knows (its own update and the other colluders'). Hidden truth: `x_H1 = 37`, `x_H2 = 52`, and non-uniform scaled weights (the mHLCP case):

```
┌ y₁ ┐   ┌ 1  2 ┐              ┌ 141 ┐
│ y₂ │ = │ 2  1 │ · ┌ 37 ┐  =  │ 126 │      H = A · X
└ y₃ ┘   └ 1  1 ┘   └ 52 ┘     └  89 ┘
```
- **H** (M × u): what colluders observe. Each row is one colluder's leftover sum.
- **A** (M × N): mixing weights, scaled to small integers. Each column is one honest node. **Small.**
- **X** (N × u): the honest updates. **Large.** This is what the attacker wants.

If all weights are equal, every row of A is the same (rank-deficient) and there's no unique solution. That's why symmetric topologies are safe.

1. **Cancel H** (LLL on the orthogonal lattice): `y = (1, 1, −3)`, since `141 + 126 − 3·89 = 0`. The same y also cancels A's columns: `y·(1,2,1) = 0`, `y·(2,1,1) = 0`. With many model coordinates (u columns), a short y that cancels every column must cancel A.
2. **Flip back** (completion + BKZ): the shortest vectors that y cancels give the candidates `(1,−1,0)`, `(1,2,1)`, `(2,1,1)`, `(3,0,1)`, `(0,3,1)`.
3. **Structural filtering:** drop negative weights and weights > c = 2, then check the known row totals: `(1,2,1) + (2,1,1) = (3,3,2)`. Only A's true columns survive.
4. **Solve:** `[1 2; 2 1]·x = (141, 126)` gives `x_H1 = 37`, `x_H2 = 52`. Check: `37 + 52 = 89`. Needs M ≥ N (3 ≥ 2).

Simplifications: the real attack works mod Q, with weights scaled by β (e.g. 1/4 × 4 = 1), and uses many coordinates in step 1. The recovered columns may come out swapped (permutation ambiguity).

**Why aggregate-level DP stops it:** step 1 needs H to cancel exactly, and noise `E` breaks that. The noise-tolerant variant (augmented basis `[[λI, −Ỹ], [0, QI]]`) still recovers about 25–50% of the vectors.

**Trivial attack, concretely:** C4 has inputs from {C4, C3, H3} with equal weights 1/3, so `s = (x_C4 + x_C3 + x_H3)/3` and `x_H3 = 3s − x_C4 − x_C3`. In directed graphs the weight to H3 is unknown, so this gives a finite set of candidates instead.
