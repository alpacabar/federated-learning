# Idea: Does hierarchy leak? Privacy of secure aggregation in Cloud–Edge–Device HFL

_Status: 🚧 developing, exploring options (see also [hfl-structural-leakage-dp.md](hfl-structural-leakage-dp.md)) · Drafted 2026-11-27 · Target: ITRC 2세부 (2027)_

## Motivation
- The topology DFL paper (Yu et al., CCS 2026) shows that **graph structure** lets colluders undo secure aggregation.
- Hierarchical FL work usually treats the hierarchy as a privacy *help*. For example, SHARE (arXiv 2110.02940) reveals only cluster-averaged updates to the server. Nobody seems to have tested whether the hierarchy itself leaks.
- This matches 2세부: 개인정보보호를 위한 경량화된 Edge Computing Framework + Cloud-Edge-Device Hierarchical FL.

## Key caveat
A **static** cloud–edge–device tree is acyclic, and Dekker et al. (PoPETs 2025) show exact summation attacks are impossible on acyclic graphs. So we shouldn't just port the lattice attack to a fixed tree. Leakage must come from:
1. **Clients moving between edges across rounds** (mobility, re-clustering, dropouts). Overlapping partial sums build up a linear system, like So et al. (AAAI 2023) for flat FL but likely worse with mobility.
2. **Small clusters.** An edge with 2–3 devices where one colludes is the "one honest neighbour" trivial attack.
3. **Edge + cloud collusion:** device-level sums and edge-level sums combined.

## Plan (small pieces)
| Piece | What | Output |
|---|---|---|
| 1 | Simulate HFL with **ideal secure aggregation per edge** (only cluster sums visible) and client mobility. Measure **rounds until a client's update is solvable by plain linear algebra** (FedAvg weights = data sizes, usually known). No cryptography or lattices. | Figure: rounds-to-leak vs mobility rate and cluster size |
| 2 | Harder cases: hidden weights (mHSSP/mHLCP lattice attack), colluding devices in small clusters | Attack section |
| 3 | Defense: mobility-aware cluster assignment (extend Multi-RoundSecAgg to hierarchies) and/or lightweight edge-level DP (links to Fed RDT) | Defense section |

Piece 1 is enough for a workshop paper and an ITRC result. Pieces 2–3 make it a conference paper.

## Risks / to check
- [ ] Novelty: citation trees of So et al. 2023, SHARE, hierarchical SA protocols, Yu et al. 2026, Dekker 2025
- [ ] Realism: evidence that HFL clients re-associate with edges often (mobile edge / base-station handover literature)
- [ ] Professor's buy-in: pitch as a follow-up to the CCS 2026 paper-reading slides

## Related notes
- [../papers/yu2026-topology-betrays-privacy.md](../papers/yu2026-topology-betrays-privacy.md)
- [../papers/madathil2026-tacita.md](../papers/madathil2026-tacita.md)
- [../privacy/secure-aggregation-attacks.md](../privacy/secure-aggregation-attacks.md) (gap analysis: "Hierarchical FL + SA" ⚪)
