# federated-learning

Zira's federated learning research notes (S3Lab, PNU).

## Index

### Privacy
- [Breaking Secure Aggregation in CFL and DFL](privacy/secure-aggregation-attacks.md): taxonomy, defenses, gap analysis, reading list

### Paper notes
| Paper | Venue | Note |
|---|---|---|
| When Topology Betrays Privacy (Yu et al.) | CCS 2026 | [papers/yu2026-topology-betrays-privacy.md](papers/yu2026-topology-betrays-privacy.md), with a worked lattice example |
| TACITA: Threshold Aggregation without Client Interaction (Madathil et al.) | CCS 2026 | [papers/madathil2026-tacita.md](papers/madathil2026-tacita.md), with residual leakage, input soundness, and Willow/OPA comparison |

### Ideas (🚧 exploring, nothing committed)
- 🚧 [Structural leakage of grouped SA in HFL & does hierarchical DP stop it?](ideas/hfl-structural-leakage-dp.md): combined Area 1 + Area 2, plus other options
- 🚧 [Does hierarchy leak? Secure aggregation in Cloud–Edge–Device HFL](ideas/hfl-secure-aggregation-leakage.md) (ITRC 2세부, 2027)

### Talks
- [Paper reading: secure aggregation (CCS 2026)](talks/2026-11-ccs26-secagg-paper-reading.md): script · [slides](https://claude.ai/artifact/WHReNFxEVtywj9CxqT39gt) (private link)

### Experiments
- [mobility-leakage](experiments/mobility-leakage/): multi-round reconstruction attack on hierarchical FedAvg under client mobility (CIFAR-10 non-IID) — scripts + preliminary result
