# Paper reading: secure aggregation (CCS 2026) — script

Deck: [Paper reading: secure aggregation (CCS 2026)](https://claude.ai/artifact/WHReNFxEVtywj9CxqT39gt) (private link) · ~11 min · The same script is in each slide's speaker notes.

**Story:** Secure aggregation promises "the server only sees the sum". Paper 1 breaks that promise in decentralized FL; paper 2 fixes it in centralized FL; neither covers hierarchical FL, which is our gap.

## Slide 1: When Topology Betrays Privacy (~3 min)
- **Opening:** Secure aggregation is supposed to be the privacy guarantee of FL: the server only sees the sum. Two CCS 2026 papers: one breaks this in decentralized FL, one repairs it in centralized FL.
- **Background:** No server; each node averages with its neighbours, and SA reveals only the weighted neighbourhood sum. Real graphs are sparse, so each attacker sees a different mix of the same honest nodes.
- **Threat model (easy case):** Colluding semi-honest nodes share views and know the graph, but not the weights or honest updates. C4 sees `s = (x_C4 + x_C3 + x_H3)/3`, knows `x_C4` and `x_C3`, so `x_H3 = 3s − x_C4 − x_C3`. If every term but one is known, the sum *is* that term.
- **Math (hard case):** Stack the colluders' leftover sums: `H = A × X`. X holds the honest updates (large); A holds the mixing weights (small: 0/1/2). Both are unknown; this is the Hidden Subset Sum Problem. Lattice reduction finds small vectors, so it finds A, then X.
- **Defences:** Local DP is weak. Aggregate DP breaks exact recovery (25–50% still found). Topology design helps. Multi-round is open.

## Slide 2: Worked example (~2 min)
H1 = 37 and H2 = 52 are hidden; weights (1,2), (2,1), (1,1); colluders see 141, 126, 89.
1. A short vector cancels H: `(1,1,−3)`, since `141 + 126 − 3·89 = 0`. It also cancels A.
2. Flip back: five short candidates, of which two are A's real columns.
3. Filter: no negatives, max weight 2, known row totals. Only `(1,2,1)` and `(2,1,1)` survive.
4. Solve two equations: 37 and 52, exact. Needs colluders ≥ honest nodes.

## Slide 3: Residual leakage (~2 min)
- One-shot: clients send once and go offline.
- ① Sum of 5, 8, 3 = 16. ② The server keeps the ciphertexts (it must receive them to add them, and clients can't stop it), swaps client 1 for a fake 0 and decrypts again: 11. ③ `16 − 11 + 0 = 5`, so client 1 is exposed.
- The committee is the gatekeeper. Fix 1: decrypt only once. Fix 2: input soundness (no fakes). Willow lacks fix 2.

## Slide 4: TACITA (~2 min)
- **Threat model:** malicious server plus a minority of clients and committee; PKI + trusted CRS.
- **Protocol (Fig. 1):** encrypt and sign → server adds ciphertexts and signatures → one pair goes to the committee → the committee verifies MKLHTS (≥ t real signers) and returns ciphertext-bound shares → server gets x + y + z.
- **Results:** Willow has no input soundness; OPA's messages grow with N; TACITA is O(1); committee < 10 ms.
- **Takeaway:** TACITA protects one centralized aggregation; the topology paper shows decentralized graphs leak; neither covers hierarchical FL. That's the ITRC gap ([idea note](../ideas/hfl-secure-aggregation-leakage.md)).

## Likely questions
- *Why does the server keep the ciphertexts?* It receives them to add them and can keep copies, so protection must come from the committee.
- *Why weights 1/2, not all 1s?* Equal weights make the rows of A identical, so it's unsolvable. Symmetric graphs are safe.
- *Why does aggregate DP stop the lattice attack?* Step 1 needs exact cancellation.
- *Which update belongs to H1?* It may be swapped: permutation ambiguity.
- *What are β and mod Q?* Integer scaling of the weights; arithmetic modulo a large Q.
