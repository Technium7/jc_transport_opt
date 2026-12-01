# Fixed-height transport search at 10 V/m

**Date:** 1 December 2026  
**Output:** `outputs/fixed_height_cem`  
**Question:** how cold a junction transport can be when the ion stays at 50 μm and only the junction, bend radius, and waveform are optimized.

## Result

The best fixed-height design averaged **0.086765 quanta** on fresh seeds 2400–2463. The established design, whose path height was free, averaged **0.077063 quanta** on the same seeds. The fixed-height mean is 0.00970 quanta higher. A paired bootstrap 95% interval is **0.00178–0.01854 quanta**, so the gap is small and does not include zero. The fixed-height design was colder on 24 of the 64 seeds.

All 960 designs proposed during discovery, and every later refinement proposal, have the seven path-height controls exactly at 50 μm. The established design does use height: its seven controls sit 0.65–3.52 μm above 50 μm.

The figure is the branch 1 winner, archive row 2463 of `outputs/fixed_height_cem/refine_1/joint.npz`. Its search-seed mean is 0.0845 quanta. Dashed gray curves are the nominal design. The ion stays on the 50 μm line from the start through the crossing and back.

![Best fixed-height design: junction, bend, waveform, and flat height](../outputs/fixed_height_cem/refine_1/best_design.png)

## What was held fixed

The search vector still contains 20 numbers. The seven height controls `h0_z` through `h6_z` were pinned at one trap height, 50 μm. The start and end were already fixed there. The return half copies the inbound height, so the whole path is flat.

The free coordinates are the eight junction controls, the bend radius `cross_s`, and the four outbound waveform gates. The time profile stays at `(a, b) = (3, 1.5)`. The stray field is 10 V/m, transport speed is 7.5 m/s, and heating quanta are accumulated and added at the end. Search comparisons use seeds 0–19.

Variable-height rows from the original 2,001-design archive still trained the surrogate. They could not become the incumbent. Only one archived row was already flat, the nominal training design at 142.03 quanta, so that was the starting incumbent.

## Workflow

This is the same quality-diverse workflow used for the unrestricted run, with `--fix-height` on discovery and on each refinement:

1. Six rounds of ten-basin discovery from the original archive.
2. A shared 24-seed handoff that ranks every surviving region.
3. Four rounds of adaptive local cross-entropy refinement on the best three regions.
4. A 64-seed confirmation against the established design.

Discovery screened 2,000 candidates per round and simulated 160. Each refinement screened 2,000 and simulated 152. Local proposals used correlated junction and waveform moves. Refinement also fit a four-center local covariance and corrected scores with the local Gaussian process.

The jobs ran on the single mehta node, so the three refinements were sequential.

| Stage | Job | Elapsed | Finished |
|---|---:|---:|---|
| Discovery | 355587 | 2 h 27 min | 03:42 |
| Handoff | 355588 | 6 min | 03:48 |
| Branch preparation | 355590 | 7 s | 03:48 |
| Refinement 0 | 355593 | 1 h 27 min | 05:16 |
| Refinement 1 | 355595 | 1 h 28 min | 06:44 |
| Refinement 2 | 355600 | 1 h 22 min | 08:06 |
| Confirmation | 355602 | 4 min | 08:10 |

Fresh panels do not overlap the search seeds or earlier confirmations: discovery audits 2200–2271, handoff 2300–2323, refinement audits 2340–2387, confirmation 2400–2463.

## Discovery

The flat-height incumbent fell from 142.03 quanta to 0.098973 by round 3 and did not move in rounds 4–6.

| Round | Eligible best (quanta) | Stored designs |
|---:|---:|---:|
| 0 | 142.034 | 2,001 |
| 1 | 0.194926 | 2,161 |
| 2 | 0.127876 | 2,321 |
| 3–6 | 0.098973 | 2,481 to 2,961 |

The winner is archive row 2394, from the basin-0 local cloud (`basin0-s0-x`). Sixteen designs passed the fresh-seed audit and were allowed to replace the incumbent. Ten basins remained active. Their archive-center objectives at the end of round 6 ranged from 0.098973 to 1.842 quanta.

## Handoff

Twelve regions had an audit-accepted design. They were remeasured on seeds 2300–2323. The three sent to refinement were:

| Rank | Region | Search mean | Handoff mean | Handoff q90 |
|---:|---|---:|---:|---:|
| 0 | basin 0 | 0.098973 | 0.099793 | 0.146096 |
| 1 | global gateway | 0.127876 | 0.152957 | 0.260193 |
| 2 | basin 6 | 0.377970 | 0.477393 | 0.985028 |

The next region, basin 8, had a handoff mean of 0.490. The remaining basins were between 0.51 and 22.8 quanta.

## Refinement

Each branch optimized only designs already at 50 μm. Search-seed means:

| Branch | Started from | Search mean after 4 rounds | Origin of the winner |
|---|---:|---:|---|
| 0, basin 0 | 0.098973 | 0.098054 | local mixture, control draw |
| 1, global | 0.127876 | **0.084500** | adaptive local CEM, control draw |
| 2, basin 6 | 0.377970 | 0.115280 | local mixture, exploration draw |

Branch 0, the discovery leader, barely moved. Branch 1, which looked worse on the handoff, produced the best fixed-height search design. Its search mean improved on rounds 2, 3, and 4: 0.095056, 0.091283, then 0.084500. Branch 2 improved from its handoff region but remained behind the other two.

## Fresh confirmation

Seeds 2400–2463, 64 seeds, paired against the established design from `outputs/ablation_local_thompson/joint.npz` row 3559.

| Design | Search mean | Fresh mean | Fresh median | Fresh q90 | Fresh maximum | Seeds won |
|---|---:|---:|---:|---:|---:|---:|
| Established, free height | 0.078390 | **0.077063** | 0.068197 | 0.112689 | 0.159744 | — |
| Branch 1, fixed height | 0.084500 | **0.086765** | 0.073797 | 0.133382 | 0.237167 | 24 / 64 |
| Branch 0, fixed height | 0.098054 | 0.101958 | 0.081228 | 0.187555 | 0.343354 | 16 / 64 |
| Branch 2, fixed height | 0.115280 | 0.152927 | 0.098711 | 0.267906 | 1.445492 | 14 / 64 |

Relative to the established mean, branch 1 is 12.6% higher. The paired bootstrap 95% interval on that relative gap is 2.2–24.7%. Branch 0 is 32.3% higher and branch 2 is 98.4% higher. None of those intervals includes zero.

The search ranking survived confirmation: branch 1, then branch 0, then branch 2. Branch 1’s fresh mean, 0.086765, is close to its search mean, 0.084500. Branch 2’s fresh mean rose from 0.115280 to 0.152927, and its worst seed reached 1.445 quanta.

## Reading

Holding the ion at 50 μm does not return the search to the old 0.19-quanta regime. Discovery alone reached 0.099 quanta on the search seeds, and local refinement of the global-gateway region reached 0.0845 there and 0.0868 on untouched seeds. The remaining advantage of the established design is real on this panel, about one hundredth of a quantum, and it coincides with a height profile that rises by up to 3.5 μm. The fixed-height winner is not a small edit of that design: in the free coordinates its normalized distance from the established row is 0.59.
