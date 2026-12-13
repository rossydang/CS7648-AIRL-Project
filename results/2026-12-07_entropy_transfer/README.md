# Experiment: entropy-penalized AIRL transfer vs. AIRL and BC (2026-12-07)

## Question

Does the proposed deployment policy

```
pi_target(a|s) = softmax_a( alpha * Q_A(s,a) - beta * U_B(s,a) )
U_B(s,a)       = entropy of T_B_hat(.|s,a), learned from Goal B demonstrations in World B
```

reach Goal A in the shifted Target World B more reliably than (1) the unmodified source AIRL policy and (2) an unmodified behavior-cloning (BC) policy trained on the source demonstrations? How do the results change with the dynamics shift delta?

## Setup

| Item | Value |
|---|---|
| World | 5x5, start (4,0), Goal A (0,4), Wumpus (2,2), `kl_wall_safe_v4`, dynamics seed 2026 |
| Evaluation task | Goal A in World B at each delta; Goal B is not terminal; Wumpus is terminal; 60-step limit |
| Delta levels | 0.0, 0.1, 0.2, 0.5, 0.8, 1.0 (every level with target demonstrations) |
| Source AIRL | Frozen `inputs/airl_source/airl_model.npz`: 55 source episodes / 541 transitions, 150 iterations, seed 42, temperature 0.25 (equivalent to alpha=4, beta=0) |
| BC | Source action frequencies from the same 55 episodes; the one unvisited nonterminal state acts uniformly over legal actions |
| T_B_hat | Dirichlet posterior mean (prior 1 per legal successor) from target demonstrations at the same delta; unobserved pairs get max entropy |
| Search grid | alpha in {1, 2, 4, 8, 16, 32, 64} x beta in {0, 0.5, 1, 2, 4, 8} (42 configs per delta) |
| Selection | Max mean return over 500 tuning episodes (seed 1000) |
| Test | 2000 episodes per method and delta (seed 5000), disjoint from tuning |
| "alpha-only" ablation | Best alpha at beta=0, selected and tested identically |

**Fairness caveat:** alpha and beta were selected using Goal A rollouts in World B. This assumes the agent can practice in the target world, an advantage that the AIRL and BC baselines do not receive. The alpha-only ablation receives the same tuning budget without the entropy term. Proposed − alpha-only therefore isolates the contribution of the target-dynamics information.

## Results (test episodes)

### Goal A success / Wumpus collision rate

| δ | demos / coverage | α, β | BC | Regular AIRL | α-only | **Proposed** | Proposed − AIRL | Proposed − BC |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 11 / 10/80 | 8, 4 | 89.8% / 10.2% | 89.0% / 11.0% | 93.0% (α=8) | **93.3% / 6.7%** | +4.3 ± 1.8 pp | +3.5 ± 1.7 pp |
| 0.1 | 23 / 16/80 | 8, 4 | 88.4% / 11.6% | 86.6% / 13.5% | 90.9% (α=8) | **90.8% / 9.2%** | +4.2 ± 2.0 pp | +2.3 ± 1.9 pp |
| 0.2 | 12 / 20/80 | 16, 8 | 87.8% / 12.2% | 85.0% / 14.9% | 91.3% (α=8) | **92.5% / 7.5%** | +7.4 ± 1.9 pp | +4.6 ± 1.8 pp |
| 0.5 | 28 / 39/80 | 16, 8 | 84.2% / 15.8% | 80.0% / 20.0% | 90.1% (α=16) | **92.2% / 7.8%** | +12.2 ± 2.1 pp | +8.1 ± 2.0 pp |
| 0.8 | 11 / 18/80 | 16, 8 | 81.0% / 19.0% | 75.8% / 24.1% | 87.2% (α=16) | **89.3% / 10.7%** | +13.6 ± 2.3 pp | +8.3 ± 2.2 pp |
| 1.0 | 26 / 40/80 | 16, 1 | 78.8% / 21.1% | 72.0% / 27.8% | 86.0% (α=16) | **87.0% / 12.8%** | +15.0 ± 2.5 pp | +8.3 ± 2.3 pp |

± values are 95% CI half-widths. Timeouts are 0–0.3% for every method.

### Steps to reach Goal A (successful episodes only, mean ± std)

| δ | BC | Regular AIRL | α-only | Proposed |
|---|---|---|---|---|
| 0.0 | 10.6 ± 2.8 | 11.4 ± 3.6 | 10.5 ± 2.7 | 10.5 ± 2.7 |
| 0.1 | 11.9 ± 3.5 | 12.7 ± 4.4 | 11.8 ± 3.6 | 11.7 ± 3.6 |
| 0.2 | 12.7 ± 4.1 | 13.6 ± 4.9 | 12.6 ± 4.1 | 12.4 ± 4.0 |
| 0.5 | 14.8 ± 5.6 | 15.9 ± 6.8 | 14.8 ± 5.6 | 14.6 ± 5.6 |
| 0.8 | 16.7 ± 7.1 | 17.7 ± 7.8 | 16.8 ± 7.0 | 16.7 ± 7.0 |
| 1.0 | 18.0 ± 7.8 | 19.4 ± 8.8 | 18.2 ± 7.9 | 18.3 ± 8.1 |

This metric conditions on success, so methods are averaged over different subsets of episodes. Interpret it together with the success rate.

### Mean return

| δ | BC | Regular AIRL | α-only | Proposed |
|---|---|---|---|---|
| 0.0 | +0.704 | +0.680 | +0.768 | +0.775 |
| 0.1 | +0.665 | +0.619 | +0.715 | +0.712 |
| 0.2 | +0.645 | +0.581 | +0.715 | +0.738 |
| 0.5 | +0.554 | +0.461 | +0.671 | +0.712 |
| 0.8 | +0.474 | +0.359 | +0.591 | +0.634 |
| 1.0 | +0.417 | +0.272 | +0.555 | +0.574 |

### Takeaways

- The proposed policy has the best success rate at every delta. Its margin over regular AIRL grows from about 4 pp at δ ≤ 0.1 to 15 pp at δ = 1.0. Its margin over BC is 2–8 pp.
- Untuned BC beats untuned AIRL at every delta.
- Most of the gain comes from increasing alpha, which makes the policy greedier. The entropy term adds 1–2 pp at δ = 0.2–0.8 and adds nothing measurable at δ = 0.0, 0.1, or 1.0.
- Steps to goal differ by at most about 1 step between methods, which is small relative to the 3–9-step spread within each method.

## Alpha/beta search

The full grids are in [results/search_tables.md](results/search_tables.md) and [results/search_heatmaps.png](results/search_heatmaps.png). All tuning runs are in [results/hyperparameter_search.csv](results/hyperparameter_search.csv).

| δ | selected (α, β) | tuning return | tuning success | best β=0 return (α) | gain from β | other configs within 0.01 return |
|---|---|---|---|---|---|---|
| 0.0 | 8, 4 | +0.798 | 94.4% | +0.779 (8) | +0.019 | – |
| 0.1 | 8, 4 | +0.729 | 91.6% | +0.717 (8) | +0.012 | (8,2), (8,1), (8,0.5) |
| 0.2 | 16, 8 | +0.717 | 91.2% | +0.679 (8) | +0.038 | – |
| 0.5 | 16, 8 | +0.720 | 92.6% | +0.664 (16) | +0.056 | – |
| 0.8 | 16, 8 | +0.686 | 92.0% | +0.625 (16) | +0.060 | (32,8) |
| 1.0 | 16, 1 | +0.646 | 90.6% | +0.634 (16) | +0.012 | (16,2), (16,4), (32,4), (16,0.5), (16,8) |

![search heatmaps](results/search_heatmaps.png)

**Findings**

1. **Alpha dominates.** Return rises steeply from α = 1 (−0.3 to −0.5, below 45% success) through α = 4, the AIRL temperature, to a plateau for α = 8–64. The best α is 8 at small shifts and 16 at larger ones. This makes the trained AIRL policy too stochastic for deployment; its temperature was chosen for adversarial training, not for execution.
2. **Beta matters only relative to alpha.** At α = 64, every β value gives almost the same result because α·Q dominates the logits. The selected configurations have β/α ≈ 0.5 (4/8 and 8/16), except at δ = 1.0, where β/α = 1/16.
3. **Beta helps most at intermediate shifts.** The return gain over the best β = 0 setting is +0.04 to +0.06 at δ = 0.2–0.8. At δ = 0.0, 0.1, and 1.0, it is +0.01 to +0.02, within tuning noise. With 500 episodes, a return has a standard error of about 0.025, and the winner of a 42-configuration search is biased upward. The test-set gains over alpha-only are accordingly smaller: −0.2 to +2.2 pp in success rate.
4. **β = 8 is the upper edge of the grid** and was selected at δ = 0.2, 0.5, and 0.8, so the best β may be larger. A follow-up should extend β to {16, 32} or search β/α directly.
5. **The entropy term's benefit is partly not dynamics information.** At δ = 0.0, only 10 of 80 valid pairs are observed, so most U_B values are the maximum-entropy prior log(#legal successors). This penalizes interior actions, which have more possible successors, relative to edge actions. Part of the β benefit at low coverage therefore comes from the grid geometry and prior rather than learned target dynamics.

## Reproducing

```bash
cd experiments/2026-12-07_entropy_transfer
./reproduce.sh                 # ~1.5 min; exact reproduction from the frozen AIRL model
./reproduce.sh --retrain-airl  # also retrains AIRL from inputs/data
```

`reproduce.sh` verifies file checksums in `manifest.sha256` and runs the unit tests. It then reruns the experiment from `code/` against `inputs/`, writes the results to `rerun/`, and compares them with `results/`. The default rerun was verified to produce **identical** `comparison.csv`, `hyperparameter_search.csv`, and `search_tables.md`.

Retraining AIRL with the same seed matches the frozen model to about 1e-10. Floating-point differences between machines and library versions can still slightly change sampled rollouts, so `--retrain-airl` is not guaranteed to reproduce results bit for bit.

Requires Python 3.10+, numpy, and matplotlib. The versions used are listed in `environment.txt`.

## Contents

| Path | Description |
|---|---|
| `code/` | Snapshot of the scripts used: `environment.py`, `collect.py`, `policy.py`, `train_airl.py`, `run_airl_policy.py`, `transfer_policy.py`, and `test_transfer_policy.py` |
| `inputs/airl_source/` | Frozen source AIRL model, metadata, and training history |
| `inputs/data/` | Copy of all demonstration episodes used: 55 source and 111 target |
| `analyze_search.py` | Builds the search tables and heatmaps from `hyperparameter_search.csv` |
| `reproduce.sh` | Reproduction and verification script |
| `manifest.sha256` | SHA-256 checksums of `code/`, `inputs/`, and `analyze_search.py` |
| `environment.txt` | Git commit, Python and library versions, and platform |
| `results/comparison.csv` | Per-delta test metrics for BC, AIRL, alpha-only, and the proposed method, with differences and CIs |
| `results/hyperparameter_search.csv` | All 252 tuning runs: 6 deltas × 42 configurations |
| `results/search_tables.md`, `results/search_heatmaps.png` | Search summary |
| `results/run_log.txt` | Console output of the run |
