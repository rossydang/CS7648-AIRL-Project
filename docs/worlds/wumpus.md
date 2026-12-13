# `wumpus` — the original KL-calibrated world

The world from the project proposal. It is a square grid (3, 5, 7 or 9; default 5×5, cycled with **G**) whose dynamics are perturbed between A and B at a controlled KL divergence.

## Layout (5×5)

```
    0 1 2 3 4
 0  B . . . A
 1  . . . . .
 2  . . X . .        X = Wumpus (terminal, −1), same cell in A and B at every δ
 3  . . . . .
 4  S . . . .
```

- Start `(N−1, 0)`, Goal A `(0, N−1)`, Goal B `(0, 0)`, Wumpus `(N//2, N//2)`.
- Layout and hazards are identical in A and B; only the dynamics change.

## Transition probabilities (`kl_wall_safe_v4`, seed 2026)

All probabilities are random but fixed by `dynamics_seed = 2026`, so every episode and every δ shares the same two endpoints. Only legal (non-wall) directions ever receive probability. For each legal `(s, a)`:

1. **World A (source):**
   - The intended direction gets `p ~ Uniform[0.7, 0.9]`.
   - The remaining `1 − p` is split over the *other legal directions*, including backwards, with weights drawn from `Dirichlet(1,…,1)`.
2. **World B at δ = 1 (full-shift endpoint):**
   - The intended direction gets `p ~ Uniform[0.5, 0.65]`, plus a fresh Dirichlet split of the rest.
   - The draw is repeated (up to 128 times) until `KL(P_A ‖ P_B1)` is between 0.05 and 0.5 nats.
   - If no draw qualifies, the intended direction gets 0.5 and the others share the rest in proportion to the source.
3. **World B at δ:** `P_Bδ = (1 − w)·P_A + w·P_B1`. The weight `w` is found by bisection so that `KL(P_A ‖ P_Bδ) = δ · KL(P_A ‖ P_B1)`. KL, not `w`, is linear in δ.

Typical magnitudes (5×5, averaged over legal `(s,a)`):

| quantity | value |
|---|---|
| mean transition entropy, A | 0.60 nats |
| mean transition entropy, B at δ=1 | 0.92 nats |
| mean `KL(P_A ‖ P_B1)` | 0.21 nats |

Unlike the 7×7 worlds, uncertainty here is spread fairly uniformly over the grid. It is **not** structurally tied to the Wumpus, so `U_B` mostly acts as a mild global noise signal.

## Reference numbers (5×5, reaching Goal A in World B)

| δ | A route in B | B-optimal |
|---|---|---|
| 0.0 | 0.98 | 0.98 |
| 0.5 | 0.89 | 0.95 |
| 1.0 | 0.78 | 0.93 |

The A-optimal route runs along the bottom row and then up the right edge. Under B dynamics, sideways slips push it towards the central Wumpus more often.

## Data collection

- **Menu:** world `wumpus`, size 5×5.
- **Source:** Goal A at δ = 0.
- **Target:** Goal B at each δ you want to evaluate.
- **Folder:** `data/grid_5x5/delta_XX/{source,target}/`.
- **Amounts:** the existing real data set has about 100+ source episodes and target data at several δ levels.

```bash
python scripts/run_experiment.py --world wumpus
```

## Expected outcome

- At δ = 0, every method should be close to the 0.98 ceiling. Any gap is caused by how stochastic each policy is, not by the transfer.
- As δ grows, naive AIRL and BC degrade towards the "A route in B" number.
- Sharpening Q_A (large α) recovers most of the gap. A small β adds a little on top, because the uncertainty is diffuse rather than concentrated near the Wumpus.
- Replanning with `T̂_B` (the oracle-style baseline) should be best when target data is plentiful.

Observed on the real data (full run, δ = 1, success rate):

| method | success |
|---|---|
| AIRL | 74.5% |
| BC | 78.9% |
| α only | 88.2% |
| proposed | 89.6% |
| count penalty | 90.8% |
| replanning on `T̂_B` | 93.8% |

At δ = 0 the proposed method reached 95.9%, against 88.5% for AIRL.

The earlier frozen experiment is in `results/2026-12-07_entropy_transfer/`.
