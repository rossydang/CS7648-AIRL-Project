# `shifted_start` — shifted start state in World B

The source demos start in the bottom-right corner and walk up the right edge to Goal A. In World B the agent starts in the **bottom-left** corner, in states the source demonstrations never visited, and must cross a field of scattered pits to reach Goal A. The whole world is also uniformly more slippery in B.

## Layout

```
World A                       World B
    0 1 2 3 4 5 6                 0 1 2 3 4 5 6
 0  B . . . . . A              0  B . . . . . A
 1  . . . . . . .              1  . . . . . . .
 2  . . X . . . .              2  . . X . . . .
 3  . . . . X . .              3  . . . . X . .
 4  . X . . . . .              4  . X . . . . .
 5  . . . . . X .              5  . . . . . X .
 6  . . . . . . S              6  S . . . . . .
```

| | World A | World B |
|---|---|---|
| start | `(6,6)` | `(6,0)` (at every δ, including δ = 0) |

- Goal A `(0,6)`, Goal B `(0,0)`.
- Pits `(2,2)`, `(3,4)`, `(4,1)`, `(5,5)`, the same in A and B.

## Transition probabilities

The shared slip rule is described in [README.md](README.md#scenario-slip-dynamics-scenario_slip_v1-all-77-worlds).

- Slip is uniform: 0.05 everywhere in A, 0.20 everywhere in B at δ = 1, and `0.05 + 0.15·δ` in between.
- Interior moves therefore have entropy 0.23 nats in A and 0.64 nats in B (δ=1).
- Entropy varies only near walls, where a move has a single legal perpendicular direction.

As a result, `U_B` carries **almost no spatial information** in this world. It is nearly constant across interior actions, so β mainly acts as a global temperature change.

## Reference numbers (reaching Goal A in World B, from the B start)

| δ | A-optimal policy in B | B-optimal |
|---|---|---|
| 0.0 | 0.96 | 0.96 |
| 0.5 | 0.89 | 0.92 |
| 1.0 | 0.80 | 0.88 |

The "A-optimal policy" here is optimal for *all* states under A dynamics, including ones the demos never visit. A learned policy only matches it to the extent that it generalises.

## Data collection

- **Source (δ = 0):** about 30–50 episodes from `(6,6)` to Goal A. These are short, all along the right edge.
- **Target:** about 20 episodes from `(6,0)` to Goal B at each of δ = 0.0, 0.5 and 1.0.
- **Folder:** `data/shifted_start/delta_XX/{source,target}/`.

```bash
python scripts/run_experiment.py --world shifted_start
```

## Expected outcome

The main effect here is **state coverage**, not dynamics.

- **BC:** it has no data for the left half of the grid and acts uniformly there, so it rarely gets from `(6,0)` to Goal A within the step limit.
- **AIRL:** the learned reward and its soft-VI `Q_A` assign values to every state. AIRL should clearly beat BC if the reward generalises, e.g. as a goal-distance shape.
- **α only / proposed:** sharpening `Q_A` (large α) gives most of the gain. β is expected to add little, because `U_B` is spatially flat.
- **Replanning on `T̂_B`:** strong, since the target demos cover the left side well.

Preliminary synthetic results (success rate):

| method | δ = 0 | δ = 1 |
|---|---|---|
| BC | 12.5% | — |
| AIRL | 57% | 15.8% |
| proposed | 86.8% (α = 32, β = 0) | 45% |
| oracle | 96.5% | — |

At δ = 1 the gain came mostly from α, as predicted.
