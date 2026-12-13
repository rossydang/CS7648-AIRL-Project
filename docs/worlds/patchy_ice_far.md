# `patchy_ice_far` — ice far from the pits

This is the same world as [patchy_ice_near.md](patchy_ice_near.md), but the ice is placed on the cells **furthest from any pit**. Slipping on that ice wastes time but is almost never fatal, while the ice-free cells are the ones hugging the pits. **Uncertainty and danger are anti-correlated.** This is the control that can show the entropy penalty *hurting*.

## Layout

```
World A (all variants)        World B (δ = 1), far
    0 1 2 3 4 5 6                 0 1 2 3 4 5 6
 0  B . . . . . A              0  B ~ ~ . . . A
 1  . . . . X . .              1  ~ ~ . . X . .
 2  . . . . . . .              2  ~ . . . . . ~
 3  . . X . . . .              3  . . X . . . .
 4  . . . . . X .              4  ~ . . . . X .
 5  . . . . . . .              5  ~ ~ . ~ . . .
 6  S . . . . . .              6  S ~ . ~ . . .
```

- Start `(6,0)`; Goal A `(0,6)`; Goal B `(0,0)`.
- Pits `(1,4)`, `(3,2)`, `(4,5)`.
- World A and the source data are shared with the other patchy-ice variants.

## How the ice is generated

`worlds._patchy_ice_cells(variant='far')`, deterministic:

1. For every free cell (not a pit, not start/Goal A/Goal B), compute the Manhattan distance to the nearest pit.
2. Sort by distance (largest first), breaking ties by `(row, col)`.
3. Take the first 12 cells, the same count as the near variant.

Result: `(0,1) (0,2) (1,0) (1,1) (2,0) (2,6) (4,0) (5,0) (5,1) (5,3) (6,1) (6,3)`.

## Transition probabilities

The rule and numbers are the same as near: ice slip 0.5 in B at δ = 1, other cells 0.10, and 0.05 everywhere in A, interpolated linearly in δ. See [README.md](README.md#scenario-slip-dynamics-scenario_slip_v1-all-77-worlds).

Note that the ice surrounds the start and the left column. **Goal B demos must cross ice** (column 0 is mostly ice), so `T̂_B` has good data about exactly the harmless ice.

## Reference numbers (reaching Goal A in World B)

| δ | A route in B | B-optimal |
|---|---|---|
| 0.0 | 0.98 | 0.98 |
| 0.5 | 0.96 | 0.98 |
| 1.0 | 0.93 | 0.96 |

- **A route:** `(6,0)→(6,3)→(3,3)→(3,5)→(2,5)→(2,6)→(0,6)`. It crosses ice at `(6,1)`, `(6,3)` and `(2,6)`, but a slip there rarely reaches a pit.
- Naive transfer loses only about 5 points even at δ = 1, so there is little to gain.

## Data collection

- **Source:** shared with the other variants, in `data/patchy_ice/delta_00/source/`. Record it once.
- **Target:** about 20 episodes to Goal B at each of δ = 0.0, 0.5 and 1.0, stored in `data/patchy_ice_far/delta_XX/target/`.

```bash
python scripts/run_experiment.py --world patchy_ice_far
```

## Expected outcome

- **AIRL / BC / α only:** close to the ceiling already. Transfer is nearly free here.
- **Proposed (β > 0):** the penalty pushes the policy away from the harmless ice and *towards* the ice-free cells next to the pits. Expect:
  - more steps to goal;
  - no gain in success, possibly a loss at large β;
  - the best β from the sweep near 0.
- **Count penalty / replanning:** these should also be near the ceiling.

This world tests whether the method is *safe to use when its assumption is wrong*. A good result is "β ≈ 0 is selected and nothing breaks". A poor result is "any β > 0 costs success".

Synthetic results for this variant have not been studied in detail yet.
