# `patchy_ice_random` — randomly placed ice

This is the same world as [patchy_ice_near.md](patchy_ice_near.md), but the ice is placed on randomly chosen cells (fixed seed). Ice is therefore **unrelated to danger** on average: some ice borders a pit, some is harmless. It sits between the [near](patchy_ice_near.md) (best case) and [far](patchy_ice_far.md) (worst case) variants.

## Layout

```
World A (all variants)        World B (δ = 1), random
    0 1 2 3 4 5 6                 0 1 2 3 4 5 6
 0  B . . . . . A              0  B . . ~ . . A
 1  . . . . X . .              1  . . . ~ X . .
 2  . . . . . . .              2  ~ ~ . . . . .
 3  . . X . . . .              3  . . X ~ . . ~
 4  . . . . . X .              4  . . . . ~ X .
 5  . . . . . . .              5  ~ ~ . . . ~ .
 6  S . . . . . .              6  S ~ . . . . ~
```

- Start `(6,0)`; Goal A `(0,6)`; Goal B `(0,0)`.
- Pits `(1,4)`, `(3,2)`, `(4,5)`.
- World A and the source data are shared with the other patchy-ice variants.

## How the ice is generated

`worlds._patchy_ice_cells(variant='random')` uses `numpy.random.default_rng(7)` to choose 12 distinct free cells. Free means not a pit, start, Goal A or Goal B; 12 is the same count as the near variant.

Result: `(0,3) (1,3) (2,0) (2,1) (3,3) (3,6) (4,4) (5,0) (5,1) (5,5) (6,1) (6,6)`.

By chance, 4 of these border a pit: `(1,3)`, `(3,3)`, `(4,4)` and `(5,5)`. Exact computation at δ = 1 shows that the naive A policy loses most of its mass on UP from `(4,4)` (9.9%), the same failure mode as in near.

## Transition probabilities

The rule and numbers are the same as near: ice slip 0.5 in B at δ = 1, other cells 0.10, and 0.05 everywhere in A, interpolated linearly in δ. See [README.md](README.md#scenario-slip-dynamics-scenario_slip_v1-all-77-worlds).

## Reference numbers (reaching Goal A in World B)

| δ | A route in B | B-optimal |
|---|---|---|
| 0.0 | 0.98 | 0.98 |
| 0.5 | 0.91 | 0.99 |
| 1.0 | 0.80 | 0.97 |

- **A route:** `(6,0)→(6,3)→(3,3)→(3,5)→(2,5)→(2,6)→(0,6)`. It steps onto ice at `(6,1)`, which is harmless, and `(3,3)`, which is next to pit `(3,2)`.
- The gap to the ceiling (about 17 points at δ = 1) sits between near (about 39) and far (about 3).

## Data collection

- **Source:** shared with the other variants, in `data/patchy_ice/delta_00/source/`.
- **Target:** about 20 episodes to Goal B at each of δ = 0.0, 0.5 and 1.0, stored in `data/patchy_ice_random/delta_XX/target/`.

```bash
python scripts/run_experiment.py --world patchy_ice_random
```

## Expected outcome

- **AIRL / BC:** moderate degradation with δ, towards about 0.80.
- **Proposed (β > 0):** a mixed signal.
  - It helps where the ice borders a pit, like `(3,3)` on the A route.
  - It adds detours elsewhere.
  - Expect a small positive gain at a moderate β, smaller than in near, with more steps than α only.
- **Replanning on `T̂_B`:** the most robust choice here, because it weighs where a slip actually leads instead of using entropy as a proxy.

Together with near and far, this variant shows how the method's benefit scales with the **correlation between transition uncertainty and danger**.

Synthetic results for this variant have not been studied in detail yet.
