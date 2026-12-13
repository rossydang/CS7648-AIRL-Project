# `patchy_ice_near` — ice next to the pits

World A has uniform low slip. In World B, the cells around the pits turn to ice, so **high transition entropy really does mean danger**. This is the variant the proposed method is designed for.

It is one of three patchy-ice variants. They share World A and the source data, and differ only in where the ice is placed:

- **near** (this file): ice next to the pits.
- [patchy_ice_far.md](patchy_ice_far.md): ice far from the pits.
- [patchy_ice_random.md](patchy_ice_random.md): ice at random cells.

## Layout

```
World A (all variants)        World B (δ = 1), near
    0 1 2 3 4 5 6                 0 1 2 3 4 5 6
 0  B . . . . . A              0  B . . . ~ . A
 1  . . . . X . .              1  . . . ~ X ~ .
 2  . . . . . . .              2  . . ~ . ~ . .
 3  . . X . . . .              3  . ~ X ~ . ~ .
 4  . . . . . X .              4  . . ~ . ~ X ~
 5  . . . . . . .              5  . . . . . ~ .
 6  S . . . . . .              6  S . . . . . .
```

- Start `(6,0)` in both worlds.
- Goal A `(0,6)`; Goal B `(0,0)`.
- Pits `(1,4)`, `(3,2)`, `(4,5)`, the same in A and B.

## How the ice is generated

`worlds._patchy_ice_cells(variant='near')`, deterministic:

- Ice cells are all 4-neighbours of a pit, excluding pits and the reserved cells (start, Goal A, Goal B).
- That gives 12 cells: `(0,4) (1,3) (1,5) (2,2) (2,4) (3,1) (3,3) (3,5) (4,2) (4,4) (4,6) (5,5)`.
- This count of 12 also sets how many cells the far and random variants get.

## Transition probabilities

The shared slip rule is described in [README.md](README.md#scenario-slip-dynamics-scenario_slip_v1-all-77-worlds).

| cells | slip in A | slip in B (δ=1) |
|---|---|---|
| ice cells | 0.05 | 0.5 |
| everything else | 0.05 | 0.10 |

At δ, `slip_B,δ = 0.05 + δ·(slip_B − 0.05)`. Ice therefore has slip 0.275 at δ = 0.5.

Every move onto or off an ice cell has entropy 1.04 nats at δ = 1, against 0.39 nats for other moves. Because every ice cell borders a pit, a perpendicular slip on such a move can drop you into that pit.

The danger is **action-specific**:

- From `(4,4)` (ice, with pit `(4,5)` to its right), UP slips RIGHT into the pit 25% of the time.
- LEFT or DOWN from `(4,4)` cannot slip into the pit.

Entropy flags all of these moves equally, though. It marks *where* danger is possible, not *which* move is dangerous, so it is a good but imperfect proxy.

## Reference numbers (reaching Goal A in World B)

| δ | A route in B | B-optimal |
|---|---|---|
| 0.0 | 0.98 | 0.98 |
| 0.5 | 0.84 | 1.00 |
| 1.0 | 0.58 | 0.97 |

- **A route:** `(6,0)→(6,3)→(3,3)→(3,5)→(2,5)→(2,6)→(0,6)`. It passes the ice at `(3,3)`, next to pit `(3,2)`, and `(3,5)`, next to pit `(4,5)`.
- **Where the naive A policy loses its mass** (exact computation, δ = 1): almost all of it comes after a slip. The policy has been knocked onto an ice cell beside a pit, then recovers with a move whose perpendicular slip enters the pit. The worst cases are:
  - UP from `(4,4)` (13.9%);
  - RIGHT from `(4,2)` (9.1%);
  - RIGHT from `(2,4)` (8.5%).
- **B-optimal:** it follows almost the same nominal route; the ice cells on it are survivable. It differs only in *how it recovers* from slips, choosing moves whose slips cannot reach a pit, and it loses essentially no mass to pits.

So the gap is about avoiding a few specific (ice cell, direction) pairs, not about choosing a different corridor.

## Data collection

- **Source (δ = 0):** about 30–50 episodes to Goal A, recorded **once** in any patchy-ice variant. They are stored in `data/patchy_ice/delta_00/source/`.
- **Target:** about 20 episodes to Goal B at each of δ = 0.0, 0.5 and 1.0.
  - Stored in `data/patchy_ice_near/delta_XX/target/`.
  - The GUI side panel shows which moves are slippery.
  - The natural B route goes straight up column 0, so the demos mostly cover the left side of the grid.

```bash
python scripts/run_experiment.py --world patchy_ice_near
```

The patchy-ice variants share the trained AIRL source model in `policies/patchy_ice/airl_source`.

## Expected outcome

- **AIRL / BC:** they follow the A route through the ice beside the pits. Success degrades with δ towards about 0.58.
- **Proposed (β > 0):** `U_B` is high on every move touching ice, and all ice here borders a pit. The penalty should make the policy avoid ice-adjacent recoveries and stray less near pits.
  - This should improve success over α only.
  - It cannot tell a pit-ward slip from a harmless one, so it will not fully reach the 0.97 ceiling.
  - It may need a few extra steps.
- **Count penalty:** less targeted. Target demos for Goal B rarely visit the right side, so it penalises safe and icy cells alike.
- **Replanning on `T̂_B`:** strong where the demos cover the ice.

Comparing this world with [far](patchy_ice_far.md) and [random](patchy_ice_random.md) isolates *whether entropy is a good proxy for danger*.

Preliminary synthetic results:

- BC was strong (54.5% at δ = 1, quick run).
- The proposed method gave only a small gain over α only.
- Replanning on `T̂_B` was best in the full run (61.5% at δ = 1).
- AIRL trained poorly on the scripted source demos.

The scripted target demonstrator then had a looping bug (now fixed in `generate_demos.py`) that hurt the δ = 1 target demos. Regenerate `data_synthetic/patchy_ice_near` before relying on these numbers.
