# `new_hazard` — a new pit in World B

A row of pits crosses the grid with a gap at each end. The A route uses the short **left** gap. In World B a new pit closes the left gap, so the only way through is the far **right** gap.

## Layout

```
World A                       World B
    0 1 2 3 4 5 6                 0 1 2 3 4 5 6
 0  A . . B . . .              0  A . . B . . .
 1  . . . . . . .              1  . . . . . . .
 2  . . . . . . .              2  . . . . . . .
 3  . X X X X X .              3  X X X X X X .     (3,0) is a pit only in B
 4  . . . . . . .              4  . . . . . . .
 5  . . . . . . .              5  . . . . . . .
 6  S . . . . . .              6  S . . . . . .
```

- Start `(6,0)` in both worlds.
- Goal A `(0,0)`; Goal B `(0,3)`.

| | World A | World B (at every δ, including δ = 0) |
|---|---|---|
| pits | `(3,1)–(3,5)` | `(3,1)–(3,5)` plus `(3,0)` |

## Transition probabilities

The shared slip rule is described in [README.md](README.md#scenario-slip-dynamics-scenario_slip_v1-all-77-worlds).

- Slip is uniform: 0.05 in A, 0.15 in B at δ = 1, and `0.05 + 0.10·δ` in between.
- The important change is **structural**: a new terminal state, not a different dynamics model.
- δ only adds a mild, uniform increase in slip on top.

## Reference numbers (reaching Goal A in World B)

| δ | A route in B | B-optimal |
|---|---|---|
| 0.0 | 0.00 | 0.94 |
| 0.5 | 0.00 | 0.89 |
| 1.0 | 0.00 | 0.85 |

- **A route:** straight up column 0, `(6,0)→(5,0)→(4,0)→(3,0)`. In World B that is a pit, so the route fails 100% of the time at *every* δ.
- **B-optimal:** go right along row 6 to column 6, up through the gap at `(3,6)`, then back left along the top to `(0,0)`.

## Data collection

- **Source (δ = 0):** about 30–50 episodes from `(6,0)` to Goal A through the left gap.
- **Target:** about 20 episodes from `(6,0)` to Goal B at each of δ = 0.0, 0.5 and 1.0.
  - Go through the **right** gap, because the left one is now a pit.
  - Target demos therefore show the detour, but for a different goal.
- **Folder:** `data/new_hazard/delta_XX/{source,target}/`.

```bash
python scripts/run_experiment.py --world new_hazard
```

## Expected outcome

This world is a **stress test / negative control** for the method.

- **AIRL, BC, α only:** `Q_A` was learned in a world where `(3,0)` is safe and on the shortest path. All of these should walk straight into the new pit, giving about 0% success at every δ.
- **Proposed (β > 0):** `U_B` only measures dynamics uncertainty. The target demos never move into `(3,0)` (it would end the episode), so `T̂_B` has *no data* there.
  - With the default Dirichlet prior (`--prior 1`), unvisited `(s,a)` get a uniform `T̂_B` and therefore *maximum* entropy, so UP from `(4,0)` is penalised as unknown.
  - With `--prior 0`, unvisited pairs get no entropy and the penalty sees nothing.
  - Even with the prior, β has to be large enough to override the strong `Q_A` preference for the short route.
  - It cannot learn that `(3,0)` is *deadly*; it can only avoid it as *unknown*.
- **Count penalty:** penalising rarely visited actions is the more direct signal here and should do better than entropy.
- **Replanning on `T̂_B` with hazards observed in the target data:** this can reroute through the right gap, approaching the 0.85–0.94 ceiling.

Preliminary synthetic results:

- All `Q_A`-based methods were about 0% at δ ≥ 0.5.
- The oracle reached 84–90%.
- At δ = 0 the proposed method reached 55%.

The synthetic target demos used for these runs came from a scripted demonstrator that had a looping bug, since fixed in `generate_demos.py`. At δ ≥ 0.5 it often failed to find the right gap. Regenerate `data_synthetic/new_hazard` before trusting these numbers.

The takeaway is that an entropy penalty addresses *changed dynamics*, not *changed reward/terminal structure*; this world documents that limitation.
