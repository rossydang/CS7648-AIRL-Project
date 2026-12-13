# `bridge` — bridge vs detour

A short bridge between two rows of pits leads straight to Goal A. In World A the bridge is paved and perfectly safe. In World B it is icy, and a sideways slip off it drops you into a pit. A long detour along the top or bottom edge is always safe.

## Layout

```
World A                       World B (δ = 1)
    0 1 2 3 4 5 6                 0 1 2 3 4 5 6
 0  . . . . . . B              0  . . . . . . B
 1  . . . . . . .              1  . . . . . . .
 2  . . X X X . .              2  . . X X X . .
 3  S = = = = = A              3  S . ~ ~ ~ . A
 4  . . X X X . .              4  . . X X X . .
 5  . . . . . . .              5  . . . . . . .
 6  . . . . . . .              6  . . . . . . .
```

- Start `(3,0)` in both worlds.
- Goal A `(3,6)`; Goal B `(0,6)`, at the end of the top detour.
- Pits at rows 2 and 4, columns 2–4. They are the same in A and B.

## Transition probabilities

The shared slip rule is described in [README.md](README.md#scenario-slip-dynamics-scenario_slip_v1-all-77-worlds).

| cells | slip in A | slip in B (δ=1) |
|---|---|---|
| bridge `(3,2)–(3,4)` | 0.0 | 0.5 |
| paved `(3,1)`, `(3,5)` | 0.0 | 0.10 |
| everything else | 0.05 | 0.10 |

- At δ, every slip value is `slip_A + δ·(slip_B − slip_A)`. For example, the bridge has slip 0.25 at δ = 0.5.
- Because `slip(s,a) = max(map[s], map[s+a])` and slips go perpendicular *from the current cell*, at δ = 1:
  - RIGHT from `(3,1)` onto the bridge has slip 0.5 and entropy 1.04 nats. A slip from there lands on `(2,1)` or `(4,1)`, which is safe but off course.
  - Every other action from `(3,1)` has slip 0.10 and entropy 0.39 nats.
  - Each move *on* the bridge, from `(3,2)` and `(3,3)`, has slip 0.5 with perpendiculars that are pits. That is a 50% chance of death per bridge step.
- The penalty therefore flags the bridge one step before entering it, and on every step across it.
- In World A the bridge moves are deterministic, so `KL(P_A ‖ P_B)` is infinite there. This is the only world where that happens.

## Reference numbers (reaching Goal A in World B)

| δ | A route in B | B-optimal |
|---|---|---|
| 0.0 | 1.00 | 1.00 |
| 0.5 | 0.41 | 0.99 |
| 1.0 | 0.18 | 0.99 |

- **A route:** straight across the bridge, `(3,0)→(3,1)→…→(3,6)`.
- **B-optimal:** the edge detour, e.g. up column 0–1, along row 0 and down column 6. It costs about 6 extra steps but is almost perfectly safe.

This is the world with the largest gap between naive transfer and the ceiling.

## Data collection

- **Source (δ = 0):** about 30–50 episodes to Goal A, normally straight across the bridge.
- **Target:** about 20 episodes to Goal B at each of δ = 0.0, 0.5 and 1.0.
  - Avoid the bridge, as a careful expert would; go up and along the top row.
  - Target demos therefore rarely step onto the bridge. `T̂_B` learns the bridge mostly through the occasional visit, and through *missing* data for it (see the count-penalty baseline).
- **Folder:** `data/bridge/delta_XX/{source,target}/`.

```bash
python scripts/run_experiment.py --world bridge
```

## Expected outcome

- **AIRL / BC:** they cross the bridge. Success should drop with δ towards the 0.18 "A route" number. BC also copies the source demos' bridge route exactly.
- **α only:** it sharpens the bridge route; no improvement, possibly worse.
- **Proposed (α, β > 0):** the bridge actions have the highest `U_B`. With a large enough β the policy should leave the bridge for the detour, with success moving towards the 0.99 ceiling at the cost of more steps. This is the **best-case world** for the method.
- **Count penalty:** this also helps, because the bridge is under-visited in the target demos.
- **Replanning on `T̂_B`:** it finds the detour if the demos give enough evidence about the bridge.

Preliminary synthetic result (quick run, δ = 1, success rate):

| method | success |
|---|---|
| AIRL | 5% |
| BC | 12.5% |
| proposed | 27% |
| oracle | 100% (via the detour) |

The proposed method improves but is far from the ceiling. Q_A strongly prefers the short route, so β has to be large to overcome it.
