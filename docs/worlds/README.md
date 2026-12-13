# Worlds

Each world defines a **source World A** (where Goal A is demonstrated and AIRL is trained) and a **target World B** (where only demonstrations of a *different* goal, Goal B, are available). The transfer task is always to **reach Goal A in World B** using

    π_B(a|s) ∝ exp(α · Q_A(s,a) − β · U_B(s,a))

where `Q_A` comes from the AIRL reward learned in World A, and `U_B` is the uncertainty (entropy) of the transition model `T̂_B` estimated by MLE from the Goal B demonstrations.

| world | file | what changes from A to B | question |
|---|---|---|---|
| `wumpus` | [wumpus.md](wumpus.md) | every transition is randomly perturbed (KL-calibrated) | the original proposal setting |
| `bridge` | [bridge.md](bridge.md) | the short bridge becomes icy | does the penalty pick the safe detour? |
| `shifted_start` | [shifted_start.md](shifted_start.md) | start corner moves, everything is slightly more slippery | do AIRL values generalise to unvisited states? |
| `patchy_ice_near` | [patchy_ice_near.md](patchy_ice_near.md) | ice appears next to the pits | penalty when uncertainty = danger |
| `patchy_ice_far` | [patchy_ice_far.md](patchy_ice_far.md) | ice appears far from the pits | penalty when uncertainty ≠ danger |
| `patchy_ice_random` | [patchy_ice_random.md](patchy_ice_random.md) | ice appears at random cells | penalty when uncertainty is unrelated to danger |
| `new_hazard` | [new_hazard.md](new_hazard.md) | a new pit blocks the A route | can target demos warn about an unseen hazard? |

## Shared conventions

- **Coordinates** are `(row, col)`, with row 0 at the top. Actions are UP, RIGHT, DOWN, LEFT. Moves into a wall are illegal; they are masked out and never recorded.
- **Map legend:** `S` start, `A` Goal A, `B` Goal B, `X` pit/Wumpus (terminal, −1), `.` normal cell, `=` zero-slip (paved) cell, `~` ice (slip 0.5).
- **Rewards:** −0.01 per step, +1 for the goal, −1 for a hazard (terminal).
- **Episodes:** at most 60 steps in the classic world and 100 in the 7×7 worlds.
- **Delta.** `δ = level/10` measures how far World B's dynamics have moved from A (GUI left/right keys, `--delta-levels`). B-only *structure* (a new start, a new pit) is present at every δ; δ only scales the dynamics.
- **Evaluation** of transfer always uses World B dynamics, B hazards and B starts, with Goal A terminal. Goal B is just a normal cell there.

### Scenario slip dynamics (`scenario_slip_v1`, all 7×7 worlds)

Every 7×7 world uses the same rule; only the slip map differs:

1. Each cell has a slip value, `map_A` for World A and `map_B,full` for World B at δ = 1.
2. The slip of an action is `slip(s,a) = max(map[s], map[s+a])`. An action is as slippery as the more slippery of the cell you stand on and the cell you step onto. **Stepping onto ice is therefore the uncertain action**, so the entropy penalty sees ice one step ahead.
3. `P(s+a | s,a) = 1 − slip(s,a)`. The slip mass is split evenly over the *legal perpendicular* directions. At a wall, only one perpendicular may be legal, and it then gets all the slip.
4. `map_B,δ = (1 − δ)·map_A + δ·map_B,full`.

Transition entropy of an interior move (two perpendiculars) for reference:

| slip | 0 | 0.05 | 0.10 | 0.15 | 0.20 | 0.50 |
|---|---|---|---|---|---|---|
| entropy (nats) | 0 | 0.23 | 0.39 | 0.53 | 0.64 | 1.04 |

The classic `wumpus` world uses different, randomly generated dynamics (see [wumpus.md](wumpus.md)).

## Collecting data and running

```bash
python scripts/gui.py                                   # M: world, T: source/target, ←/→: delta, Enter: play
python scripts/run_experiment.py --world <name>         # trains AIRL, evaluates every method at every δ with target data
```

- Data goes to `data/<world>/delta_XX/{source,target}/`.
- The classic world uses `data/grid_5x5/...` instead.
- The three patchy-ice variants share their source data under `data/patchy_ice/`.
- Results are written to `local_results/experiments/<world>/<timestamp>/`.
- Without human data, use `generate_demos.py` to write scripted demos to `data_synthetic/`, then pass `--data-root data_synthetic` (see [../../SCRIPT_REFERENCE.md](../../SCRIPT_REFERENCE.md)).

Each world file lists **reference numbers** computed exactly from the true dynamics (no learning), using a near-optimal Boltzmann expert:

- **A route in B:** probability of reaching Goal A in World B when the A-optimal policy is used unchanged. This is roughly the outcome to expect from naive transfer.
- **B-optimal:** probability of reaching Goal A in World B with a policy that is optimal for the true B dynamics. This is an upper bound for any transfer method.

These values are the floor and ceiling against which the methods should be read.

Observed results quoted in the world files are **preliminary**. They come from scripted (synthetic) demonstrations, mostly `--quick` runs. They are not final results, and should be replaced by runs on human-collected data.
