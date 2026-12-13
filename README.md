# AIRL Wumpus — wall-safe KL-calibrated dynamics

Run with Python 3.10+. Create a virtual environment and install the package in editable mode (this also installs the dependencies):

```bash
python -m venv my_env && source my_env/bin/activate
python -m pip install -e .
python scripts/gui.py
```

## Project structure

```
src/airl_transfer/   library code (import as airl_transfer.*): worlds, environment, collect, gui,
                     train_airl, transfer_policy, run_experiment, experiment_plots/report, paths
scripts/             entry points and helpers (gui, run_experiment, train_airl, generate_demos,
                     paper_plots, publish_results, visualize_*, analyze_data, ...)
tests/               unittest suite
data/                human demonstrations, data/<world>/delta_XX/{source,target}/*.json
policies/            saved BC policies
docs/                proposal, docs/worlds/ (one page per world), docs/methods/ (one page per method)
results/             tracked, curated results: per run setup, comparison tables, main plots
local_results/       gitignored, full outputs of every run (experiments/, transfer/, rollouts/, mle/, logs/)
```

Paths are resolved from the repository root (`src/airl_transfer/paths.py`), so scripts can be run from any directory.
Full runs go to `local_results/`. To share a run, publish a small summary into the tracked `results/` folder:

```bash
python scripts/publish_results.py 2026-12-13_beta_sweep --extra local_results/BETA_SWEEP_2026-12-13.md
```

## Worlds and one-command experiments

Besides the original Wumpus world, `src/airl_transfer/worlds.py` defines 7x7 transfer scenarios: `bridge` (icy bridge vs. detour), `shifted_start` (World B starts elsewhere), `patchy_ice_near` / `patchy_ice_far` / `patchy_ice_random` (ice next to / far from / unrelated to pits), and `new_hazard` (a pit in B closes the A route). See [docs/worlds/](docs/worlds/README.md) for one page per world (layout, transition generation, expected outcome), [docs/methods/](docs/methods/README.md) for one page per compared method, and `SCRIPT_REFERENCE.md` for the scripts.

**Collecting data** (`python scripts/gui.py`, press `M` to choose the world, `T` for source/target, left/right for delta):

| world | source demos (World A, Goal A) | target demos (World B, Goal B) |
|---|---|---|
| `bridge`, `shifted_start`, `new_hazard` | 30–50 episodes | ~20 episodes at each of delta 0.0, 0.5, 1.0 |
| `patchy_ice_*` | 30–50 episodes **once** (shared by all three variants) | ~20 episodes per variant at delta 0.0, 0.5, 1.0 |

Follow the hint shown in the menu (e.g. for `bridge` targets, a careful expert avoids the icy bridge). More target episodes per delta give better `T_B_hat` estimates.

**Running:** `python scripts/run_experiment.py --world bridge` trains AIRL, evaluates all methods at every delta that has target data and writes a report, CSVs, arrays, figures and a copy of the input data to `local_results/experiments/bridge/<timestamp>/`. To test the pipeline without human data: `python scripts/generate_demos.py --world bridge --task source --episodes 40`, `python scripts/generate_demos.py --world bridge --task target --delta-levels 0 5 10 --episodes 25`, then `python scripts/run_experiment.py --world bridge --data-root data_synthetic`.

## Controls

- **M** (menu): cycle world layouts (see above)
- **G** (menu): cycle grid sizes 3×3, 5×5, 7×7, 9×9 (classic world only)
- **Left / Right** (menu): set dynamics level 0–10, i.e. delta = level / 10
- **T** (menu): toggle Source Goal A / Target Goal B; **Enter**: play
- **WASD / arrows**: execute valid movements, sampled from the true transition distribution
- **TAB**: preview the next **valid** intended direction without taking a step
- **P**: save demonstrations and train/show frequency-based behavior cloning (BC) policy
- **R**: save incomplete episode and restart; **Esc**: save and return to menu
- On reaching the active goal or central Wumpus: show a **small, persistent bottom-of-window status line** identifying Goal A/B or the Wumpus (green for goal, red for Wumpus), save the terminal episode, and **immediately reset to the starting position**. No popup or overlay appears. The bottom line continues showing the most recent terminal event until another session starts. The reset is not logged as an action.

**Blocked wall actions:** Commands directed off the grid do **nothing** and are **not recorded**. This is necessary because an impossible intended direction cannot simultaneously have >=50% probability AND zero probability of going through a wall. The GUI shows zero probabilities for wall directions; TAB cycles only among allowed actions. Invalid actions are excluded from both models.

Goal A is `(0,N-1)`, Goal B is `(0,0)`, start is `(N-1,0)` and the **fixed Wumpus** is `(N//2,N//2)` in both worlds for every grid size N and every delta.

## Source and target transition models

For each **valid** state-action pair `(s,a)`:

1. Draw a reproducible source directional distribution `P_A(.|s,a)` with **70–90%** on the intended direction and the remaining mass randomly split among other **valid** directions with a Dirichlet(1,...,1) draw. All directions that hit a wall have probability **0**.
2. Draw a distinct full-shift target distribution `P_B^1(.|s,a)`: intended probability in [0.50,0.65], remaining mass random over other valid directions. Reject draws unless the **forward KL divergence**, `D_KL(P_A || P_B^1)`, lies in **[0.05,0.50] nats**. This threshold applies for **every valid (s,a)** at full shift, not as an average over states.
3. For target shift level `delta=level/10`, find a convex mixing weight `lambda(s,a,delta)` by numerical bisection such that

   `P_B^delta = (1-lambda)*P_A + lambda*P_B^1`,

   `D_KL(P_A || P_B^delta) = delta * D_KL(P_A || P_B^1)`.

   Note: **lambda != delta** in general. Mixing probabilities directly with weight delta would **not** produce linear KL divergence.

Source world always uses P_A (effective delta=0). At target delta=0, the models are identical and KL is **0**. For intermediate delta, KL grows proportionally toward its full-shift value. The 0.05-nat minimum only applies at **delta=1**; it cannot simultaneously hold at delta=0. Intended-direction probability stays >=50% for all source/target distributions because each interpolated distribution is a convex combination of valid endpoints.

`DEFAULT_DYNAMICS_SEED = 2026` is fixed so source and target worlds use identical source/full-shift endpoints across episodes and delta values. Change the seed deliberately to create a different experimental setup. Gameplay randomness is separate.

All KL measurements use **direction/next-state distributions** because all allowed directions lead to unique adjacent next states. `kl_divergence(p,q)` uses natural logarithms (units: nats). The GUI displays the KL from source to the current previewed target and the KL at full shift.

## Downstream planning / MLE

`world.transition_tensor()` returns `[n_states, 4, n_states]`, **with all-zero rows for invalid, wall-directed actions**. It is mandatory to exclude invalid rows with `world.action_mask()` before value iteration or any policy softmax. In particular, these zero rows are **not** stochastic distributions and must never be treated as selectable actions:

```python
from environment import GridWorld
world = GridWorld(size=5, delta_level=7, task='target')
T_true = world.transition_tensor()
valid_mask = world.action_mask()  # shape (25, 4)
assert (T_true.sum(axis=-1)[valid_mask] > 0.999999).all()
assert (T_true.sum(axis=-1)[~valid_mask] == 0).all()
```

Manual demonstrations are saved to `data/grid_5x5/delta_07/target/episode_*.json`, in `transitions: [[state, action, next_state, reward, done], ...]` format and include the seed, version, KL metric and endpoint KL bounds. For example:

```python
from collect import load_trajectories, mle_transition_model
D_B = load_trajectories(grid_size=5, task='target', delta_level=7)
T_hat, observed = mle_transition_model(D_B, n_states=25)
```

The MLE model leaves **unobserved** `(s,a)` rows as zeros, including wall-blocked actions. Use `observed & valid_mask` to identify valid actions with data and decide what to do about unknown but valid actions. No invalid action is recorded by the GUI.

The dynamics version is now `kl_wall_safe_v4`; older demonstrations are **excluded by default** by `load_trajectories` and the policy generator. Do not reuse previously trained models based on the old transition model without retraining.

## Tests

```bash
python -m unittest discover -s tests -v
```

The test suite checks all four grid sizes, source and target constraints, boundary actions, probability normalization, KL interpolation at every delta level, dataset/policy saving, and automatic terminal reset. A graphical Pygame rendering test is not included.
