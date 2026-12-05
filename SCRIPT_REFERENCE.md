# Script Reference

This page describes the roles, entry points, outputs, and dependencies of the Python scripts in the AIRL Wumpus project. Run scripts from the repository root unless otherwise noted.

## `environment.py`

**Purpose:** Defines `GridWorld`, the stochastic tabular simulator shared by data collection, AIRL training, MLE evaluation and policy rollouts. It is a module, not normally run directly.

**Key responsibilities:**
- Supports `GRID_SIZES = (3, 5, 7, 9)`, row-major integer states, and four cardinal actions.
- Places Goal A at the top-right, Goal B at the top-left, the start at the bottom-left, and the Wumpus in the center for both worlds.
- Determines valid actions and excludes movements through grid boundaries.
- Generates reproducible source and full-shift target probability distributions using `dynamics_seed`.
- Implements the KL-calibrated change in transition dynamics as delta increases (0–10).
- Samples stochastic next states, applies terminal rewards and supports episode reset.

**Useful APIs:** `GridWorld(...)`, `valid_actions(state)`, `is_valid_action(state, action)`, `action_mask()`, `direction_probabilities(state, action)`, `transition_probabilities(state, action)`, `transition_tensor()`, `step(action)`, `reset()`, and `kl_divergence(state, action)`.

`transition_tensor()` has shape `(N*N, 4, N*N)`; invalid actions have all-zero rows. Always use `action_mask()` to exclude them. Calling a wall-directed action is invalid.

## `gui.py`

**Purpose:** Launches an interactive Pygame game to collect human demonstrations for Source Goal A or Target Goal B.

```bash
python gui.py
```

**Menu:** `G` cycles sizes; left/right changes delta level; `T` toggles source/target; `Enter` starts play.

**During play:** WASD/arrow keys execute an intended action; `Tab` previews the next valid action without moving; `P` saves/shows a behavior-cloning policy; `R` resets and saves an incomplete episode; `Esc` returns to the menu. Wall-directed keypresses are ignored. Each sampled move is logged to `collect.py`.

The right-hand information panel shows the *true* transition probabilities for the previewed state/action and the relevant KL difference; these are provided to the human demonstrator and are not used as MLE estimates. On reaching the active goal or Wumpus, the episode is saved and the agent is immediately reset. A small status line at the bottom reports the terminal outcome (no large overlay).

**Writes:** episode JSON files in `data/…` and BC policy files in `policies/…` when requested. **Reads:** `environment.py`, `collect.py`, `policy.py`.

## `collect.py`

**Purpose:** Stores episode trajectories and provides reusable data-loading and transition-count utilities. It is a library module, not a command-line program.

**Episode format:**

```json
{
  "grid_size": 5,
  "delta_level": 5,
  "task": "target",
  "dynamics_version": "kl_wall_safe_v4",
  "dynamics_seed": 2026,
  "transitions": [
    [20, 0, 15, -0.01, false]
  ]
}
```

*Illustrative abbreviated record; actual episodes also include goals, Wumpus position, success/completion metadata, action mapping, etc. A sample transition should be interpreted using the environment in which it was recorded.*

**Useful APIs:**
- `TrajectoryCollector(world).record(s, a, s_next, reward, done)` — append transition.
- `TrajectoryCollector(world).save(completed=...)` — write a timestamped JSON episode.
- `load_trajectories(grid_size=5, task='target', delta_level=5)` — retrieve compatible episodes.
- `episode_counts(...)` — count total, completed, successful and incomplete episodes.
- `transition_counts(episodes, n_states)` — create integer counts `(S,4,S)`.
- `mle_transition_model(episodes, n_states)` — return `(T_hat, observed_mask)`.

**Important:** Loading filters by dynamics version and seed unless explicitly overridden. MLE uses `N(s,a,s_next)/N(s,a)` and leaves unobserved state-action rows at zero, which is *not* a probability distribution.

## `policy.py`

**Purpose:** Trains a **behavior cloning (BC)** baseline by counting expert actions in each state. This is *not* AIRL.

**APIs:** `behavior_clone(episodes, n_states)` and `save_bc_policy(world, ...)`. The Pygame GUI invokes the latter when `P` is pressed.

**Output:** Source BC at `policies/grid_5x5/delta_all/source_bc_policy.json` (Source episodes are combined across delta levels because source dynamics do not change); Target BC at `policies/grid_5x5/delta_05/target_bc_policy.json` for the selected delta.

The JSON provides empirical action probabilities, most frequent actions, state-action counts, and coverage. Unvisited states do not have a learned preferred action.

## `analyze_data.py`

**Purpose:** Diagnose missing or incompatible demonstrations and summarize collection progress by task and delta.

```bash
python analyze_data.py --grid-size 5
python analyze_data.py --grid-size 5 --data-root /path/to/data
```

**Reads:** saved episode JSON via `collect.py`. **Prints:** data directory location, total JSON files, source and target completed/partial counts by delta level, Target goal completions, and the number of excluded files with incompatible dynamics version/seed. Does not train models or rewrite data.

If Target episodes appear as zero, first check whether they were recorded at the delta level being analyzed, whether the GUI was set to TARGET, and whether their metadata matches the current environment version and seed.

## `train_airl.py`

**Purpose:** Train a **tabular AIRL** reward and stochastic policy from Source World Goal A demonstrations.

```bash
python train_airl.py --grid-size 5 --iterations 150
python train_airl.py --grid-size 5 --data-root /path/to/data --iterations 150
```

**Inputs:** compatible Source World episodes in `data/…`; known source transition model from `environment.py`. Source episodes are pooled across delta folders. The trainer does not need Target demonstrations.

**Method:** Alternates between a tabular AIRL discriminator and generator-policy updates. The shaped discriminator logit has the form

\[
f(s,a,s') = g(s,a) + \gamma(1-\mathrm{done})h(s') - h(s),
\]

and the generator is improved using soft value iteration on the learned reward `g(s,a)`. Invalid actions and terminal states are masked. Ground-truth goal/Wumpus rewards are used for evaluation, not the discriminator's training target.

**Outputs (default):**

| File | Contents |
|---|---|
| `policies/grid_5x5/airl_source/airl_model.npz` | `reward`, `potential`, `Q`, `V`, `policy`, `action_mask`, `transition_matrix` |
| `policies/grid_5x5/airl_source/airl_policy.json` | Human-readable learned values, policy and run metadata |
| `policies/grid_5x5/airl_source/training_history.csv` | Per-iteration discriminator loss and generated-policy evaluation stats |

**Typical arrays:** `Q` and `policy` have shape `(25,4)` for a 5×5 grid. `reward` is the learned AIRL reward, not necessarily the simulator reward. The printed arrow grid is the most likely action in each nonterminal state.

Common flags include `--iterations`, `--rollouts`, `--max-steps`, `--seed`, `--dynamics-seed`, `--gamma`, `--temperature`, `--disc-updates`, `--learning-rate`, `--policy-step`, `--eval-rollouts`, and `--output`. Use `python train_airl.py --help` for full options.

**Scope:** This is a compact experimental discrete AIRL baseline, not a full deep-neural-network AIRL implementation.

## `visualize_mle.py`

**Purpose:** Estimate **Target World** transition dynamics from human Goal B demonstrations via maximum likelihood, then produce plots and diagnostics.

```bash
python visualize_mle.py --grid-size 5 --delta-level 5 --show
python visualize_mle.py --grid-size 5 --delta-level 5 --compare-true
```

**Inputs:** compatible Target episodes for the selected grid size, delta and dynamics seed. The target model is fitted from demonstrations, not from ground-truth transition probabilities.

**Visualizations:** state-action sample counts, estimated destination-cell probabilities for a selected state and action, a probability comparison bar chart, and state-level coverage. In the interactive matplotlib window, click a cell to select a state and use arrow keys/WASD to choose an intended action.

**Outputs:**

| File | Contents |
|---|---|
| `mle_results/grid_5x5/delta_05/target_mle.npz` | `T_hat`, `transition_counts`, `sample_counts`, `valid_action_mask`, `observed_mask` and metadata |
| `mle_results/grid_5x5/delta_05/state_action_coverage.csv` | Per-state/action observation counts, coverage and estimated entropy |
| `mle_results/grid_5x5/delta_05/mle_visualization_state_*.png` | Saved visualization for the chosen state/action |

Use `--compare-true` to assess estimation error against the known simulator transition model; this comparison is diagnostic only, not used to fit `T_hat`.

**Coverage** = number of observed *valid* state-action pairs divided by the number of valid pairs. A pair seen once counts as covered even though its estimated distribution may still be inaccurate. Zero MLE rows for unobserved actions must not be interpreted as deterministic transitions.

## `run_airl_policy.py`

**Purpose:** Evaluate the *same learned source AIRL policy* in Source A and Target B to measure performance under shifted dynamics.

```bash
# Numerical evaluation of 200 episodes per world
python run_airl_policy.py --grid-size 5 --delta-level 5 --episodes 200

# Animated subset of the rollouts
python run_airl_policy.py --grid-size 5 --delta-level 5 --episodes 200 --render

# Target dynamics sweep (source baseline + delta levels 0–10)
python run_airl_policy.py --grid-size 5 --all-deltas --episodes 500

# Always choose the policy's highest-probability valid action
python run_airl_policy.py --grid-size 5 --delta-level 5 --greedy
```

**Inputs:** model produced by `train_airl.py` (`airl_model.npz`) and dynamics from `environment.py`. Use `--model` to specify an alternate model path. The loader validates relevant model shapes/action masks; if companion AIRL metadata is present, it verifies dynamics compatibility.

**Evaluation objective:** **Goal A in both worlds**. Target World B supplies the shifted *dynamics*, but Goal B is intentionally **not terminal** during transfer evaluation. Hitting the Wumpus remains terminal.

**Metrics:** Goal A success rate, Wumpus collision rate, timeout rate, mean episode length, and mean return. `--render` shows the first few episodes per setting in Pygame; `Space` pauses and `Esc` closes the viewer.

**Outputs:** `rollout_results/rollout_summary.csv`, `episode_results.csv`, and `sample_trajectories.json`.

**Scope:** This is a standard AIRL policy-transfer *baseline*. It does not compute an MLE-based entropy-adjusted Target policy or train a new policy in World B.

## Test scripts

Run all test modules:

```bash
python -m unittest discover -v
```

- `test_environment.py`: grid sizes, Wumpus consistency, action validity, wall-safe probabilities and KL scaling.
- `test_terminal_reset.py`: terminal trajectory saving, immediate reset, status-only UI and blocked input behavior.
- `test_target_counts.py`: data-root stability and episode count filtering by delta, task and dynamics metadata.
- `test_airl.py`: tabular soft value iteration, discriminator training and expert data parsing.
- `test_visualize_mle.py`: empirical counts, MLE, observation masks and validation of recorded actions.
- `test_run_airl_policy.py`: transfer evaluation goal handling, rollout and greedy-action behavior.

Tests supplement but do not replace manual Pygame interaction testing or evaluation on your own demonstrations.

## End-to-end dependencies

```text
                 environment.py
                       |
           +-----------+-----------+
           |                       |
         gui.py                 run_airl_policy.py <--- train_airl.py
           |                           ^                   ^
           v                           |                   |
       collect.py ---------------------+-------------------+
           |                                               
           +----> policy.py (BC)
           |
           +----> analyze_data.py
           |
           +----> visualize_mle.py (Target MLE)

Source demonstrations ---> train_airl.py ---> learned reward, Q_A, pi_A
Target demonstrations ---> visualize_mle.py ---> T_B_hat, observation mask
Learned pi_A + World A/B simulator ---> run_airl_policy.py ---> baseline metrics
```

For subsequent research, an additional transfer module can combine learned `Q_A` with a properly handled `T_B_hat` and an uncertainty/entropy penalty, then reuse the rollout evaluator for controlled comparisons.
