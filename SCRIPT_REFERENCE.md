# Script Reference

This page describes the roles, entry points, outputs, and dependencies of the Python scripts in the AIRL Wumpus project.

**Layout:** library modules live in `src/airl_transfer/` (install once with `python -m pip install -e .`; import as `airl_transfer.<module>`). Runnable entry points are in `scripts/`: `gui`, `run_experiment`, `train_airl`, `generate_demos`, `transfer_policy` and `run_airl_policy` are thin wrappers around the module's `main()`, while `analyze_data`, `visualize_mle`, `visualize_airl_policy`, `load_policy`, `paper_plots` and `publish_results` are standalone helpers. Tests are in `tests/`. All default paths are resolved from the repository root (`src/airl_transfer/paths.py`), so commands work from any directory. Generated outputs go to the gitignored `local_results/`; the curated, tracked summaries are in `results/`.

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
python scripts/gui.py
```

**Menu:** `M` cycles world layouts (`wumpus`, `bridge`, `shifted_start`, `patchy_ice_near/far/random`, `new_hazard`; see `worlds.py`); `G` cycles sizes (classic world only, the others are fixed 7x7); left/right changes delta level; `T` toggles source/target; `Enter` starts play. The menu shows the world's description, what to demonstrate, and the folder the episodes will be saved to.

**World display:** cells are shaded by slip probability (value printed in each cell), `S` marks start cells, red `X` marks pits (classic keeps the Wumpus). The panel shows the slip and transition entropy of the previewed move and how many episodes exist on disk for the current world/task/delta.

**During play:** WASD/arrow keys execute an intended action; `Tab` previews the next valid action without moving; `P` saves/shows a behavior-cloning policy; `R` resets and saves an incomplete episode; `Esc` returns to the menu. Wall-directed keypresses are ignored. Each sampled move is logged to `collect.py`.

The right-hand information panel shows the *true* transition probabilities for the previewed state/action and the relevant KL difference; these are provided to the human demonstrator and are not used as MLE estimates. On reaching the active goal or Wumpus, the episode is saved and the agent is immediately reset. A small status line at the bottom reports the terminal outcome (no large overlay).

**Writes:** episode JSON files in `data/…` and BC policy files in `policies/…` when requested. **Reads:** `environment.py`, `collect.py`, `policy.py`.

## `worlds.py`

**Purpose:** Registry of world layouts. `wumpus` is the original KL-calibrated world (unchanged). The other worlds are fixed 7x7 layouts with structured slip dynamics: a legal move goes the intended way with probability `1 - slip(s,a)` and otherwise slips evenly to the legal perpendicular directions; `slip(s,a) = max(slip_map[s], slip_map[s+a])`, so stepping *onto* ice is the uncertain action; World B at level delta interpolates `slip_A + delta * (slip_B - slip_A)`. B-only structure (new start, new pits) is present at every delta. Per-world descriptions (layout, how transitions are generated, expected outcome) are in [docs/worlds/](docs/worlds/README.md).

| world | tests |
|---|---|
| `bridge` | Short paved bridge between two pit rows in A; the bridge is icy in B. Does the penalty move the A policy onto the detour? |
| `shifted_start` | B starts in a different corner. Do AIRL values generalise to states BC never saw? |
| `patchy_ice_near` / `_far` / `_random` | Ice patches in B next to pits / far from pits / random. When does "uncertain" mean "dangerous"? All three share one set of source demos (`data/patchy_ice/...`). |
| `new_hazard` | B adds a pit that closes the A route. Can Goal-B demos warn the A policy about it? |

**Data layout:** classic `data/grid_NxN/delta_XX/<task>/`; other worlds `data/<world>/delta_XX/<task>/`. AIRL models: `policies/grid_NxN/airl_source/` or `policies/<world>/airl_source/`.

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
python scripts/analyze_data.py --grid-size 5
python scripts/analyze_data.py --grid-size 5 --data-root /path/to/data
```

**Reads:** saved episode JSON via `collect.py`. **Prints:** data directory location, total JSON files, source and target completed/partial counts by delta level, Target goal completions, and the number of excluded files with incompatible dynamics version/seed. Does not train models or rewrite data.

If Target episodes appear as zero, first check whether they were recorded at the delta level being analyzed, whether the GUI was set to TARGET, and whether their metadata matches the current environment version and seed.

## `train_airl.py`

**Purpose:** Train a **tabular AIRL** reward and stochastic policy from Source World Goal A demonstrations.

```bash
python scripts/train_airl.py --grid-size 5 --iterations 150
python scripts/train_airl.py --grid-size 5 --data-root /path/to/data --iterations 150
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

Common flags include `--iterations`, `--rollouts`, `--max-steps`, `--seed`, `--dynamics-seed`, `--gamma`, `--temperature`, `--disc-updates`, `--learning-rate`, `--policy-step`, `--eval-rollouts`, and `--output`. Use `python scripts/train_airl.py --help` for full options.

**Scope:** This is a compact experimental discrete AIRL baseline, not a full deep-neural-network AIRL implementation.

## `visualize_mle.py`

**Purpose:** Estimate **Target World** transition dynamics from human Goal B demonstrations via maximum likelihood, then produce plots and diagnostics.

```bash
python scripts/visualize_mle.py --grid-size 5 --delta-level 5 --show
python scripts/visualize_mle.py --grid-size 5 --delta-level 5 --compare-true
```

**Inputs:** compatible Target episodes for the selected grid size, delta and dynamics seed. The target model is fitted from demonstrations, not from ground-truth transition probabilities.

**Visualizations:** state-action sample counts, estimated destination-cell probabilities for a selected state and action, a probability comparison bar chart, and state-level coverage. In the interactive matplotlib window, click a cell to select a state and use arrow keys/WASD to choose an intended action.

**Outputs:**

| File | Contents |
|---|---|
| `local_results/mle/grid_5x5/delta_05/target_mle.npz` | `T_hat`, `transition_counts`, `sample_counts`, `valid_action_mask`, `observed_mask` and metadata |
| `local_results/mle/grid_5x5/delta_05/state_action_coverage.csv` | Per-state/action observation counts, coverage and estimated entropy |
| `local_results/mle/grid_5x5/delta_05/mle_visualization_state_*.png` | Saved visualization for the chosen state/action |

Use `--compare-true` to assess estimation error against the known simulator transition model; this comparison is diagnostic only, not used to fit `T_hat`.

**Coverage** = number of observed *valid* state-action pairs divided by the number of valid pairs. A pair seen once counts as covered even though its estimated distribution may still be inaccurate. Zero MLE rows for unobserved actions must not be interpreted as deterministic transitions.

## `run_airl_policy.py`

**Purpose:** Evaluate the *same learned source AIRL policy* in Source A and Target B to measure performance under shifted dynamics.

```bash
# Numerical evaluation of 200 episodes per world
python scripts/run_airl_policy.py --grid-size 5 --delta-level 5 --episodes 200

# Animated subset of the rollouts
python scripts/run_airl_policy.py --grid-size 5 --delta-level 5 --episodes 200 --render

# Target dynamics sweep (source baseline + delta levels 0–10)
python scripts/run_airl_policy.py --grid-size 5 --all-deltas --episodes 500

# Always choose the policy's highest-probability valid action
python scripts/run_airl_policy.py --grid-size 5 --delta-level 5 --greedy
```

**Inputs:** model produced by `train_airl.py` (`airl_model.npz`) and dynamics from `environment.py`. Use `--model` to specify an alternate model path. The loader validates relevant model shapes/action masks; if companion AIRL metadata is present, it verifies dynamics compatibility.

**Evaluation objective:** **Goal A in both worlds**. Target World B supplies the shifted *dynamics*, but Goal B is intentionally **not terminal** during transfer evaluation. Hitting the Wumpus remains terminal.

**Metrics:** Goal A success rate, Wumpus collision rate, timeout rate, mean episode length, mean/std steps to goal (successful episodes only; NaN if none), and mean return. `--render` shows the first few episodes per setting in Pygame; `Space` pauses and `Esc` closes the viewer.

**Outputs:** `local_results/rollouts/rollout_summary.csv`, `episode_results.csv`, and `sample_trajectories.json`.

**Scope:** This is a standard AIRL policy-transfer *baseline*. It does not compute an MLE-based entropy-adjusted Target policy or train a new policy in World B; see `transfer_policy.py`.

## `transfer_policy.py`

**Purpose:** Implement the proposed entropy-penalized transfer policy and compare it with the unmodified AIRL policy in Target World B at every delta level that has target demonstrations.

```bash
python scripts/transfer_policy.py --grid-size 5
python scripts/transfer_policy.py --delta-levels 5 10 --alphas 4 8 16 --betas 0 2 8 --prior 0
```

**Method:** `pi_target(a|s) = softmax(alpha * Q_A(s,a) - beta * U_B(s,a))`, where `Q_A` comes from `airl_model.npz` and `U_B` is the Shannon entropy (nats) of `T_B_hat` estimated from Goal B demonstrations. `T_B_hat` is the Dirichlet posterior mean with `--prior` pseudo-counts per legal successor (default 1). With `--prior 0`, it uses the raw MLE. Unobserved legal pairs always get the maximum entropy `log(#successors)`. Since the AIRL policy is `softmax(Q_A / temperature)`, `alpha = 1/temperature`, `beta = 0` reproduces the baseline exactly.

**Protocol:** Grid-search `(alpha, beta)` by mean return on tuning rollouts (`--tune-seed`), then evaluate the selected policy on separate test rollouts (`--test-seed`). As an ablation, the best `alpha` with `beta = 0` (temperature-tuned AIRL that ignores Goal B demonstrations and `T_B_hat`, but is still selected with Goal A rollouts in World B) is evaluated the same way. The unmodified source behavior-cloning policy (action frequencies from all current source demonstrations, rebuilt at run time rather than read from the saved BC JSON; unvisited nonterminal states act uniformly over legal actions) is evaluated as a second baseline. As in `run_airl_policy.py`, Goal A is the evaluation goal and Goal B is not terminal.

**Outputs:** `local_results/transfer/hyperparameter_search.csv` (all tuning runs) and `local_results/transfer/comparison.csv` (per-delta test metrics for BC, AIRL, alpha-only ablation and transfer policy, including steps to goal; differences; and 95% CI half-widths for rate differences against AIRL and BC).

**Caveat:** Hyperparameter tuning uses rollouts in Target World B, i.e., assumes evaluation interaction with the target environment.

## `generate_demos.py`

**Purpose:** Scripted near-optimal demonstrator (Boltzmann policy `softmax(Q*/0.02)` over near-hard value-iteration Q-values on the true dynamics and rewards; soft VI at the sampling temperature would reward endless wandering via its entropy bonus) for pipeline testing or for topping up data. Writes to `data_synthetic/` by default so scripted and human demonstrations never mix; episodes are marked `"demonstrator": "scripted"`.

```bash
python scripts/generate_demos.py --world bridge --task source --episodes 40
python scripts/generate_demos.py --world bridge --task target --delta-levels 0 5 10 --episodes 25
```

## `run_experiment.py`

**Purpose:** The complete transfer experiment for one world in one command.

```bash
python scripts/run_experiment.py --world bridge                       # human data in data/
python scripts/run_experiment.py --world patchy_ice_near --delta-levels 5 10
python scripts/run_experiment.py --world bridge --data-root data_synthetic --quick   # smoke test, ~15 s
python scripts/run_experiment.py --world wumpus                       # original 5x5 world
```

**Pipeline:** loads source demos and trains AIRL (or `--reuse-airl <dir>`); for every delta with target demos, estimates `T_B_hat`/`U_B` and builds, tunes (`--tune-seed`, selection by mean return) and tests (`--test-seed`) these methods on Goal A in World B:

| method | policy |
|---|---|
| `bc` | frequency BC of source demos |
| `airl` | stored AIRL policy `softmax(Q_A / temperature)` |
| `airl_greedy` | `argmax Q_A` |
| `alpha_only` | `softmax(alpha Q_A)`, alpha tuned (ablation without uncertainty) |
| `proposed` | `softmax(alpha Q_A - beta U_B_hat)` |
| `value_shift` | `softmax(alpha Q_A - beta D)`, `D = E_{T_A_hat}[W_A] - E_{T_B_hat}[W_A]` (value lost by the dynamics change; `W_A` = `V_A` with goal = max, hazards = min) |
| `count_penalty` | `softmax(alpha Q_A - beta / sqrt(1 + N_B))` (diagnostic: is it just "was this demonstrated?") |
| `pessimistic_replan` | soft VI under `T_B_hat` with reward `g_A - (beta/alpha) U_B_hat`; pits seen in target demos are terminal |
| `oracle_entropy` | the proposal with the **true** B entropy (privileged) |
| `oracle_replan` | optimal policy for the true World B and true reward (privileged upper reference) |

Each method is described in detail (idea, where every term comes from, pros and cons) in [docs/methods/](docs/methods/README.md).

**Outputs** (`--output`, default `local_results/experiments/<world>/<UTC timestamp>/`): `report.md` (tables + all figures), `comparison.csv` (per delta and method: chosen alpha/beta, success/hazard/timeout rates with 95% CIs, steps to goal, return, differences vs AIRL and BC, policy TV distance from AIRL), `search.csv`, `episodes.csv` (every test episode), `uncertainty.csv` (per state-action target and source counts, estimated and true entropy, value-shift `D`, true slip), `demonstrations.csv`, `world_a_reference.csv`, `deltas/delta_XX/{estimates,policies,rollouts}.npz`, `airl/`, `figures/` (layout, demonstrations, AIRL training and policy, comparison and outcome bars vs delta, and per delta: uncertainty maps, alpha/beta heatmaps, rollout visitation with policy arrows), `inputs/data/` (copy of every demo used, same layout as the data root, with a sha256 `manifest.csv`), `config.json` (args, world spec, git commit, versions) and `log.txt`. Rerun from the folder alone with `--data-root <folder>/inputs/data`.

**Options:** `--methods`, `--alphas`, `--betas`, `--prior`, `--tune-episodes` (1000), `--test-episodes` (4000), `--airl-iterations`, `--max-steps` (60 classic / 100 others), `--no-plots`, `--no-copy-data`, `--quick` (changes defaults only).

**Caveat:** tuning uses rollouts in World B (as in `transfer_policy.py`); oracle rows are references, not competitors.

## `paper_plots.py`

Report figures built from finished `run_experiment.py` folders (no retraining or new rollouts). For each run it writes `<run>/main_plots/`: `1_overview` (World A and B slip maps with demo routes), `2_success_vs_delta` (key methods, 95% CI), and for the lowest and highest delta (or `--levels`) `3_policy_maps_dXX` (AIRL, proposed, count penalty and oracle policies over target-demo visits) plus copies of `figures/rollouts_dXX` and `figures/uncertainty_dXX` as `4_*` and `5_*`. With several runs and `--combined-dir`, it also writes cross-world `1_overview_all_worlds.png` and `2_success_vs_delta_all_worlds.png`.

```bash
python scripts/paper_plots.py local_results/experiments/*/2026-12-13_beta_sweep --combined-dir local_results/main_plots_2026-12-13_beta_sweep
```

## `publish_results.py`

Copies a curated, git-tracked summary of a run from `local_results/experiments/<world>/<run>/` to `results/<run>/<world>/`. The summary contains `config.json` (without the noisy git status), `comparison.csv`, `demo_manifest.csv` and `main_plots/`, plus a generated `README.md` with the world description, command, commit, demo counts per delta, the Goal-A success table and the chosen alpha/beta values. It also writes `results/<run>/README.md` with all worlds' success tables. `--worlds` limits the worlds and `--extra` copies extra files or folders (summary `.md`, combined plots) into the run folder. Run `paper_plots.py` first if you want the plots included.

```bash
python scripts/publish_results.py 2026-12-13_beta_sweep --extra local_results/BETA_SWEEP_2026-12-13.md local_results/main_plots_2026-12-13_beta_sweep
```

## Test scripts

Run all test modules:

```bash
python -m unittest discover -s tests -v
```

- `test_environment.py`: grid sizes, Wumpus consistency, action validity, wall-safe probabilities and KL scaling.
- `test_terminal_reset.py`: terminal trajectory saving, immediate reset, status-only UI and blocked input behavior.
- `test_target_counts.py`: data-root stability and episode count filtering by delta, task and dynamics metadata.
- `test_airl.py`: tabular soft value iteration, discriminator training and expert data parsing.
- `test_visualize_mle.py`: empirical counts, MLE, observation masks and validation of recorded actions.
- `test_run_airl_policy.py`: transfer evaluation goal handling, rollout and greedy-action behavior.
- `test_worlds.py`: scenario transition invariants, B-only structure at every delta, ice entropy being action-specific, shared patchy-ice source data, the vectorised evaluator, and a small end-to-end `run_experiment.py` run.
- `test_transfer_policy.py`: baseline equivalence at `beta = 0`, entropy of unobserved/sparse pairs, the uncertainty penalty, the BC fallback, and steps-to-goal counting.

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
Q_A + Target demonstrations ---> transfer_policy.py ---> entropy-penalized pi_target vs. baseline
worlds.py + all of the above ---> run_experiment.py (+ experiment_plots.py, experiment_report.py) ---> one-command report
```

`transfer_policy.py` combines learned `Q_A` with `T_B_hat` entropy and reuses the rollout evaluator for controlled comparisons.
