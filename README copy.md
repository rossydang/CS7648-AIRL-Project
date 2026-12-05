# AIRL Policy Transfer in Stochastic Wumpus Grid Worlds

This repository is an experimental **tabular Adversarial Inverse Reinforcement Learning (AIRL)** pipeline for transferring a policy learned in a **Source World A** to a **Target World B** whose transition dynamics differ. Human demonstrations are collected for *different goals*: Goal A in Source World A and Goal B in Target World B. During transfer evaluation, the source policy is still evaluated on **Goal A**, but under target dynamics.

The project includes an interactive Pygame demonstration collector, stochastic grid-world simulator, behavior-cloning baseline, tabular AIRL trainer, maximum-likelihood transition estimator (MLE), diagnostic visualizations, and a cross-world policy rollout evaluator.

> **Project scope:** The current implementation supports source AIRL training and source-policy evaluation in both worlds. It does **not yet** implement the proposed target entropy-penalized transfer policy. See [Script reference](docs/SCRIPT_REFERENCE.md) for the exact role and limitations of each program.

## Installation

Requires Python 3.10+.

```bash
python -m pip install -r requirements.txt
```

Run commands from the project directory. Demonstration data is stored in the `data/` directory adjacent to `collect.py`.

## Quick start

```bash
# 1. Collect human source and target demonstrations
python gui.py

# 2. Check saved episodes at every delta level
python analyze_data.py --grid-size 5

# 3. Train a Source World AIRL policy
python train_airl.py --grid-size 5 --iterations 150

# 4. Fit and visualize the Target World MLE dynamics at delta = 0.5
python visualize_mle.py --grid-size 5 --delta-level 5 --show

# 5. Evaluate the unchanged learned Source policy under A and B dynamics
python run_airl_policy.py --grid-size 5 --delta-level 5 --episodes 200

# 6. Optional: sweep all 11 Target World dynamics levels
python run_airl_policy.py --grid-size 5 --all-deltas --episodes 500

# 7. Run tests
python -m unittest discover -v
```

For detailed commands, outputs and module APIs, read **[docs/SCRIPT_REFERENCE.md](docs/SCRIPT_REFERENCE.md)**.

## Project files

| Script | Role |
|---|---|
| [`environment.py`](docs/SCRIPT_REFERENCE.md#environmentpy) | Grid-world state representation, wall-safe stochastic transitions, rewards, and KL-calibrated dynamics shift |
| [`gui.py`](docs/SCRIPT_REFERENCE.md#guipy) | Interactive source/target demonstration collection in Pygame |
| [`collect.py`](docs/SCRIPT_REFERENCE.md#collectpy) | Save/load episode JSON and estimate empirical transition frequencies |
| [`policy.py`](docs/SCRIPT_REFERENCE.md#policypy) | Train a frequency-based behavior cloning baseline |
| [`analyze_data.py`](docs/SCRIPT_REFERENCE.md#analyze_datapy) | Audit demonstration counts, task/delta distribution and incompatible files |
| [`train_airl.py`](docs/SCRIPT_REFERENCE.md#train_airlpy) | Train a tabular source AIRL reward and policy |
| [`visualize_mle.py`](docs/SCRIPT_REFERENCE.md#visualize_mlepy) | Fit, export and visualize Target World MLE dynamics |
| [`run_airl_policy.py`](docs/SCRIPT_REFERENCE.md#run_airl_policypy) | Evaluate the trained Source AIRL policy in A and B, optionally animate rollouts |
| `test_*.py` | Automated validation of simulator, data, training, plots and rollout behavior |

## Environment and experiment design

- **Grid sizes:** 3×3, 5×5, 7×7 and 9×9.
- **State IDs:** `s = row * grid_size + col` (zero-based).
- **Actions:** `0=UP`, `1=RIGHT`, `2=DOWN`, `3=LEFT`.
- **Fixed Wumpus:** Center of each grid, identical in both worlds; entering its cell ends an episode with negative reward.
- **Source task:** Reach Goal A (top-right).
- **Target demonstration task:** Reach Goal B (top-left).
- **Start position:** Bottom-left.
- **Wall actions:** Commands that intend to move out of bounds are invalid, not sampled or logged. Probabilities of actual movement into walls are zero.
- **Source dynamics:** Random valid-direction distributions, with intended direction probability at least 50%; a specified dynamics seed makes these reproducible. The target endpoint is a distinct valid distribution.
- **Target shift:** `delta_level` ranges from 0 to 10; `delta = delta_level/10`. Intermediate target probabilities are calibrated so `D_KL(T_A || T_B^delta) = delta * D_KL(T_A || T_B^1)` on valid state–action pairs. KL uses natural logarithms (nats). In the current simulator, full-shift KL is constrained to a configurable range.
- **Terminal episodes:** The goal or Wumpus ends a demonstration and the GUI resets the agent immediately to the starting position; the reset itself is not added to the trajectory.

**Important:** `transition_tensor()` contains zero rows for invalid actions, not valid stochastic distributions. Use `action_mask()` when optimizing or evaluating a policy.

## Data layout

```text
data/
└── grid_5x5/
    ├── delta_00/
    │   ├── source/
    │   │   └── episode_<timestamp>.json
    │   └── target/
    │       └── episode_<timestamp>.json
    └── delta_05/
        └── target/
            └── episode_<timestamp>.json

policies/
└── grid_5x5/
    ├── delta_all/
    │   └── source_bc_policy.json
    └── airl_source/
        ├── airl_model.npz
        ├── airl_policy.json
        └── training_history.csv

mle_results/
└── grid_5x5/
    └── delta_05/
        ├── target_mle.npz
        ├── state_action_coverage.csv
        └── mle_visualization_state_*.png

rollout_results/
├── rollout_summary.csv
├── episode_results.csv
└── sample_trajectories.json
```

Each episode JSON stores tuples as arrays of `[state, action, next_state, reward, done]`, along with task, grid size, delta, dynamics version and seed, and completion information. A *completed* episode can mean **Goal reached or Wumpus hit**, not necessarily a success.

Datasets are filtered by dynamics version and seed by default. Keep your `data/` directory when updating project scripts, and do not combine demonstrations from different dynamics setups without explicitly accounting for the mismatch.

## Research workflow and limitations

1. Collect Goal A demonstrations in World A; optionally compute a behavior-cloning baseline with **P** in the GUI.
2. Learn source reward `g(s,a)` and Source policy `pi_A` using tabular AIRL.
3. Collect Goal B demonstrations in World B for each desired delta level; fit `T_B_hat` using MLE.
4. Inspect Target state-action coverage and estimation error (optionally compare against the simulator's true dynamics for **evaluation only**).
5. Run the **same** source policy in Worlds A and B with Goal A as the evaluation objective; this is the unmodified AIRL transfer baseline.
6. **Future work:** Construct a target policy using source Q-values and Target transition uncertainty, then compare against that baseline.

The entropy of an estimated transition distribution measures observed transition randomness, **not** lack of samples. Unobserved rows in the MLE tensor are zeros and require an explicit strategy before use in a transfer policy. Likewise, learned AIRL rewards are not guaranteed to equal ground-truth simulator rewards.

## Testing

```bash
python -m unittest discover -v
```

Tests cover wall-validity and probability constraints, KL scaling, episode persistence, automatic reset, data counts, AIRL module behavior, MLE estimation, visualization computation, and policy rollout behavior. Graphical interaction is best checked manually in a desktop Pygame session.
