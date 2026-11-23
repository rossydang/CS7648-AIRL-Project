# AIRL Wumpus — wall-safe KL-calibrated dynamics

Run with Python 3.10+:

```bash
python -m pip install -r requirements.txt
python gui.py
```

## Controls

- **G** (menu): cycle grid sizes 3×3, 5×5, 7×7, 9×9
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
python -m unittest discover -v
```

The test suite checks all four grid sizes, source and target constraints, boundary actions, probability normalization, KL interpolation at every delta level, dataset/policy saving, and automatic terminal reset. A graphical Pygame rendering test is not included.
