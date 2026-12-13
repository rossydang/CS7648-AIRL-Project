# Methods

Every method produces a policy for the **transfer task: reach Goal A in World B** (see [../worlds/README.md](../worlds/README.md)). They differ in what they know about World B and how they use it. All are built and compared by [`run_experiment.py`](../../run_experiment.py).

| method | page | uses World B data? | free parameters | role |
|---|---|---|---|---|
| `bc` | [bc.md](bc.md) | no | none | baseline: imitate source demos |
| `airl` | [airl.md](airl.md) | no | none (α = 1/temperature = 4) | baseline: unmodified AIRL policy |
| `airl_greedy` | [airl_greedy.md](airl_greedy.md) | no | none | baseline: deterministic AIRL |
| `alpha_only` | [alpha_only.md](alpha_only.md) | no | α | ablation: proposal with β = 0 |
| `proposed` | [proposed.md](proposed.md) | `U_B` (entropy of `T̂_B`) | α, β | **the proposal** |
| `value_shift` | [value_shift.md](value_shift.md) | `T̂_B` and `T̂_A` through `V_A` | α, β | proposed alternative penalty |
| `count_penalty` | [count_penalty.md](count_penalty.md) | target visit counts only | α, β | diagnostic: "was it demonstrated?" |
| `pessimistic_replan` | [pessimistic_replan.md](pessimistic_replan.md) | `T̂_B`, `U_B`, hazards seen in demos | α, β | stronger, more expensive alternative |
| `oracle_entropy` | [oracle_entropy.md](oracle_entropy.md) | **true** B entropy | α, β | privileged: best case for the penalty idea |
| `oracle_replan` | [oracle_replan.md](oracle_replan.md) | **true** B dynamics, hazards and reward | none | privileged: upper reference |

## Where every term comes from

| term | meaning | how it is obtained in the experiment |
|---|---|---|
| source demos | trajectories `(s, a, s')` for Goal A in World A | GUI (`T` = SOURCE) → `data/<world>/delta_00/source/` (classic: `data/grid_5x5/delta_XX/source/`; source dynamics do not depend on δ, so all are pooled) |
| target demos | trajectories for **Goal B** in World B at level δ | GUI (`T` = TARGET) → `data/<world>/delta_XX/target/` |
| `g(s,a)` | learned AIRL reward | `train_airl.py` on source demos: tabular discriminator `f = g(s,a) + γh(s') − h(s)`, 150 iterations, seed 42, γ = 0.95. Saved as `reward` in `airl/airl_model.npz` |
| `Q_A(s,a)`, `V_A(s)` | soft values of `g` in World A | soft value iteration of `g` under the **true** World A dynamics, temperature 0.25, γ = 0.95, terminal `V = 0` (`Q`, `V` in `airl_model.npz`) |
| `W_A(s')` | "value of arriving at `s'`" | `V_A`, but goal = max nonterminal `V_A`, A hazards = min nonterminal `V_A` (`arrival_values` in `transfer_policy.py`); needed because AIRL leaves `V_A = 0` on terminals |
| `T̂_B(s'|s,a)` | estimated World B dynamics | counts of `(s,a)→s'` in the target demos plus a Dirichlet(1) pseudo-count on every legal successor (`--prior`), normalised (`target_uncertainty`) |
| `T̂_A(s'|s,a)` | estimated World A dynamics | same estimator applied to the source demos |
| `N_B(s,a)` | target visit count | number of times `(s,a)` appears in the target demos |
| `U_B(s,a)` | estimated transition entropy | `−Σ T̂_B log T̂_B`; unvisited pairs get the maximum `log(#legal successors)` |
| `D(s,a)` | value lost by the dynamics change | `Σ T̂_A W_A − Σ T̂_B W_A` |
| α | inverse temperature on `Q_A` | grid {1, 2, 4, 8, 16, 32, 64} |
| β | penalty weight | grid {0, 0.5, 1, 2, 4, 8, 16, 32} |

## How parameters are selected and results measured

1. Each method with free parameters is run for every grid value on **1000 tuning episodes** (seed 1000) in World B and the value with the highest **mean environment return** (+1 goal A, −1 hazard, −0.01/step) is chosen.
2. The chosen policy (and every parameter-free method) is evaluated on **4000 fresh test episodes** (seed 5000). These are the reported numbers: Goal A success with 95% CI, hazard rate, timeout rate, mean steps to goal (successful episodes only), mean return.

**Caveat:** step 1 uses rollouts in the true World B with the Goal A reward, which a real deployment would not have. Treat tuned numbers as *"best achievable with this penalty"*, not as a deployable result, and note that methods with larger grids get more selection advantage. The fair comparisons are among methods with the same grid: `proposed` vs `value_shift` vs `count_penalty` vs `pessimistic_replan` (56 settings each), and `proposed` vs `alpha_only` (isolates β).
