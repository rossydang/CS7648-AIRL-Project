# `pessimistic_replan` — re-plan the AIRL reward under estimated World B

## How it works

Soft value iteration in the estimated World B:

    dynamics:   T̂_B
    reward:     g(s,a) − (β/α) · U_B(s,a)
    terminals:  World A terminals + hazards observed in the target demos
    γ = 0.95 (AIRL γ),  temperature = 1/α

The resulting soft-optimal policy is used. β = 0 means "plain re-planning of the learned reward under `T̂_B`". Same (α, β) grid and selection as `proposed`.

## Idea

Instead of patching `Q_A` with a one-step penalty, recompute the values entirely under what we know about World B. This propagates risk over many steps (an action leading into a dangerous region is penalised even if it is itself safe). The `U_B` term keeps the planner from exploiting optimistic estimates in poorly observed areas.

## Where the terms come from

- `g(s,a)`: the AIRL reward from the source demos (not `Q_A`).
- `T̂_B`, `U_B`: as in [proposed.md](proposed.md).
- Observed hazards: cells where a target demo ended on a terminal other than Goal B (`observed_hazards` in `run_experiment.py`). This is the only way the method can learn about B-only pits.
- α, β: grid search on World B rollouts (optimistic).

## Advantages

- Multi-step: sees dangers several moves ahead and finds genuinely new routes (e.g. the detour in `bridge`).
- Uses where slips lead, not just how random they are.
- Can incorporate hazards seen only in World B.

## Disadvantages

- Requires a full planning solve per (α, β, δ) — more expensive, and needs a model of the whole MDP (fine in tabular worlds, hard in large ones).
- Trusts `T̂_B` far from the data: with the uniform prior, unobserved moves look like random walks, which can be wrong in either direction.
- AIRL rewards `g(s,a)` are tied to A dynamics (not fully disentangled), so re-planning them under B can produce odd values.
