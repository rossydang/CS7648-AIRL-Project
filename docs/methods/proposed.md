# `proposed` — entropy-penalised transfer (the project proposal)

## How it works

    π_B(a|s) = softmax_a( α · Q_A(s,a) − β · U_B(s,a) )
    U_B(s,a) = − Σ_s' T̂_B(s'|s,a) log T̂_B(s'|s,a)

(α, β) are chosen from {1,…,64} × {0,…,32} by mean return on tuning rollouts. β = 0 gives `alpha_only`; α = 4, β = 0 gives `airl`.

Implementation: `target_uncertainty` and `transfer_policy` in [transfer_policy.py](../../transfer_policy.py).

## Idea

We cannot demonstrate Goal A in World B, but we *can* observe World B through demos of another goal. Those demos reveal how actions behave in B. Where an action's outcome is unpredictable, executing the source plan is risky, so the policy should prefer actions whose outcomes are predictable — a cheap, reward-free way to adapt a source policy without retraining.

## Where the terms come from

- `Q_A`: soft AIRL values from World A (see [airl.md](airl.md)).
- `T̂_B`: transition counts from the **target demos at this δ** (`data/<world>/delta_XX/target/`) plus a Dirichlet(1) pseudo-count on each legal successor, normalised.
- `U_B`: entropy of `T̂_B`; pairs never seen in the target demos get the maximum entropy `log(#legal successors)`.
- α, β: grid search on World B rollouts (optimistic; see [README.md](README.md#how-parameters-are-selected-and-results-measured)).

## Advantages

- Cheap: one counting pass over the target demos and one softmax, no retraining, no reward for Goal B needed.
- Penalty is action-specific, so it can steer away from a single risky move (e.g. stepping onto ice).
- Degrades gracefully: β = 0 recovers the source policy.

## Disadvantages

- **Entropy is not danger.** It measures how spread out outcomes are, not where they lead. A move that *always* ends in a pit has zero entropy; harmless noise is penalised (`patchy_ice_far`).
- **Absolute, not relative.** It penalises noise that World A already had and `Q_A` already accounts for; with uniformly higher noise (`shifted_start`) it acts like a temperature.
- **Mixes "random" with "unknown".** With few target demos, about half of all moves are never observed and receive maximum entropy, so the penalty mostly says "the Goal B demonstrator never did this" (≈ `count_penalty`). Small-sample entropy is also biased.
- One step only: an action into a state from which every move is dangerous looks safe.
- Selection bias: target demos cover the Goal B route, not the Goal A route where the penalty matters.

See [value_shift.md](value_shift.md) for a penalty designed to fix the first two points.
