# `oracle_replan` — optimal policy for true World B (privileged)

## How it works

Value iteration with the **true** World B dynamics, the true World B hazards and the **true environment reward** for Goal A (+1 goal, −1 hazard, −0.01 per step), γ = 0.99 and a near-zero temperature (1e-3), i.e. essentially the optimal policy.

## Idea

The ceiling: what any transfer method could at best achieve in this World B at this δ. It puts every other number in context (e.g. a 30% success rate is good if the ceiling is 35% and poor if it is 99%).

## Where the terms come from

- Everything comes from the environment definition ([environment.py](../../environment.py), [worlds.py](../../worlds.py)); no demos, no AIRL.

## Advantages

- Exact reference, no parameters.

## Disadvantages

- Privileged; not a competitor.
- Uses the true reward, so the gap to it mixes two things: the cost of not knowing B *and* the imperfection of the learned AIRL reward.

Implementation note: a soft temperature here would add an entropy bonus large enough to make endless wandering better than reaching the goal at γ = 0.99, which is why near-hard value iteration is used.
