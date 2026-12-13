# `bc` — behaviour cloning of the source demos

## How it works

    π(a|s) = N_A(s,a) / Σ_a' N_A(s,a')

`N_A(s,a)` counts how often the source demonstrator chose `a` in `s`. States never visited in the source demos act uniformly over legal actions. World B is ignored entirely; the same policy is evaluated at every δ.

Implementation: `source_bc_policy` in [transfer_policy.py](../../transfer_policy.py).

## Idea

The simplest possible transfer: copy what the expert did. It is the baseline the proposal must beat to justify learning a reward at all.

## Where the terms come from

- `N_A(s,a)`: all source demo files (`data/<world>/delta_00/source/`).
- No parameters, no training, no World B information.

## Advantages

- No modelling assumptions, no hyperparameters, instant to compute.
- On states well covered by demos it reproduces the expert route exactly, which is often the right thing when dynamics barely change (small δ, `patchy_ice_far`).
- Not affected by a badly trained reward: if AIRL training fails, BC can still be strong.

## Disadvantages

- **No generalisation**: unvisited states act uniformly at random. This is fatal when World B starts somewhere else (`shifted_start`) or when slips push the agent off the demonstrated route.
- **No adaptation**: cannot react to World B in any way; follows the source route even onto an icy bridge or into a new pit.
- Copies demonstrator noise and mistakes.
