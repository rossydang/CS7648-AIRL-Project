# `airl_greedy` — deterministic AIRL policy

## How it works

    π(s) = argmax_a Q_A(s,a)

The limit α → ∞ of `alpha_only`.

## Idea

Removes all of the AIRL policy's sampling noise to separate "the learned values are wrong" from "the policy is too random".

## Where the terms come from

- `Q_A`: same as [airl.md](airl.md). No World B information; no tuning.

## Advantages

- Shows the best that the learned values alone can do without randomness.
- Shortest paths when `Q_A` is good.

## Disadvantages

- Deterministic policies can get stuck in loops when `Q_A` has ties or local errors (two neighbouring cells pointing at each other); with no randomness the loop lasts until timeout.
- Ignores any uncertainty about World B.
