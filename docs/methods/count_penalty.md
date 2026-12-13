# `count_penalty` — penalise moves the target demos did not show

## How it works

    π_B(a|s) = softmax_a( α · Q_A(s,a) − β / sqrt(1 + N_B(s,a)) )

`N_B(s,a)` is how often `(s,a)` occurs in the target demos at this δ. Same (α, β) grid and selection as `proposed`.

## Idea

A **diagnostic**. It uses no information about *outcomes* at all — only whether the Goal B demonstrator took the move, with an exploration-bonus-style `1/sqrt(n)` decay. If `proposed` does no better than this, then the entropy penalty is mostly acting as "avoid what the target demonstrator avoided", not as a dynamics signal.

## Where the terms come from

- `N_B`: counts from `data/<world>/delta_XX/target/`.
- `Q_A`, α, β: as in [proposed.md](proposed.md).

## Advantages

- Trivial to compute; robust with very little data.
- Captures a real signal: a careful target demonstrator avoids dangerous moves, so "never demonstrated" correlates with "dangerous" (e.g. the icy bridge, a new pit).

## Disadvantages

- The target demos solve a **different goal**, so most moves on the Goal A route are rarely shown even when they are safe; the penalty pushes towards the Goal B route.
- Ignores what actually happened after the move.
- Penalty depends on how many demos you collected, not on the world.
