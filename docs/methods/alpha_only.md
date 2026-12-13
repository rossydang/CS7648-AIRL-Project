# `alpha_only` — sharpened AIRL (proposal with β = 0)

## How it works

    π(a|s) = softmax_a( α · Q_A(s,a) ),   α ∈ {1, 2, 4, 8, 16, 32, 64}

α = 4 reproduces `airl`; α → ∞ approaches `airl_greedy`. α is selected by mean return on the tuning rollouts.

## Idea

An **ablation**: it is the proposed method with the uncertainty term switched off. Any gain of `proposed` over `airl` is the sum of (i) choosing a better temperature and (ii) the uncertainty penalty; `alpha_only` measures (i) alone, so `proposed − alpha_only` is the honest contribution of β.

## Where the terms come from

- `Q_A`: as in [airl.md](airl.md).
- α: grid search on 1000 tuning episodes in World B (seed 1000) — see the caveat in [README.md](README.md#how-parameters-are-selected-and-results-measured).

## Advantages

- Fixes the main weakness of `airl` (too random) with one scalar.
- Interpolates between stochastic AIRL and greedy AIRL, avoiding greedy loops.

## Disadvantages

- Still no information about World B: sharpening a route that is dangerous in B (icy bridge, new pit) makes it *more* reliably dangerous.
- α tuned on World B rollouts is optimistic.
