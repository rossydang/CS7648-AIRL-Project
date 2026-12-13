# `oracle_entropy` — proposal with the true World B entropy (privileged)

## How it works

    π_B(a|s) = softmax_a( α · Q_A(s,a) − β · H_B(s,a) )
    H_B(s,a) = − Σ_s' T_B(s'|s,a) log T_B(s'|s,a)   (true dynamics)

Same (α, β) grid and selection as `proposed`.

## Idea

Removes all estimation error from the proposal. It answers: *"if we knew World B's entropy perfectly, how much would the entropy-penalty idea help?"*

- `oracle_entropy` ≈ `proposed` → estimation is fine; the idea itself is the limit.
- `oracle_entropy` ≫ `proposed` → more / better target demos would help.
- `oracle_entropy` ≈ `alpha_only` → entropy is the wrong signal in this world, regardless of data.

## Where the terms come from

- `T_B`: the environment's true transition tensor at this δ — **not available to a real agent**.
- `Q_A`, α, β: as in [proposed.md](proposed.md).

## Advantages

- Clean upper bound for the entropy idea specifically.

## Disadvantages

- Privileged; not a competitor. Inherits every conceptual weakness of entropy as a danger signal (see [proposed.md](proposed.md)).
