# `airl` — unmodified source AIRL policy

## How it works

    π(a|s) = softmax_a( Q_A(s,a) / τ ),   τ = 0.25   (equivalently α = 4, β = 0)

This is exactly the policy stored by `train_airl.py`, applied in World B without change.

## Idea

AIRL ([Fu et al., 2018](https://arxiv.org/abs/1710.11248)) learns a reward `g(s,a)` from demonstrations rather than a policy. Its claim is that a reward transfers to new dynamics better than a policy does. In our pipeline, though, `Q_A` is still computed under **World A** dynamics, so this baseline measures "AIRL values, no adaptation".

## Where the terms come from

- `g(s,a)`: AIRL discriminator trained on the source demos (150 iterations, seed 42, γ = 0.95, l2 = 0.001); saved in `airl/airl_model.npz` of each run.
- `Q_A`: soft value iteration of `g` under the true World A dynamics at temperature τ = 0.25 (the same τ used during AIRL training).
- No World B information; no tuning.

## Advantages

- Defined in every state (values generalise beyond the demos), unlike BC.
- Encodes *why* the expert acts, so it can recover after a slip pushes it off the demonstrated route.
- It is the reference the proposal modifies, so `proposed − airl` is the headline improvement.

## Disadvantages

- **Too stochastic at τ = 0.25**: the AIRL training temperature is chosen for learning, not acting; the policy wanders, which costs success and steps. This is why plain BC often beats it (see `alpha_only`).
- Reward quality depends on demo count and coverage; with few or narrow demos `g` can be poorly shaped.
- No adaptation to World B.
