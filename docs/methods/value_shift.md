# `value_shift` — penalise the value lost by the dynamics change

## How it works

    π_B(a|s) = softmax_a( α · Q_A(s,a) − β · D(s,a) )
    D(s,a)   = Σ_s' T̂_A(s'|s,a) W_A(s')  −  Σ_s' T̂_B(s'|s,a) W_A(s')

`D` is the expected drop in source value caused by executing `a` under World B instead of World A dynamics. It is **signed**: positive if B sends the move somewhere worse, negative if somewhere better (then the move is encouraged). Same (α, β) grid and selection as `proposed`.

Implementation: `arrival_values` and `value_shift` in [transfer_policy.py](../../transfer_policy.py); `D` is saved per δ in `deltas/delta_XX/estimates.npz` and as `D_value_shift` in `uncertainty.csv`.

## Idea

The question that matters is not *"is this move random in B?"* but *"does this move end up somewhere worse in B than the source policy assumed?"*. `Q_A(s,a) = g(s,a) + γ Σ T_A V_A`, so replacing `T_A` by `T̂_B` in that one-step lookahead gives

    Q_A(s,a) − γ · D(s,a)  ≈  g(s,a) + γ Σ T̂_B(s'|s,a) V_A(s')

i.e. `β = α·γ` is a one-step re-plan of the source values under the estimated target dynamics; other β values trade between trusting `Q_A` and trusting the lookahead. It fixes two problems of entropy:

- **danger, not spread**: a deterministic move into a pit has `D > 0`; harmless noise between equally good cells has `D ≈ 0`;
- **relative to A**: noise World A already had appears in both terms and cancels.

## Where the terms come from

- `W_A`: `V_A` from the AIRL model (soft values under World A, terminal `V = 0`), with terminal values replaced:
  - Goal A → maximum nonterminal `V_A`;
  - World A hazards → minimum nonterminal `V_A`.

  This is required: AIRL's reward is `g(s,a)`, so it stores the goal/hazard signal in the reward of the *entering move*, and raw `V_A` is 0 on both goal and Wumpus (in the 5×5 model the goal has `V = 0` while its neighbours have 0.42 and 0.70). Without this fix `D` would call slipping into the goal "bad" and into the Wumpus "neutral".
- `T̂_A`: Dirichlet(1)-smoothed counts from the **source demos** (all source files; source dynamics do not depend on δ). The *estimate* is used rather than the true A dynamics so that pairs unseen in both A and B demos get the same uniform estimate and cancel (`D = 0`) instead of reading as a shift.
- `T̂_B`: same estimator as in [proposed.md](proposed.md) on the target demos at this δ.
- α, β: grid search on World B rollouts (optimistic; see [README.md](README.md#how-parameters-are-selected-and-results-measured)).

## Advantages

- Measures the quantity that actually matters for Goal A: expected loss of value.
- Cancels noise that already existed in World A.
- As cheap as `proposed` (two matrix–vector products), no retraining.
- Principled reference point (β = αγ is a one-step lookahead).

## Disadvantages

- **Only knows World A's values.** A cell that became a pit only in B (`new_hazard`) still has a high `W_A`; slipping into it looks fine.
- Depends on the quality of `V_A`, and on the terminal-value convention above (a heuristic choice, not learned).
- Uses `T̂_A` as well as `T̂_B`: estimation noise in either shows up in `D`. A pair seen in A but not in B gets a uniform `T̂_B`, which usually reads as a loss (pessimism about unobserved moves).
- One step only; a sequence of individually-small losses is not seen.
- Signed: moves that B happens to make *better* are actively encouraged, which can amplify estimation noise.
