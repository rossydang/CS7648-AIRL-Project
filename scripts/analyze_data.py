
import numpy as np
from airl_transfer.collect import load_trajectories, mle_transition_model
from airl_transfer.environment import GridWorld

GRID_SIZE = 5
DELTA_LEVEL = 5  # Example: delta = 0.5

# Source demonstrations
D_A = load_trajectories(
    grid_size=GRID_SIZE,
    task="source"
)

# Target demonstrations
D_B = load_trajectories(
    grid_size=GRID_SIZE,
    task="target",
    delta_level=DELTA_LEVEL
)

for name, episodes in [("Source", D_A), ("Target", D_B)]:
    transitions = sum(len(ep) for ep in episodes)

    successes = sum(
        bool(ep) and ep[-1][4] and ep[-1][3] > 0
        for ep in episodes
    )

    print(f"\n{name}")
    print("Episodes:", len(episodes))
    print("Transitions:", transitions)
    print("Successful episodes:", successes)

# Estimate target dynamics from demonstrations
T_hat, observed = mle_transition_model(
    D_B,
    n_states=25
)

# Check which valid state-action pairs were visited
world = GridWorld(
    size=5,
    task="target",
    delta_level=DELTA_LEVEL
)

valid = world.action_mask()

coverage = np.sum(observed & valid)
total = np.sum(valid)

print("\nTarget dynamics coverage:")
print(f"{coverage} / {total} valid state-action pairs")
print(f"Coverage: {100 * coverage / total:.1f}%")
