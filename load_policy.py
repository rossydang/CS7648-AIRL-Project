import numpy as np

model = np.load(
    "policies/grid_5x5/airl_source/airl_model.npz"
)

reward = model["reward"]
Q_A = model["Q"]
pi_A = model["policy"]

print("Reward shape:", reward.shape)  # (25, 4)
print("Q shape:", Q_A.shape)           # (25, 4)
print("Policy shape:", pi_A.shape)     # (25, 4)