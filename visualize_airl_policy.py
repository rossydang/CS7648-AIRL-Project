
import numpy as np
import matplotlib.pyplot as plt

model = np.load(
    "policies/grid_5x5/airl_source/airl_model.npz"
)

Q = model["Q"]
policy = model["policy"]

N = 5
arrows = ["↑", "→", "↓", "←"]

fig, ax = plt.subplots(figsize=(7, 7))

# Probability of the most likely action in each state
confidence = policy.max(axis=1).reshape(N, N)

ax.imshow(confidence, cmap="Blues", vmin=0, vmax=1)

for s in range(N * N):
    row, col = divmod(s, N)

    if policy[s].sum() == 0:
        label = "T"  # Terminal state
    else:
        a = np.argmax(policy[s])
        label = arrows[a]

    ax.text(
        col, row, label,
        ha="center", va="center",
        fontsize=25,
        color="black"
    )

ax.set_xticks(range(N))
ax.set_yticks(range(N))
ax.set_title("Learned AIRL Source Policy")
ax.grid(False)

plt.tight_layout()
plt.show()
