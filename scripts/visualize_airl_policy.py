
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from airl_transfer.paths import REPO_ROOT
from airl_transfer.worlds import CLASSIC, WORLD_NAMES, airl_model_dir, default_grid_size

parser = argparse.ArgumentParser(description="Plot the greedy action of a trained AIRL source policy")
parser.add_argument("--world", default=CLASSIC, choices=WORLD_NAMES)
parser.add_argument("--grid-size", type=int, default=None, help="Classic world only (default 5)")
parser.add_argument("--model", type=Path, default=None, help="Default: the model train_airl.py writes for this world")
args = parser.parse_args()
size = default_grid_size(args.world, args.grid_size)
model = np.load(args.model or airl_model_dir(REPO_ROOT, args.world, size) / "airl_model.npz")

Q = model["Q"]
policy = model["policy"]

N = int(round(np.sqrt(policy.shape[0])))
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
