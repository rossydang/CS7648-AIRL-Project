"""Repository locations, independent of the current working directory."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / 'data'
POLICY_ROOT = REPO_ROOT / 'policies'
# Full experiment outputs (gitignored). Curated summaries go to RESULTS_ROOT.
LOCAL_RESULTS_ROOT = REPO_ROOT / 'local_results'
RESULTS_ROOT = REPO_ROOT / 'results'
