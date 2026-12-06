"""Copy Modal outputs (Volume `hub-out`) into the local caches, with the same rules as scripts/pull_colab.py:
embeddings are write-once (a local file is never replaced), decision shards follow the newer copy.

    python scripts/pull_modal.py

Downloads emb/, decision/ and jobs/ into cache/_modal_staging/ (gitignored), then merges with pull_colab.py.
Job markers (versions, GPU, dtype, revisions, git commit) stay in cache/_modal_staging/jobs/ for provenance.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The venv's modal.exe: `modal` is usually not on PATH on Windows unless the venv is activated
MODAL = str(next((q for q in [Path(sys.executable).parent / "modal.exe", Path(sys.executable).parent / "modal"]
                  if q.exists()), "modal"))
STAGE = ROOT / "cache" / "_modal_staging"
STAGE.mkdir(parents=True, exist_ok=True)
for sub in ["emb", "decision", "jobs"]:
    r = subprocess.run([MODAL, "volume", "get", "--force", "hub-out", f"/{sub}", str(STAGE)])
    if r.returncode:
        print(f"[warn] nothing pulled for /{sub} (missing on the Volume?)")
subprocess.run([sys.executable, str(ROOT / "scripts" / "pull_colab.py"), str(STAGE), "--move"], check=True)
