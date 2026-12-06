"""Copy Colab outputs (synced by Google Drive for desktop) into the local caches. Never overwrites a newer local file.

    python scripts/pull_colab.py [G:/My Drive/hubness_colab/out] [--move]

--move (used by pull_modal.py for its own staging folder): move files instead of copying them, so a pull needs no
second copy on disk. Same rules; a file that is not taken stays in the source folder.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
MOVE = "--move" in sys.argv
SRC = Path(ARGS[0]) if ARGS else Path("G:/My Drive/hubness_colab/out")
n = 0
for sub, dst in [("emb", ROOT / "cache" / "emb"), ("decision", ROOT / "cache" / "decision")]:
    # provenance .json before its .npy, so a reader that sees the .npy also has the .json
    for f in sorted((SRC / sub).rglob("*"), key=lambda f: (f.suffix != ".json", str(f))):
        if f.is_file() and not f.name.endswith(".part"):
            t = dst / f.relative_to(SRC / sub)
            # embeddings are write-once (never replace vectors a local run already used); decision shards are
            # rewritten at every checkpoint, so those follow the newer Drive copy
            if not t.exists() or (sub == "decision" and t.stat().st_mtime < f.stat().st_mtime):
                t.parent.mkdir(parents=True, exist_ok=True)
                if MOVE:                                 # same drive: a rename, atomic and no extra space
                    os.replace(f, t)
                else:
                    tmp = t.with_name(t.name + ".part")  # atomic: a running grid never sees a half-copied file
                    shutil.copy2(f, tmp)
                    os.replace(tmp, t)
                n += 1
print(f"{'moved' if MOVE else 'copied'} {n} files from {SRC}")
