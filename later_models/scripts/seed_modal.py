"""Upload the local caches the Modal jobs can reuse, so finished parts are skipped instead of paid for again.

    python scripts/seed_modal.py            # dry run: what would be uploaded, and how much
    python scripts/seed_modal.py --go       # upload with `modal volume put` (needs `modal setup` done)

Uploads only cache/emb/<encoder>/ for the encoders in modal_app/manifest.py and cache/decision/<model>/ for the open
decision models. Never the API caches, .env or results. Existing files on the Volume are not overwritten.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The venv's modal.exe: `modal` is usually not on PATH on Windows unless the venv is activated
MODAL = str(next((q for q in [Path(sys.executable).parent / "modal.exe", Path(sys.executable).parent / "modal"]
                  if q.exists()), "modal"))
sys.path[:0] = [str(ROOT / "modal_app"), str(ROOT)]
import manifest  # noqa: E402
from hubopt import encoders, encoders_gpu  # noqa: E402

encoders_gpu.install()
J = manifest.jobs()
encs = {j["encoder"] for j in J if j.get("encoder")}          # not the parity encoders: parity uses no cache
dirs = {encoders.ENCODERS[e].get("cache_as", e) for e in encs}
models = {j["model"] for j in J if j.get("model")} | {m for j in J for m in j.get("models", [])}
todo = [(ROOT / "cache" / "emb" / d, f"/emb/{d}") for d in sorted(dirs)] + \
       [(ROOT / "cache" / "decision" / m, f"/decision/{m}") for m in sorted(models)]
todo = [(p, r) for p, r in todo if p.exists()]
size = sum(f.stat().st_size for p, _ in todo for f in p.rglob("*") if f.is_file())
for p, r in todo:
    print(f"{p.relative_to(ROOT)} -> hub-out:{r}  ({sum(1 for f in p.rglob('*') if f.is_file())} files)")
print(f"{len(todo)} folders, {size / 1e6:.0f} MB")
if "--go" not in sys.argv:
    print("[dry run] add --go to upload")
    sys.exit()
subprocess.run([MODAL, "volume", "create", "hub-out"], check=False)   # fails harmlessly if it exists
for p, r in todo:
    subprocess.run([MODAL, "volume", "put", "hub-out", str(p), r], check=False)
