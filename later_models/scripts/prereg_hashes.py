"""Print and save the sha256 of every file the pre-registration binds.

    python scripts/prereg_hashes.py  ->  docs/prereg_hashes.json
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import encoders  # noqa: E402

FILES = ["configs/phase1_confirmatory.yaml", "configs/phase3_pool.yaml", "discovery/discovery.yaml",
         "discovery/eval_dev.py", "discovery/seed_candidate.py", "discovery/program.md",
         "hubopt/corrections.py", "hubopt/metrics.py", "hubopt/stats.py", "hubopt/runner.py", "hubopt/data.py",
         *sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "definitions").glob("*.json")),
         *sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "splits").glob("*.json"))]
out = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}
out["encoder_specs"] = hashlib.sha256(json.dumps(encoders.ENCODERS, sort_keys=True).encode()).hexdigest()
(ROOT / "docs" / "prereg_hashes.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{v[:16]}  {k}")
