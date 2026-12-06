"""Freeze the discovery winner by the pre-declared rule and draft the H10 amendment.

    python discovery/freeze.py discovery/runs/<run-dir>

Rule (fixed in discovery.yaml before the run): the final champion, i.e. the last
candidate that beat every earlier champion under the two-seed-set noise gate.
The frozen file becomes the correction `frozen_h10` in the confirmatory runner and is run
ONCE on the held-out datasets and encoders. Report it separately from H1-H9, null or not.
"""
import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

run = Path(sys.argv[1])
summary = json.loads((run / "summary.json").read_text())
attempts = [json.loads(line) for line in (run / "attempts.jsonl").open(encoding="utf-8")]
evaluated = [a for a in attempts if a.get("status") == "ok"]
champ = summary["champion"]
src = (run / "candidates" / f"{champ}.py").read_text(encoding="utf-8")
sha = hashlib.sha256(src.encode()).hexdigest()
frozen = HERE / "frozen"
frozen.mkdir(exist_ok=True)
shutil.copy(run / "candidates" / f"{champ}.py", frozen / f"h10_{sha[:12]}.py")
cfg_sha = hashlib.sha256((run / "discovery.yaml").read_bytes()).hexdigest()
note = f"""# Amendment: hypothesis H10 (discovered, then confirmed)

Date: {dt.date.today().isoformat()}
Discovery run: `{run.name}`, config sha256 `{cfg_sha}`
Candidates generated: {len([a for a in attempts if a['id'].startswith('c')])}, of which evaluated OK: {len(evaluated)}
Winner: `{champ}`, dev fitness {summary['champion_fitness']:.4f}; frozen as `discovery/frozen/h10_{sha[:12]}.py` (sha256 `{sha}`)
LLM spend: ${summary['spent_usd']}

**H10.** The frozen scoring function improves accuracy at max K over the best pre-registered
correction (from H1-H9) on the held-out datasets and encoders that discovery never saw.
Test: McNemar per held-out cell, Holm across held-out cells only, one run, no re-tuning.
A null result is reported.

Benjy reviews and dates this file, and commits it before the held-out run.
"""
(ROOT / "docs" / f"amendment_H10_{sha[:12]}.md").write_text(note, encoding="utf-8")
print(note)
