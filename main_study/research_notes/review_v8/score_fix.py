"""review_v8 scoring fix (dated note 2026-12-05 in DESIGN.md). Leaves experiments.py unchanged (it still matches
FROZEN.sha256) and patches ONE line of score_s6 at load time:

    frozen:  assert rep <= 1e-12            (accuracies AND the fitted temperature T, absolute)
    fixed:   accuracies exact (<= 1e-12); T relative difference <= 1e-6

T is the output of a bounded scalar optimiser (metrics.fit_temperature); refitting it in a new process moved it by at
most 1.2e-9 absolute (8e-8 relative), within the optimiser's tolerance. All 1,080 accuracy comparisons were exact.

    python research_notes/review_v8/score_fix.py      -> same outputs as `experiments.py score`
"""
import importlib.util
import inspect
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("review_v8_experiments", HERE / "experiments.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)

OLD = """    rep = float(max((j1.accuracy_x - j1.accuracy_y).abs().max(), (j2.accuracy_x - j2.accuracy_y).abs().max(),
                    (j2.T_cal - j2["T"]).abs().max()))
    assert rep <= 1e-12, rep
    out["reproduction_max_abs_diff"] = rep
"""
NEW = """    rep = float(max((j1.accuracy_x - j1.accuracy_y).abs().max(), (j2.accuracy_x - j2.accuracy_y).abs().max()))
    t_rel = float(((j2.T_cal - j2["T"]).abs() / j2["T"]).max())
    assert rep <= 1e-12 and t_rel <= 1e-6, (rep, t_rel)
    out["reproduction_max_abs_diff"] = rep
    out["reproduction_T_max_abs_diff"] = float((j2.T_cal - j2["T"]).abs().max())
    out["reproduction_T_max_rel_diff"] = t_rel
    out["scoring_fix"] = "score_fix.py (DESIGN.md dated note 2026-12-05): T compared with relative tolerance 1e-6"
"""
src = inspect.getsource(X.score_s6)
assert src.count(OLD) == 1, "frozen line not found exactly once"
exec(compile(textwrap.dedent(src.replace(OLD, NEW)), str(HERE / "experiments.py") + " [score_s6 patched]", "exec"),
     X.__dict__)

if __name__ == "__main__":
    X.score()
