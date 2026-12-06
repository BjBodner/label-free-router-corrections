"""Run an exploratory dev2026_* grid config with the >4B encoders registered and unlabelled dev rows dropped.

    python scripts/run_grid_dev2026.py configs/dev2026_topic.yaml

Same as run_grid.py except: (1) encoders_gpu.install() registers the 8B/14B encoders (their embeddings are cached
from Modal W3); (2) dev rows with no label (-1; one WoS validation row) are removed after the cached embeddings are
read and before scoring, as score_full_dev.py and unsat_pilot_screen.py do. runner.py itself is unchanged.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hubopt import data, encoders_gpu, runner  # noqa: E402

encoders_gpu.install()
_run_cell = runner.run_cell


def run_cell_labelled(cfg, enc, ds, variant, E, out_dir):
    lab = ds.parts["dev"].labels
    keep = lab >= 0
    if keep.all():
        return _run_cell(cfg, enc, ds, variant, E, out_dir)
    d2, E2 = copy.copy(ds), dict(E)
    d2.parts = dict(ds.parts)
    d2.parts["dev"] = data.Part([t for t, k in zip(ds.parts["dev"].texts, keep) if k], lab[keep])
    E2["dev"] = E["dev"][keep]
    print(f"[{ds.name} {enc}] dropped {int((~keep).sum())} unlabelled dev rows", flush=True)
    return _run_cell(cfg, enc, d2, variant, E2, out_dir)


runner.run_cell = run_cell_labelled

if __name__ == "__main__":
    print(runner.run(sys.argv[1]))
