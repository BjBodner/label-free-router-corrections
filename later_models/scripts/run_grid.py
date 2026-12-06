"""Run one grid config: python scripts/run_grid.py configs/<name>.yaml"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hubopt.runner import run  # noqa: E402

if __name__ == "__main__":
    print(run(sys.argv[1]))
