"""Buy closed-API embeddings (Arm A, H8) once, under a hard budget, into the normal embedding cache.

    python scripts/embed_api.py --encoder openai-3-large --datasets clinc150 banking77 hwu64 massive_en --dry-run
    python scripts/embed_api.py --encoder openai-3-large --datasets clinc150 --max-usd 2

Encodes exactly what scripts/run_grid.py later reads (every part of each dataset and all three option texts, with
the same cache names), so the confirmatory grid only reads cached vectors. Responses are also cached per request
under cache/api/, so a stopped or re-run job never pays twice. --max-usd defaults to 0 (nothing is bought).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hubopt import apis, data, encoders, runner  # noqa: E402

VARIANTS = ["name", "name_def_short", "name_def_long"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--datasets", nargs="+", default=["clinc150", "banking77", "hwu64", "massive_en"])
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--eval-part", default="test", choices=["test", "dev"],
                    help="dev = bank, dev and dev OOS only (exploratory runs never encode test)")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    spec = encoders.ENCODERS[a.encoder]
    if not spec.get("api"):
        sys.exit(f"{a.encoder} is not an API encoder")
    led = apis.Ledger(a.max_usd, label=f"{a.encoder}", dry_run=a.dry_run)
    encoders.API_LEDGER = led
    try:
        for d in a.datasets:
            ds = data.load(d)
            for v in a.variants:
                runner.embed_dataset({"eval_part": a.eval_part}, a.encoder, ds, v)
                print(f"{a.encoder} {d} {v}: {led.summary()}", flush=True)
    except apis.BudgetExceeded as e:
        print(f"[stop] {e}")
    finally:
        encoders.API_LEDGER = None
    print(led.summary(), f"| all-time API spend ${apis.Ledger.total_all_time():.4f}")


if __name__ == "__main__":
    main()
