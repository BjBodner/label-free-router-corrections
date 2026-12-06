#!/bin/bash
# Sequential, detached run of credibility analyses E2-E4 (research_notes/credibility/DESIGN.md). Retries on OOM.
cd /c/Users/user/OneDrive/Papers/hubness/research_notes/credibility
PY=/c/Users/user/.venvs/hubness/Scripts/python.exe
LOG=/c/Users/user/OneDrive/Papers/hubness/results/credibility.log
OUT=/c/Users/user/OneDrive/Papers/hubness/results/credibility
try() {  # $1 = output file, rest = command
  out=$1; shift
  for i in 1 2 3 4 5 6; do
    [ -f "$out" ] && return 0
    "$PY" "$@" >> "$LOG" 2>&1 && return 0
    echo "RETRY $* $i" >> "$LOG"; sleep 300
  done
  echo "FAILED $*" >> "$LOG"
}
for d in clinc150 banking77 hwu64 massive_en; do try "$OUT/e2/$d.csv" e2_matched_bank.py run $d; done
"$PY" e2_matched_bank.py score >> "$LOG" 2>&1; echo E2_DONE >> "$LOG"
for d in clinc150 banking77; do try "$OUT/e3/$d.csv" e3_zipf.py run $d; done
"$PY" e3_zipf.py score >> "$LOG" 2>&1; echo E3_DONE >> "$LOG"
for e in bge-small bge-large e5-large gte-large modernbert; do try "$OUT/e4/$e.csv" e4_jobbert.py run $e; done
"$PY" e4_jobbert.py score >> "$LOG" 2>&1; echo E4_DONE >> "$LOG"
echo ALL_DONE >> "$LOG"
