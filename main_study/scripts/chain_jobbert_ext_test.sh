#!/bin/bash
# Sequential, memory-tolerant chain (shared machine): finish JobBERT cells, then the kNN-smoothing/proto test.
cd /c/Users/user/OneDrive/Papers/hubness
PY=/c/Users/user/.venvs/hubness/Scripts/python.exe
while tasklist //FI "PID eq 45140" | grep -q python; do sleep 60; done   # let the running modernbert cell finish
for e in bge-small bge-large e5-large gte-large modernbert; do
  for ds in jobbert_esco jobbert_esco_bal; do
    for t in 1 2 3 4 5 6 7 8; do
      [ -f results/ext_datasets/parts/$ds/$e/rows.csv ] && break
      $PY scripts/ext_datasets.py run $ds $e >> results/ext_jobbert.log 2>&1 && break
      echo "RETRY2 $ds $e $t" >> results/ext_jobbert.log; sleep 300
    done
  done
done
echo JOBBERT_DONE >> results/ext_jobbert.log
$PY scripts/ext_score.py >> results/ext_jobbert.log 2>&1
for e in bge-small bge-large e5-large gte-large modernbert openai-large openai-small gemini; do
  for t in 1 2 3 4 5 6; do
    $PY scripts/ext_test.py run $e >> results/ext_test.log 2>&1 && break
    echo "RETRY $e $t" >> results/ext_test.log; sleep 300
  done
done
$PY scripts/ext_test.py summary >> results/ext_test.log 2>&1
echo EXT_TEST_DONE >> results/ext_test.log
