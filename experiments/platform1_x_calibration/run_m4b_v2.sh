#!/usr/bin/env bash
set -euo pipefail
WORK=/home/userr/work_eval_s1
PY=/home/userr/envs/Knowledge_Graph_System/bin/python
"$PY" -u "$WORK/src/run_queue_v2.py" --work-dir "$WORK" --model-dir "$WORK/m_cache/m4b" --tag m4b_exp --input-file batch_in.jsonl --tasks direct,sym_nli,layer_sim >> "$WORK/out/queue.log" 2>&1
"$PY" -u "$WORK/src/run_queue_v2.py" --work-dir "$WORK" --model-dir "$WORK/m_cache/m4b" --tag m4b_pil --input-file pilot_batch_in.jsonl --tasks direct,sym_nli,layer_sim >> "$WORK/out/queue.log" 2>&1
