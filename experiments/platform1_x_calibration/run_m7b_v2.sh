#!/usr/bin/env bash
set -euo pipefail
WORK=/home/userr/work_eval_s1
PY=/home/userr/envs/Knowledge_Graph_System/bin/python
"$PY" -u "$WORK/src/run_queue_v2.py" --work-dir "$WORK" --model-dir "$WORK/m_cache/m7b" --tag m7b_exp --input-file batch_in.jsonl --tasks sym_nli,layer_sim
"$PY" -u "$WORK/src/run_queue_v2.py" --work-dir "$WORK" --model-dir "$WORK/m_cache/m7b" --tag m7b_pil --input-file pilot_batch_in.jsonl --tasks direct,sym_nli,layer_sim
