#!/usr/bin/env bash
set -euo pipefail
WORK=/home/userr/work_eval_s1
PY=/home/userr/envs/Knowledge_Graph_System/bin/python
mkdir -p "$WORK/out"

# Prevent duplicate start
if pgrep -f "$WORK/src/run_queue.py" >/dev/null 2>&1; then
    echo "ALREADY_RUNNING:"
    pgrep -af "$WORK/src/run_queue.py"
    exit 0
fi

# Start detached background worker (auto-resumes existing jsonl if any)
nohup setsid nice -n 10 "$PY" -u "$WORK/src/run_queue.py" \
    --work-dir "$WORK" \
    --model-dir "$WORK/m_cache/m7b" \
    --tasks t1,t2,t3 \
    >> "$WORK/out/queue.log" 2>&1 < /dev/null &
PID=$!
sleep 2
if kill -0 "$PID" 2>/dev/null; then
    echo "STARTED_OK PID=$PID"
else
    echo "START_FAILED"
    tail -n 30 "$WORK/out/queue.log" || true
    exit 1
fi
