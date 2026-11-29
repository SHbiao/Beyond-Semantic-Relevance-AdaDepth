#!/usr/bin/env bash
WORK=/home/userr/work_eval_s1
echo "=== PROCESS ==="
pgrep -af "$WORK/src/run_queue.py" || echo "(not running)"
echo "=== STATUS ==="
cat "$WORK/out/status.json" 2>/dev/null || echo "(no status.json yet)"
echo ""
echo "=== LINE COUNTS ==="
wc -l "$WORK/out/"*.jsonl 2>/dev/null || echo "(no jsonl yet)"
echo "=== GPU ==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
echo "=== LOG TAIL ==="
tail -n 10 "$WORK/out/queue.log" 2>/dev/null || echo "(no log yet)"
