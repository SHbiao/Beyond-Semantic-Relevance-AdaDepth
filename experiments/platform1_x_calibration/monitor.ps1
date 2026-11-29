# Continuous real-time monitor (single SSH login, refreshes every 3s, Ctrl+C to exit)
# Usage: powershell -ExecutionPolicy Bypass -File d:\工作文件\学术\Event_Linking\exp_s1_sync\monitor.ps1
param([int]$Interval = 3)
ssh -t admin@10.105.9.155 "wsl.exe -d Ubuntu-24.04 -u userr -- bash /home/userr/work_eval_s1/src/watch_job.sh $Interval"
