# Pull lightweight JSONL results from remote WSL and run local LOSO evaluation
# Usage: powershell -ExecutionPolicy Bypass -File d:\工作文件\学术\Event_Linking\exp_s1_sync\pull_and_eval.ps1
$outDir = "d:\工作文件\学术\Event_Linking\exp_s1_sync\remote_out"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

Write-Host "Pulling lightweight outputs from remote WSL..."
wsl.exe -d Ubuntu-22.04 bash -c 'ssh -T admin@10.105.9.155 "wsl.exe -d Ubuntu-24.04 -u userr -- tar -cf - -C /home/userr/work_eval_s1/out ." | tar -xf - -C /mnt/d/工作文件/学术/Event_Linking/exp_s1_sync/remote_out'

Write-Host "Running local LOSO evaluation..."
python d:\工作文件\学术\Event_Linking\exp_s1_sync\local_eval.py
