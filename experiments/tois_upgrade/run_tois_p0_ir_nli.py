"""TOIS P0-1 Remote GPU Runner: 5 Modern IR & NLI Baselines ONLY (~2-4 min total, zero large LLM transfer).
Models:
  1. MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (SOTA NLI)
  2. facebook/bart-large-mnli (Classic NLI)
  3. BAAI/bge-large-en-v1.5 (Modern Dense Bi-Encoder)
  4. cross-encoder/ms-marco-MiniLM-L-6-v2 (Classic Neural Reranker)
  5. BAAI/bge-reranker-large (Modern SOTA Cross-Encoder Reranker)
Datasets (strictly neutral IDs, zero Gold labels):
  x_exp_299, x_pil_35, x_cal_96, hn_all_222 (CP1-150 + Reserve-72 pre-Gold!), hn_cal_42.
Cleans remote m_cache/ immediately in finally.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HOST = os.environ.get("REMOTE_GPU_HOST", "user@remote-gpu-host")
REMOTE_WORK = "/home/userr/work_eval_s2"
REMOTE_PY = "/home/userr/envs/Knowledge_Graph_System/bin/python"

X_SYNC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync")
HN_FREEZE = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\pre_gold_predictions_frozen")
WORKER_SRC = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\tkde_upgrade\worker_nli_ret_baselines.py")
TOIS_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\tois_upgrade")
LOCAL_OUT = TOIS_DIR / "remote_out"
LOCAL_OUT.mkdir(parents=True, exist_ok=True)


def make_ssh_env(pw: str) -> tuple[dict[str, str], Path]:
    fd, ap_path = tempfile.mkstemp(prefix="ap_", suffix=".cmd")
    os.close(fd)
    p = Path(ap_path)
    p.write_text(f"@echo off\necho {pw}\n", encoding="ascii")
    env = os.environ.copy()
    env["SSH_ASKPASS"] = str(p)
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["DISPLAY"] = "none"
    return env, p


def ssh_cmd(env: dict[str, str], remote_cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["ssh", "-n", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=60", HOST, remote_cmd]
    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"SSH failed ({res.returncode}): {remote_cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res


def upload_files_via_tar(env: dict[str, str], file_pairs: list[tuple[Path, str]], remote_dest_dir: str) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for local_p, arcname in file_pairs:
            data = local_p.read_bytes()
            if arcname.endswith((".py", ".sh", ".jsonl")):
                data = data.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mode = 0o755 if arcname.endswith(".sh") else 0o644
            tf.addfile(info, io.BytesIO(data))
    ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- mkdir -p {remote_dest_dir}")
    cmd = ["ssh", "-T", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=15",
           HOST, f"wsl.exe -d Ubuntu-24.04 -u userr -- tar xf - -C {remote_dest_dir}"]
    res = subprocess.run(cmd, input=buf.getvalue(), env=env, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Tar upload failed: {res.stderr.decode('utf-8','replace')}")


def pull_files(env: dict[str, str], filenames: list[str]) -> None:
    for fn in filenames:
        cmd = ["ssh", "-n", "-o", "StrictHostKeyChecking=no",
               HOST, f"wsl.exe -d Ubuntu-24.04 -u userr -- cat {REMOTE_WORK}/out/{fn}"]
        res = subprocess.run(cmd, env=env, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"Pull failed for {fn}: {res.stderr.decode('utf-8','replace')}")
        (LOCAL_OUT / fn).write_bytes(res.stdout)
        print(f"[pull] {fn}: {len(res.stdout.splitlines())} lines", flush=True)


def main() -> None:
    pw = os.environ.get("REMOTE_SSH_PW", "")
    if not pw:
        print("Set REMOTE_SSH_PW env var.", file=sys.stderr)
        sys.exit(1)

    env, ap_path = make_ssh_env(pw)
    try:
        upload_files_via_tar(env, [
            (WORKER_SRC, "worker_nli_ret_baselines.py"),
            (X_SYNC / "batch_in.jsonl", "in/x_exp_299.jsonl"),
            (X_SYNC / "pilot_batch_in.jsonl", "in/x_pil_35.jsonl"),
            (X_SYNC / "cal_null_in.jsonl", "in/x_cal_96.jsonl"),
            (HN_FREEZE / "hns_child_cands.jsonl", "in/hn_all_222.jsonl"),
            (HN_FREEZE / "hns_null_cal.jsonl", "in/hn_cal_42.jsonl"),
        ], REMOTE_WORK)
        print("[upload] Updated worker & neutral datasets.", flush=True)

        dtags = ["x_exp", "x_pil", "x_cal", "hn_all", "hn_cal"]
        for mtag in ["nli_deberta", "nli_bart", "bi_bge_large", "ce_minilm", "ce_bge_large"]:
            need_files = [f"{mtag}_{dt}.jsonl" for dt in dtags]
            if all((LOCAL_OUT / fn).exists() for fn in need_files):
                print(f"[skip-local] {mtag} already pulled locally.", flush=True)
                continue
            # Check if already present on remote from previous run
            chk = ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- test -f {REMOTE_WORK}/out/{mtag}_hn_cal.jsonl", check=False)
            if chk.returncode != 0:
                sh_one = (
                    f"#!/usr/bin/env bash\nset -euo pipefail\n"
                    f"unset HF_ENDPOINT || true\n"
                    f"{REMOTE_PY} -u {REMOTE_WORK}/worker_nli_ret_baselines.py --work-dir {REMOTE_WORK} --only {mtag}\n"
                )
                p_sh = TOIS_DIR / f"_tmp_run_{mtag}.sh"
                p_sh.write_text(sh_one, encoding="utf-8", newline="\n")
                upload_files_via_tar(env, [(p_sh, f"run_{mtag}.sh")], REMOTE_WORK)
                p_sh.unlink(missing_ok=True)
                print(f"[gpu] Running {mtag} ...", flush=True)
                r = ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- bash -l {REMOTE_WORK}/run_{mtag}.sh")
                print(r.stdout[-800:], flush=True)
            else:
                print(f"[skip-remote] {mtag} already finished on remote; pulling directly.", flush=True)
            pull_files(env, need_files)

        # Pull perf summary if present
        chk_p = ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- test -f {REMOTE_WORK}/out/tkde_nli_ret_perf.json", check=False)
        if chk_p.returncode == 0:
            pull_files(env, ["tkde_nli_ret_perf.json"])

        ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- rm -rf {REMOTE_WORK}/m_cache", check=False)
        du = ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- du -sh {REMOTE_WORK}")
        print(f"[cleanup] Remote disk usage: {du.stdout.strip()}", flush=True)
    finally:
        try:
            ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- rm -rf {REMOTE_WORK}/m_cache", check=False)
        except Exception:
            pass
        ap_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
