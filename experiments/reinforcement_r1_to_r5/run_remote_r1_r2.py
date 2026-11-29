"""Orchestrate remote GPU reinforcement experiments R1 (Counterfactual Span Masking, 83 rows)
and R2 (HN Stories Causal Sibling Ablation, 405 rows) on Phi-4-mini-instruct and Qwen2.5-7B-Instruct.
- Strictly neutral remote workspace (/home/userr/work_eval_s2)
- Password passed only via env var REMOTE_SSH_PW and ephemeral askpass deleted in finally
- Remote m_cache wiped immediately after each model finishes
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HOST = os.environ.get("REMOTE_GPU_HOST", "user@remote-gpu-host")
REMOTE_WORK = "/home/userr/work_eval_s2"
REMOTE_PY = "/home/userr/envs/Knowledge_Graph_System/bin/python"
LOCAL_REINF = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\reinforcement")
LOCAL_OUT = LOCAL_REINF / "remote_out"
LOCAL_OUT.mkdir(parents=True, exist_ok=True)
WORKER_SRC = Path(r"d:\工作文件\学术\Event_Linking\exp_s1_sync\run_queue_v2.py")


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
    cmd = [
        "ssh", "-n", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=15",
        HOST, remote_cmd,
    ]
    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"SSH failed ({res.returncode}): {remote_cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res


def upload_files_via_tar(env: dict[str, str], file_pairs: list[tuple[Path, str]], remote_dest_dir: str) -> None:
    """Pack local files into a tar stream with LF-safe content and extract into remote_dest_dir."""
    import io, tarfile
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
    payload = buf.getvalue()
    ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- mkdir -p {remote_dest_dir}")
    cmd = [
        "ssh", "-T", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=15",
        HOST, f"wsl.exe -d Ubuntu-24.04 -u userr -- tar xf - -C {remote_dest_dir}",
    ]
    res = subprocess.run(cmd, input=payload, env=env, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Tar upload failed: {res.stderr.decode('utf-8', 'replace')}")


def stream_wsl_model(env: dict[str, str], local_wsl_dir: str, remote_model_dir: str) -> None:
    t0 = time.time()
    print(f"[stream] WSL {local_wsl_dir} -> {remote_model_dir} ...", flush=True)
    ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- rm -rf {remote_model_dir}")
    ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- mkdir -p {remote_model_dir}")
    p1 = subprocess.Popen(
        ["wsl.exe", "-d", "Ubuntu-22.04", "--", "tar", "cf", "-", "-C", local_wsl_dir, "."],
        stdout=subprocess.PIPE,
    )
    p2 = subprocess.Popen(
        [
            "ssh", "-T", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=15",
            HOST, f"wsl.exe -d Ubuntu-24.04 -u userr -- tar xf - -C {remote_model_dir}",
        ],
        stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    assert p1.stdout is not None
    p1.stdout.close()
    out, err = p2.communicate()
    p1.wait()
    if p1.returncode != 0 or p2.returncode != 0:
        raise RuntimeError(f"WSL model stream failed: p1={p1.returncode}, p2={p2.returncode}, err={err.decode('utf-8','replace')}")
    print(f"[stream] Done in {time.time()-t0:.1f}s", flush=True)


def stream_win_model(env: dict[str, str], local_win_dir: Path, remote_model_dir: str) -> None:
    t0 = time.time()
    print(f"[stream] WIN {local_win_dir} -> {remote_model_dir} ...", flush=True)
    ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- rm -rf {remote_model_dir}")
    ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- mkdir -p {remote_model_dir}")
    p1 = subprocess.Popen(
        ["tar", "-cf", "-", "-C", str(local_win_dir), "."],
        stdout=subprocess.PIPE,
    )
    p2 = subprocess.Popen(
        [
            "ssh", "-T", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=15",
            HOST, f"wsl.exe -d Ubuntu-24.04 -u userr -- tar xf - -C {remote_model_dir}",
        ],
        stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    assert p1.stdout is not None
    p1.stdout.close()
    out, err = p2.communicate()
    p1.wait()
    if p1.returncode != 0 or p2.returncode != 0:
        raise RuntimeError(f"WIN model stream failed: p1={p1.returncode}, p2={p2.returncode}, err={err.decode('utf-8','replace')}")
    print(f"[stream] Done in {time.time()-t0:.1f}s", flush=True)


def pull_outputs(env: dict[str, str], filenames: list[str]) -> None:
    for fn in filenames:
        cmd = [
            "ssh", "-n", "-o", "StrictHostKeyChecking=no",
            HOST, f"wsl.exe -d Ubuntu-24.04 -u userr -- cat {REMOTE_WORK}/out/{fn}",
        ]
        res = subprocess.run(cmd, env=env, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"Pull failed for {fn}: {res.stderr.decode('utf-8','replace')}")
        (LOCAL_OUT / fn).write_bytes(res.stdout)
        n_lines = len(res.stdout.splitlines())
        print(f"[pull] {fn}: {n_lines} lines", flush=True)


def main() -> None:
    pw = os.environ.get("REMOTE_SSH_PW", "")
    if not pw:
        print("Set REMOTE_SSH_PW env var.", file=sys.stderr)
        sys.exit(1)

    env, ap_path = make_ssh_env(pw)
    try:
        # 1. Upload inputs, worker, and helper runner scripts
        sh_m4b = (
            f"#!/usr/bin/env bash\nset -euo pipefail\n"
            f"rm -f {REMOTE_WORK}/out/m4b_reinf_*.jsonl\n"
            f"{REMOTE_PY} {REMOTE_WORK}/run_queue_v2.py --work-dir {REMOTE_WORK} --model-dir {REMOTE_WORK}/m_cache/m4b "
            f"--tag m4b_reinf_cf --input-file reinf_cf_in.jsonl --tasks direct,sym_nli,layer_sim\n"
            f"{REMOTE_PY} {REMOTE_WORK}/run_queue_v2.py --work-dir {REMOTE_WORK} --model-dir {REMOTE_WORK}/m_cache/m4b "
            f"--tag m4b_reinf_hsib --input-file reinf_hns_sib_in.jsonl --tasks direct\n"
            f"rm -rf {REMOTE_WORK}/m_cache/m4b\n"
        )
        sh_m7b = (
            f"#!/usr/bin/env bash\nset -euo pipefail\n"
            f"rm -f {REMOTE_WORK}/out/m7b_reinf_*.jsonl\n"
            f"{REMOTE_PY} {REMOTE_WORK}/run_queue_v2.py --work-dir {REMOTE_WORK} --model-dir {REMOTE_WORK}/m_cache/m7b "
            f"--tag m7b_reinf_cf --input-file reinf_cf_in.jsonl --tasks direct,sym_nli,layer_sim\n"
            f"{REMOTE_PY} {REMOTE_WORK}/run_queue_v2.py --work-dir {REMOTE_WORK} --model-dir {REMOTE_WORK}/m_cache/m7b "
            f"--tag m7b_reinf_hsib --input-file reinf_hns_sib_in.jsonl --tasks direct\n"
            f"rm -rf {REMOTE_WORK}/m_cache\n"
        )
        p_m4b_sh = LOCAL_REINF / "_tmp_run_m4b.sh"
        p_m7b_sh = LOCAL_REINF / "_tmp_run_m7b.sh"
        p_m4b_sh.write_text(sh_m4b, encoding="utf-8", newline="\n")
        p_m7b_sh.write_text(sh_m7b, encoding="utf-8", newline="\n")

        upload_files_via_tar(env, [
            (WORKER_SRC, "run_queue_v2.py"),
            (LOCAL_REINF / "reinf_cf_in.jsonl", "in/reinf_cf_in.jsonl"),
            (LOCAL_REINF / "reinf_hns_sib_in.jsonl", "in/reinf_hns_sib_in.jsonl"),
            (p_m4b_sh, "run_reinf_m4b.sh"),
            (p_m7b_sh, "run_reinf_m7b.sh"),
        ], REMOTE_WORK)
        p_m4b_sh.unlink(missing_ok=True)
        p_m7b_sh.unlink(missing_ok=True)
        print("[upload] Inputs and scripts uploaded.", flush=True)

        # 2. Stream & run Phi-4-mini-instruct
        stream_wsl_model(env, "/home/ai/models/Phi-4-mini-instruct", f"{REMOTE_WORK}/m_cache/m4b")
        print("[gpu] Running Phi-4-mini R1 + R2 ...", flush=True)
        r4 = ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- bash {REMOTE_WORK}/run_reinf_m4b.sh")
        print(r4.stdout[-1200:], flush=True)
        pull_outputs(env, [
            "m4b_reinf_cf_direct.jsonl", "m4b_reinf_cf_sym_nli.jsonl",
            "m4b_reinf_cf_layer_sim.jsonl", "m4b_reinf_hsib_direct.jsonl",
        ])

        # 3. Stream & run Qwen2.5-7B-Instruct
        stream_win_model(env, Path(r"D:\models\Qwen2.5-7B-Instruct"), f"{REMOTE_WORK}/m_cache/m7b")
        print("[gpu] Running Qwen2.5-7B R1 + R2 ...", flush=True)
        r7 = ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- bash {REMOTE_WORK}/run_reinf_m7b.sh")
        print(r7.stdout[-1200:], flush=True)
        pull_outputs(env, [
            "m7b_reinf_cf_direct.jsonl", "m7b_reinf_cf_sym_nli.jsonl",
            "m7b_reinf_cf_layer_sim.jsonl", "m7b_reinf_hsib_direct.jsonl",
        ])

        # 4. Verify remote disk usage is clean
        du = ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- du -sh {REMOTE_WORK}")
        print(f"[cleanup] Remote disk usage: {du.stdout.strip()}", flush=True)
    finally:
        # Safety wipe of remote m_cache on any failure too
        try:
            ssh_cmd(env, f"wsl.exe -d Ubuntu-24.04 -u userr -- rm -rf {REMOTE_WORK}/m_cache", check=False)
        except Exception:
            pass
        ap_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
