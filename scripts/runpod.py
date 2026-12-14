#!/usr/bin/env python3
"""Minimal RunPod GraphQL helper for cart-pole-autoresearch (no extra SDK needed).

Reads `runpod_api_key` / `RUNPOD_API_KEY` from `.env` in repo root.
Usage:
    python scripts/runpod.py create
    python scripts/runpod.py status
    python scripts/runpod.py sync
    python scripts/runpod.py ssh "<cmd>"
    python scripts/runpod.py terminate <pod_id>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POD_NAME = "cartpole-mppi"
SSH_KEY = Path.home() / ".ssh" / "id_ed25519_runpod"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip().lower() == "runpod_api_key":
                    return v.strip().strip("\"'")
    raise SystemExit("RUNPOD_API_KEY / runpod_api_key not found in .env or environment")


def gql(query: str, variables: dict | None = None) -> dict:
    payload: dict = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={api_key()}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "cartpole-autoresearch/1.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as r:
        res = json.loads(r.read())
    if "errors" in res:
        raise RuntimeError(res["errors"])
    return res["data"]


def list_cartpole_pods() -> list[dict]:
    q = """query {
      myself {
        pods {
          id name desiredStatus costPerHr
          machine { gpuDisplayName podHostId }
          runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } }
        }
      }
    }"""
    pods = gql(q)["myself"]["pods"]
    return [p for p in pods if p["name"] == POD_NAME]


def active_host_id() -> str:
    for p in list_cartpole_pods():
        if p["desiredStatus"] == "RUNNING":
            hid = (p.get("machine") or {}).get("podHostId")
            if hid:
                return hid
    raise SystemExit("No running cartpole-mppi pod")


def run_pty(cmd: str, timeout: int = 300) -> int:
    """Run a shell command on the pod via RunPod's port-22 SSH proxy (requires PTY)."""
    import pty
    import select
    import signal

    host_id = active_host_id()
    marker = f"__RP_EXIT_{os.getpid()}__"
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp("ssh", [
            "ssh", "-tt", "-F", "/dev/null",
            "-i", str(SSH_KEY),
            "-o", "IdentitiesOnly=yes",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            f"{host_id}@ssh.runpod.io",
        ])

    buf = b""
    sent = False
    t0 = time.time()
    rc = 1
    try:
        while time.time() - t0 < timeout:
            r, _, _ = select.select([fd], [], [], 0.5)
            if r:
                try:
                    chunk = os.read(fd, 16384)
                    if not chunk:
                        break
                    buf += chunk
                    if sent:
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                except OSError:
                    break
            if not sent and (b":/#" in buf or b":~#" in buf or b"root@" in buf):
                # Write command line-by-line (each <= 512 bytes) to stay under TTY canonical limit.
                lines = [
                    "stty -echo",
                    *cmd.splitlines(),
                    f"echo ''; echo {marker}:$?",
                    "exit",
                ]
                for ln in lines:
                    os.write(fd, (ln + "\n").encode())
                    time.sleep(0.02)
                sent = True
                buf = b""
            if sent and f"\n{marker}:".encode() in buf:
                tail = buf.split(f"\n{marker}:".encode(), 1)[1]
                num = tail.split(b"\r", 1)[0].split(b"\n", 1)[0].strip()
                try:
                    rc = int(num)
                except ValueError:
                    rc = 0
                break
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.kill(pid, signal.SIGTERM)
            os.waitpid(pid, 0)
        except OSError:
            pass
    return rc


def current_branch() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True
    ).strip()


def cmd_sync() -> int:
    branch = current_branch()
    cmd = (
        "if [ ! -d /workspace/cart-pole-autoresearch/.git ]; then "
        "rm -rf /workspace/cart-pole-autoresearch && "
        f"git clone --depth 1 --filter=blob:none --sparse --single-branch -b {branch} https://github.com/bicrick/cart-pole-autoresearch.git /workspace/cart-pole-autoresearch && "
        "cd /workspace/cart-pole-autoresearch && git sparse-checkout set train shared; "
        "fi && "
        "cd /workspace/cart-pole-autoresearch && "
        f"git fetch --depth 1 origin {branch} && git checkout -B {branch} origin/{branch} && "
        "git log -n 1 --oneline"
    )
    rc = run_pty(cmd, timeout=120)
    if rc != 0:
        raise SystemExit(f"sync failed (rc={rc})")
    return 0


def cmd_create() -> int:
    running = [p for p in list_cartpole_pods() if p["desiredStatus"] == "RUNNING"]
    if running:
        print("Already running:", running[0]["id"], (running[0].get("machine") or {}).get("podHostId"))
        return 0
    pubkey = SSH_KEY.with_suffix(".pub").read_text().strip()
    mut = """mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name costPerHr desiredStatus
        machine { gpuDisplayName podHostId }
      }
    }"""
    candidates = [
        ("NVIDIA L4", "SECURE"),
        ("NVIDIA GeForce RTX 4090", "SECURE"),
        ("NVIDIA RTX A4500", "SECURE"),
        ("NVIDIA RTX A4000", "SECURE"),
    ]
    pod = None
    for gpu_id, cloud in candidates:
        try:
            out = gql(mut, {"input": {
                "cloudType": cloud,
                "gpuCount": 1,
                "volumeInGb": 20,
                "containerDiskInGb": 20,
                "minVcpuCount": 4,
                "minMemoryInGb": 16,
                "gpuTypeId": gpu_id,
                "name": POD_NAME,
                "imageName": IMAGE,
                "ports": "22/tcp",
                "volumeMountPath": "/workspace",
                "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
                "startSsh": True,
                "supportPublicIp": True,
            }})
            pod = out["podFindAndDeployOnDemand"]
            print(f"Created pod {pod['id']} ({pod['machine']['gpuDisplayName']}) @ ${pod['costPerHr']}/hr [{cloud}]")
            break
        except Exception as e:
            print(f"Skip {gpu_id} ({cloud}): {e}")
    if not pod:
        raise SystemExit("No candidate GPU available")
    return 0


def cmd_status() -> int:
    pods = list_cartpole_pods()
    if not pods:
        print("No cartpole-mppi pods.")
        return 0
    for p in pods:
        m = p.get("machine") or {}
        print(f"{p['id']} | {p['desiredStatus']} | {m.get('gpuDisplayName', '?')} | ${p['costPerHr']}/hr | hostId={m.get('podHostId')}")
    return 0


def cmd_ssh(cmd: str) -> int:
    return run_pty(cmd, timeout=600)


def cmd_terminate(pod_id: str | None) -> int:
    ids = [pod_id] if pod_id else [p["id"] for p in list_cartpole_pods()]
    mut = "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }"
    for pid in ids:
        gql(mut, {"input": {"podId": pid}})
        print(f"Terminated {pid}")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    cmd = sys.argv[1]
    if cmd == "create":
        return cmd_create()
    if cmd == "status":
        return cmd_status()
    if cmd == "sync":
        return cmd_sync()
    if cmd == "ssh":
        return cmd_ssh(" ".join(sys.argv[2:]))
    if cmd == "terminate":
        return cmd_terminate(sys.argv[2] if len(sys.argv) > 2 else None)
    raise SystemExit(f"Unknown command: {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
