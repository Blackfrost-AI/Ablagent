#!/usr/bin/env python3
"""Fingerprint a serving host.

Every field is either measured here or explicitly `not_measured` with a reason.
Nothing is inferred from a model card and nothing is assumed from memory: the
compute capability recorded here is what the plan resolver trusts, because
sm_120 vs sm_121 is exactly the difference that silently breaks a MoE backend.

Usage:
  python3 host_probe.py --out HOST.json [--label gpu-node-0]
  python3 host_probe.py --out HOST.json --from-nvidia-smi-text /path/to/smi.txt

Read-only. Never loads a model, never allocates GPU memory beyond what the
driver already reports.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    EXIT_ERROR,
    EXIT_PASS,
    compute_cap_tuple,
    finding,
    fmt_cap,
    gib,
    utc_now,
    write_json,
)

SMI_FIELDS = "index,uuid,name,compute_cap,memory.total,memory.used,driver_version"


def run(cmd: list[str], timeout: int = 20) -> tuple[int, str, str]:
    """Run a command, never raise. Absent tooling is a normal outcome."""
    if shutil.which(cmd[0]) is None:
        return 127, "", f"{cmd[0]} not found"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"{cmd[0]} timed out after {timeout}s"
    except OSError as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"


def probe_gpus() -> tuple[list[dict], dict]:
    """Return (gpus, evidence). Absence is recorded, never fabricated."""
    evidence: dict = {"source": None, "raw": None}

    code, out, err = run(["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader"])
    if code == 0 and out.strip():
        evidence["source"] = "nvidia-smi"
        evidence["raw"] = out.strip().splitlines()
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            total_mib = _parse_mib(parts[4]) if len(parts) > 4 else None
            used_mib = _parse_mib(parts[5]) if len(parts) > 5 else None
            gpus.append(
                {
                    "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                    "uuid": parts[1],
                    "name": parts[2],
                    "compute_cap": parts[3],
                    "compute_cap_tuple": list(compute_cap_tuple(parts[3]) or []),
                    "vram_total_gib": gib(total_mib * 1024 * 1024) if total_mib else None,
                    "vram_used_gib": gib(used_mib * 1024 * 1024) if used_mib else None,
                    "driver_version": parts[6] if len(parts) > 6 else None,
                }
            )
        return gpus, evidence

    # macOS / Apple silicon: no CUDA path at all.
    if platform.system() == "Darwin":
        code, out, _ = run(["system_profiler", "SPDisplaysDataType"])
        if code == 0 and out.strip():
            evidence["source"] = "system_profiler"
            evidence["raw"] = [ln.strip() for ln in out.splitlines() if ln.strip()][:20]
            return [], evidence

    evidence["error"] = err.strip() or "nvidia-smi unavailable"
    return [], evidence


def _parse_mib(text: str) -> float | None:
    digits = "".join(ch for ch in text if ch.isdigit() or ch == ".")
    try:
        return float(digits)
    except ValueError:
        return None


def probe_linux_host() -> dict:
    host: dict = {}
    code, out, _ = run(["nproc"])
    host["cpu_count"] = int(out.strip()) if code == 0 and out.strip().isdigit() else None

    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                host["ram_gib"] = gib(int(line.split()[1]) * 1024)
                break
    except OSError:
        host["ram_gib"] = None

    code, out, _ = run(["uname", "-r"])
    host["kernel"] = out.strip() if code == 0 else None
    return host


def probe_runtimes() -> dict:
    runtimes: dict = {}
    code, out, _ = run(["docker", "version", "--format", "{{.Server.Version}}"])
    runtimes["docker"] = out.strip() if code == 0 and out.strip() else None

    code, out, _ = run(["podman", "--version"])
    runtimes["podman"] = out.strip() if code == 0 and out.strip() else None

    code, out, _ = run(["python3", "--version"])
    runtimes["python"] = out.strip() if code == 0 else None

    for module in ("vllm", "sglang", "torch"):
        code, out, _ = run(
            [
                "python3",
                "-c",
                f"import {module}; print(getattr({module}, '__version__', 'unknown'))",
            ],
            timeout=60,
        )
        runtimes[module] = out.strip() if code == 0 and out.strip() else None

    return runtimes


def probe_nccl_env() -> dict:
    """Record NCCL-related env vars that are known to poison TP starts.

    A *baked* empty value is the dangerous case: it overrides NCCL's own
    resolution and the container crashes only once tensor parallelism engages.
    """
    import os

    watched = (
        "VLLM_NCCL_SO_PATH",
        "LD_PRELOAD",
        "NCCL_LOCAL_INFERENCE_PATH",
        "NCCL_PR2127_PATH",
        "NCCL_SOCKET_IFNAME",
        "NCCL_DEBUG",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING",
    )
    return {
        name: {"present": name in os.environ, "value": os.environ.get(name, "")} for name in watched
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fingerprint a serving host.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument(
        "--from-nvidia-smi-text",
        type=Path,
        default=None,
        help="Replay a saved nvidia-smi query dump instead of probing live.",
    )
    args = parser.parse_args()

    findings: list[dict] = []
    gpus, gpu_evidence = probe_gpus()

    if args.from_nvidia_smi_text is not None:
        text = args.from_nvidia_smi_text.read_text(encoding="utf-8")
        gpus, gpu_evidence = [], {"source": "replay", "raw": text.strip().splitlines()}
        for line in text.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            total_mib = _parse_mib(parts[4]) if len(parts) > 4 else None
            gpus.append(
                {
                    "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                    "uuid": parts[1],
                    "name": parts[2],
                    "compute_cap": parts[3],
                    "compute_cap_tuple": list(compute_cap_tuple(parts[3]) or []),
                    "vram_total_gib": gib(total_mib * 1024 * 1024) if total_mib else None,
                    "vram_used_gib": None,
                    "driver_version": parts[6] if len(parts) > 6 else None,
                }
            )

    if not gpus:
        findings.append(
            finding(
                "HOST_NO_GPU",
                "warn",
                "no CUDA GPU detected; plan resolution will refuse to pick a GPU engine",
                evidence=gpu_evidence.get("error"),
            )
        )

    for gpu in gpus:
        if gpu.get("compute_cap_tuple") == []:
            findings.append(
                finding(
                    "HOST_CAP_UNPARSED",
                    "warn",
                    f"could not parse compute capability {gpu.get('compute_cap')!r}",
                    gpu=gpu.get("index"),
                )
            )

    host = {
        "schema": "ablagent-serve-host/1.0",
        "label": args.label,
        "captured_at": utc_now(),
        "platform": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "gpus": gpus,
        "gpu_evidence": gpu_evidence,
        "nccl_env": probe_nccl_env(),
        "findings": findings,
    }
    host.update(probe_linux_host())
    host["runtimes"] = probe_runtimes()

    write_json(args.out, host)

    print(f"HOST  {args.label or 'unlabelled'}  platform={host['platform']}  gpus={len(gpus)}")
    for gpu in gpus:
        cap = fmt_cap(compute_cap_tuple(gpu.get("compute_cap")))
        print(f"  [{gpu.get('index')}] {gpu.get('name')}  {cap}  {gpu.get('vram_total_gib')} GiB")
    for item in findings:
        print(f"  {item['severity'].upper():6} {item['rule']}: {item['message']}")
    print(f"-> {args.out}")
    return EXIT_PASS


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(EXIT_ERROR) from None
