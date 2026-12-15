"""Opt-in, isolated HumanEval execution. Off unless the operator enables it."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_TIMEOUT_SECONDS = 8
DEFAULT_MEMORY_BYTES = 512 * 1024 * 1024


def _limit_resources() -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (DEFAULT_TIMEOUT_SECONDS, DEFAULT_TIMEOUT_SECONDS))
        resource.setrlimit(resource.RLIMIT_AS, (DEFAULT_MEMORY_BYTES, DEFAULT_MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
        resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
    except (ImportError, ValueError, OSError):
        return


def build_program(prompt: str, completion: str, test: str, entry_point: str) -> str:
    """Assemble a HumanEval check script from prompt, completion, and tests."""
    body = completion or ""
    # If the model emitted a full function/module, use it; otherwise continue the prompt.
    if "def " in body or body.lstrip().startswith(("from ", "import ")):
        source = body
        if prompt and not body.lstrip().startswith(("from ", "import ", "def ")):
            source = prompt + body
    else:
        source = (prompt or "") + body
    return source + "\n" + (test or "") + "\n" + f"check({entry_point})\n"


def run_humaneval_test(
    prompt: str,
    completion: str,
    test: str,
    entry_point: str,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """Run one HumanEval item in a throwaway directory with resource limits.

    This is not a full jail. It is an explicit opt-in helper with isolated
    mode (``python -I``), a cleared environment, a timeout, and rlimits.
    """
    program = build_program(prompt, completion, test, entry_point)
    work = Path(tempfile.mkdtemp(prefix="ablagent-he-"))
    script = work / "task.py"
    script.write_text(program, encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(work),
        "TMPDIR": str(work),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(script)],
            cwd=str(work),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            preexec_fn=_limit_resources if os.name == "posix" else None,
        )
        passed = completed.returncode == 0
        return {
            "passed": passed,
            "returncode": completed.returncode,
            "timeout": False,
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "returncode": None, "timeout": True}
    finally:
        try:
            for path in sorted(work.rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink()
            work.rmdir()
        except OSError:
            pass
