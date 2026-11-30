from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    returncode: int | None
    duration_ms: float
    stdout: str
    stderr: str

    @property
    def passed(self) -> bool:
        return self.status == "passed"


def run_python_tests(
    code: str,
    tests: str | Sequence[str],
    *,
    timeout_seconds: float = 2.0,
    memory_mb: int = 512,
    max_output_bytes: int = 65_536,
    isolate_network: bool = False,
) -> ExecutionResult:
    """Run trusted tests against generated code in a restricted subprocess.

    This is not a security boundary for hostile code. The working directory is
    temporary, but filesystem isolation requires an external sandbox backend.
    Network isolation uses a Linux network namespace and fails if unshare is
    unavailable or not permitted.
    """
    if timeout_seconds <= 0 or memory_mb <= 0 or max_output_bytes <= 0:
        raise ValueError("timeout, memory, and output limits must be positive")
    if isolate_network and shutil.which("unshare") is None:
        return ExecutionResult("error", None, 0.0, "", "unshare is not available")

    test_source = tests if isinstance(tests, str) else "\n".join(tests)
    limits = _resource_limits(timeout_seconds, memory_mb, max_output_bytes)
    program = f"{limits}\n{code}\n\n{test_source}\n"
    command = [sys.executable, "-I", "-B", "-c", program]
    if isolate_network:
        command = ["unshare", "--net", "--", *command]

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="qwen3-mopd-exec-") as workdir:
        env = {
            "PATH": os.defpath,
            "HOME": workdir,
            "TMPDIR": workdir,
            "PYTHONHASHSEED": "0",
            "PYTHONIOENCODING": "utf-8",
            "LC_ALL": "C.UTF-8",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            try:
                process = subprocess.Popen(
                    command,
                    cwd=workdir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    start_new_session=True,
                )
            except OSError as error:
                return ExecutionResult(
                    "error", None, _elapsed_ms(started), "", str(error)
                )

            timed_out = False
            try:
                returncode = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                returncode = process.wait()

            stdout = _read_output(stdout_file, max_output_bytes)
            stderr = _read_output(stderr_file, max_output_bytes)

    duration_ms = _elapsed_ms(started)
    if timed_out:
        status = "timeout"
    elif returncode == 0:
        status = "passed"
    else:
        status = "failed"
    return ExecutionResult(status, returncode, duration_ms, stdout, stderr)


def _resource_limits(timeout_seconds: float, memory_mb: int, output_bytes: int) -> str:
    memory_bytes = memory_mb * 1024 * 1024
    cpu_seconds = max(1, math.ceil(timeout_seconds))
    return f"""import os as _os
import resource as _resource
_resource.setrlimit(_resource.RLIMIT_CPU, ({cpu_seconds}, {cpu_seconds}))
_resource.setrlimit(_resource.RLIMIT_AS, ({memory_bytes}, {memory_bytes}))
_resource.setrlimit(_resource.RLIMIT_FSIZE, ({output_bytes}, {output_bytes}))
_resource.setrlimit(_resource.RLIMIT_CORE, (0, 0))
_resource.setrlimit(_resource.RLIMIT_NOFILE, (64, 64))
# RLIMIT_NPROC counts every thread of the real UID on Linux; shared machines
# easily exceed a naive 128 and fork() then fails with EAGAIN before any code
# runs. Cap at current usage plus headroom so the limit still stops fork bombs.
_tasks = 0
_uid = _os.getuid()
for _proc in _os.listdir("/proc"):
    if not _proc.isdigit():
        continue
    try:
        with open(f"/proc/{{_proc}}/status", "rb") as _status:
            for _line in _status:
                if _line.startswith(b"Uid:"):
                    if int(_line.split()[1]) == _uid:
                        _tasks += 1
                    break
    except OSError:
        continue
_hard = _resource.getrlimit(_resource.RLIMIT_NPROC)[1]
_cap = max(8192, _tasks + 1024)
if _hard != _resource.RLIM_INFINITY:
    _cap = min(_cap, _hard)
_resource.setrlimit(_resource.RLIMIT_NPROC, (_cap, _hard))
del _resource, _os, _tasks, _uid, _hard, _cap
"""


def _read_output(output_file, limit: int) -> str:
    output_file.seek(0)
    return output_file.read(limit).decode("utf-8", errors="replace")


def _elapsed_ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 3)
