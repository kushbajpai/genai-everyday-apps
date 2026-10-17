"""Out-of-process execution of untrusted, model-generated code.

Defence in depth, from outermost to innermost:

1. A *separate process* (never ``exec`` in the agent's interpreter).
2. A fresh temporary directory as CWD and HOME; deleted afterwards.
3. A scrubbed environment: no API keys, no proxy variables.
4. Wall-clock timeout that kills the whole process group.
5. ``setrlimit`` caps on CPU seconds, address space, file size, open files,
   and core dumps (POSIX only).
6. Network: a private network namespace via ``unshare -rn`` when the kernel
   allows it, plus a ``sitecustomize`` socket guard that makes every
   ``connect``/DNS call raise even if the namespace is unavailable.

This is a *test harness* sandbox for cooperative-but-buggy code. For code you
consider actively hostile, run the same contract inside gVisor/Firecracker or
a locked-down container - see the theory lesson.
"""

from __future__ import annotations

import functools
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_CAPTURE_CHARS = 64_000

SOCKET_GUARD = '''\
"""Installed by the m07 critic sandbox: all outbound networking is disabled."""
import socket as _socket


def _deny(*_args, **_kwargs):
    raise OSError("network access is disabled inside the critic sandbox")


for _name in ("connect", "connect_ex", "sendto", "sendmsg"):
    setattr(_socket.socket, _name, _deny)
_socket.create_connection = _deny
_socket.getaddrinfo = _deny
_socket.gethostbyname = _deny
'''


class NetworkIsolation(StrEnum):
    AUTO = "auto"  # namespace if available, guard always
    NAMESPACE = "namespace"  # require unshare; fail closed if unavailable
    GUARD_ONLY = "guard_only"


@dataclass(frozen=True)
class SandboxLimits:
    timeout_s: float = 30.0
    cpu_seconds: int = 20
    memory_bytes: int = 1_536 * 1024 * 1024
    max_file_bytes: int = 16 * 1024 * 1024
    max_open_files: int = 256


@dataclass(frozen=True)
class SandboxResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    network_namespace: bool


class SandboxUnavailableError(RuntimeError):
    """Raised when the requested isolation level cannot be provided."""


@functools.cache
def namespace_isolation_available() -> bool:
    """Probe once whether ``unshare -rn`` works (rootless network namespace)."""
    unshare = shutil.which("unshare")
    if unshare is None or not sys.platform.startswith("linux"):
        return False
    try:
        probe = subprocess.run([unshare, "-rn", "true"], capture_output=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def _limit_setter(limits: SandboxLimits) -> Callable[[], None] | None:
    try:
        import resource
    except ImportError:  # Windows: no setrlimit; rely on timeout only
        return None

    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_AS, (limits.memory_bytes, limits.memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits.max_file_bytes, limits.max_file_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (limits.max_open_files, limits.max_open_files))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


def _tail(text: str) -> str:
    return text if len(text) <= MAX_CAPTURE_CHARS else "...[truncated]...\n" + text[-MAX_CAPTURE_CHARS:]


class SubprocessSandbox:
    """Runs a Python command line inside ``workdir`` with the guards above."""

    def __init__(
        self,
        limits: SandboxLimits | None = None,
        *,
        network: NetworkIsolation = NetworkIsolation.AUTO,
        python_executable: str = sys.executable,
    ) -> None:
        self.limits = limits or SandboxLimits()
        self.network = network
        self.python_executable = python_executable

    def _environment(self, workdir: Path, guard_dir: Path) -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(guard_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONIOENCODING": "utf-8",
            "HOME": str(workdir),
            "LANG": "C.UTF-8",
        }

    def run_python(self, workdir: Path, args: Sequence[str]) -> SandboxResult:
        """Execute ``python -s <args>`` in ``workdir`` and capture the result."""
        guard_dir = workdir / "_sandbox_guard"
        guard_dir.mkdir(exist_ok=True)
        (guard_dir / "sitecustomize.py").write_text(SOCKET_GUARD, encoding="utf-8")

        use_namespace = False
        if self.network is not NetworkIsolation.GUARD_ONLY:
            use_namespace = namespace_isolation_available()
            if self.network is NetworkIsolation.NAMESPACE and not use_namespace:
                raise SandboxUnavailableError("network namespace isolation requested but 'unshare -rn' is unavailable")

        argv: list[str] = [self.python_executable, "-s", *args]
        if use_namespace:
            unshare = shutil.which("unshare")
            assert unshare is not None  # guaranteed by the probe
            argv = [unshare, "-rn", *argv]

        logger.debug("sandbox exec cwd=%s argv=%s", workdir, argv)
        started = time.monotonic()
        process = subprocess.Popen(
            argv,
            cwd=workdir,
            env=self._environment(workdir, guard_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,  # own process group so we can kill grandchildren
            preexec_fn=_limit_setter(self.limits),
        )
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=self.limits.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
            logger.warning("sandbox timeout after %.1fs; process group killed", self.limits.timeout_s)
        return SandboxResult(
            returncode=None if timed_out else process.returncode,
            stdout=_tail(stdout),
            stderr=_tail(stderr),
            timed_out=timed_out,
            duration_s=round(time.monotonic() - started, 3),
            network_namespace=use_namespace,
        )
