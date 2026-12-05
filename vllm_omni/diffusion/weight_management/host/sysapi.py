# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small operating-system boundary for Linux host observations."""

from __future__ import annotations

import mmap
import os
import socket
from pathlib import Path

F_ADD_SEALS = 1033
F_GET_SEALS = 1034
F_SEAL_SEAL = 0x0001
F_SEAL_SHRINK = 0x0002
F_SEAL_GROW = 0x0004
F_SEAL_WRITE = 0x0008
REQUIRED_SEALS = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE


class SysApi:
    """Read the current process through a replaceable proc filesystem root."""

    def __init__(self, *, proc_root: Path = Path("/proc")) -> None:
        """Use proc_root for proc observations without opening files."""
        self.proc_root = proc_root

    def read_text(self, path: Path) -> str:
        """Read one kernel text file."""
        return path.read_text(encoding="utf-8")

    def identity(self, path: Path) -> tuple[int, int]:
        """Return the device/inode identity, following namespace links."""
        stat = path.stat()
        return stat.st_dev, stat.st_ino

    def euid(self) -> int:
        """Return this process's effective user ID."""
        return os.geteuid()

    def pid(self) -> int:
        """Return this process's current PID."""
        return os.getpid()

    def hostname(self) -> str:
        """Return the diagnostic hostname."""
        return socket.gethostname()

    def probe_memfd(self) -> None:
        """Verify sealing support and close the ephemeral descriptor on every path."""
        import fcntl

        fd = os.memfd_create("vllm-omni-hwm-probe", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", F_ADD_SEALS), REQUIRED_SEALS)
        finally:
            os.close(fd)

    def create_memfd(self, key: str, size: int) -> int:
        """Create a sized, sealable, close-on-exec memory file or release it."""
        fd = os.memfd_create(f"vllm-omni-hwm:{key}", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            os.ftruncate(fd, size)
            return fd
        except BaseException:
            os.close(fd)
            raise

    def map_file(self, fd: int, size: int, *, read_only: bool) -> mmap.mmap:
        """Map shared file bytes with DONTFORK, unwinding a failed advice call."""
        mapping = mmap.mmap(
            fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | (0 if read_only else mmap.PROT_WRITE)
        )
        try:
            mapping.madvise(mmap.MADV_DONTFORK)
            return mapping
        except BaseException:
            mapping.close()
            raise

    def reopen_readonly(self, fd: int) -> int:
        """Reopen before sealing so kernels before 6.7 permit shared RO mappings."""
        return os.open(self.proc_root / "self" / "fd" / str(fd), os.O_RDONLY | os.O_CLOEXEC)

    def fd_state(self, fd: int) -> tuple[os.stat_result, int, int, bool]:
        """Sample file identity, open access mode and actual kernel seal bits."""
        import fcntl

        return os.fstat(fd), fcntl.fcntl(fd, fcntl.F_GETFL), fcntl.fcntl(fd, F_GET_SEALS), os.get_inheritable(fd)

    def seal_file(self, fd: int) -> None:
        """Apply all four irreversible write, size and seal protections."""
        import fcntl

        fcntl.fcntl(fd, F_ADD_SEALS, REQUIRED_SEALS)

    def writable_mappings(self, fd: int) -> bool:
        """Check this process for writable mappings of a memory-file inode."""
        stat = os.fstat(fd)
        device = (os.major(stat.st_dev), os.minor(stat.st_dev))
        for line in self.read_text(self.proc_root / "self" / "maps").splitlines():
            fields = line.split()
            if len(fields) >= 5 and "w" in fields[1] and int(fields[4]) == stat.st_ino:
                if tuple(int(value, 16) for value in fields[3].split(":")) == device:
                    return True
        return False
