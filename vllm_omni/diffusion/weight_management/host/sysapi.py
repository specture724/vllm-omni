# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small operating-system boundary for Linux host observations."""

from __future__ import annotations

import ctypes
import mmap
import os
import socket
import weakref
from functools import lru_cache
from pathlib import Path

from ..errors import LifecycleError
from . import forksafe

F_ADD_SEALS = 1033
F_GET_SEALS = 1034
F_SEAL_SEAL = 0x0001
F_SEAL_SHRINK = 0x0002
F_SEAL_GROW = 0x0004
F_SEAL_WRITE = 0x0008
REQUIRED_SEALS = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE


@lru_cache(maxsize=1)
def _mapping_api() -> ctypes.CDLL:
    """Load Linux mapping symbols only when this backend actually allocates."""
    api = ctypes.CDLL(None, use_errno=True)
    api.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    api.mmap.restype = ctypes.c_void_p
    api.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    api.munmap.restype = ctypes.c_int
    api.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    api.madvise.restype = ctypes.c_int
    return api


def _unmap(pid: int, address: int, size: int) -> None:
    """Release the actual exporter's mapping only in its creating process."""
    if pid == os.getpid():
        _mapping_api().munmap(address, size)


class HostMapping:
    """A DONTFORK mapping without CPython's hidden descriptor or stale child unmap."""

    def __init__(self, fd: int, size: int, *, read_only: bool = False) -> None:
        """Map bytes and attach final release to the buffer retained by Torch views."""
        self._pid = os.getpid()
        self._size = size
        self._read_only = read_only
        self._buffer: ctypes.Array[ctypes.c_ubyte] | None = None
        api = _mapping_api()
        flags = mmap.MAP_SHARED if fd >= 0 else mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        with forksafe.creation():
            address = api.mmap(None, size, mmap.PROT_READ | (0 if read_only else mmap.PROT_WRITE), flags, fd, 0)
            if address == ctypes.c_void_p(-1).value:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
            try:
                if api.madvise(address, size, mmap.MADV_DONTFORK):
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error))
                self._buffer = (ctypes.c_ubyte * size).from_address(address)
                weakref.finalize(self._buffer, _unmap, self._pid, address, size)
            except BaseException:
                api.munmap(address, size)
                raise

    def _require_live(self) -> None:
        """Reject access to closed or fork-removed bytes before exporting a pointer."""
        if self._pid != os.getpid() or self._buffer is None:
            raise LifecycleError("host mapping is closed or belongs to another process")

    @property
    def buffer(self) -> memoryview:
        """Export bytes while making read-only mapping protection visible to Torch."""
        self._require_live()
        assert self._buffer is not None
        view = memoryview(self._buffer).cast("B")
        return view.toreadonly() if self._read_only else view

    def __len__(self) -> int:
        """Return the usable byte extent of a live mapping."""
        self._require_live()
        return self._size

    def __getitem__(self, key: slice) -> bytes:
        """Read header bytes without retaining another mapping owner."""
        return self.buffer[key].tobytes()

    def __setitem__(self, key: slice, value: bytes) -> None:
        """Write the planned header through the checked writable buffer."""
        self.buffer[key] = value

    def close(self) -> None:
        """Drop mapping ownership and reject live exporters during writable quiescence."""
        if self._buffer is None:
            return
        exported = weakref.ref(self._buffer)
        self._buffer = None
        if exported() is not None:
            raise BufferError("host mapping has exported buffers")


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

        fd = forksafe.create_fd(lambda: os.memfd_create("vllm-omni-hwm-probe", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING))
        try:
            fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", F_ADD_SEALS), REQUIRED_SEALS)
        finally:
            forksafe.close_fd(fd)

    def create_memfd(self, key: str, size: int) -> int:
        """Create a sized, sealable, close-on-exec memory file or release it."""
        fd = forksafe.create_fd(lambda: os.memfd_create(f"vllm-omni-hwm:{key}", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING))
        try:
            os.ftruncate(fd, size)
            return fd
        except BaseException:
            forksafe.close_fd(fd)
            raise

    def map_file(self, fd: int, size: int, *, read_only: bool) -> HostMapping:
        """Map shared file bytes without duplicating the file descriptor."""
        return HostMapping(fd, size, read_only=read_only)

    def reopen_readonly(self, fd: int) -> int:
        """Reopen before sealing so kernels before 6.7 permit shared RO mappings."""
        return forksafe.create_fd(lambda: os.open(self.proc_root / "self" / "fd" / str(fd), os.O_RDONLY | os.O_CLOEXEC))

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
