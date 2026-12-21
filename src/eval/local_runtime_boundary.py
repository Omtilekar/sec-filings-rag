"""Python-level local DEV I/O boundary; not a sandbox for malicious native code."""
from __future__ import annotations

import os
import socket
import stat
import sys
from contextlib import contextmanager
from pathlib import Path

from src.eval.bounded_benchmark import BenchmarkError


def _existing_real_directory(path, approved_root):
    path, approved = Path(path), Path(approved_root)
    if not path.is_absolute() or not approved.is_absolute():
        raise BenchmarkError("LanceDB root must be absolute")
    raw = os.fspath(path)
    if os.name == "nt" and (raw.startswith("\\\\") or raw.startswith("\\\\?\\")):
        raise BenchmarkError("UNC/extended LanceDB roots are not approved")
    try:
        resolved, approved_resolved = path.resolve(strict=True), approved.resolve(strict=True)
        if not os.path.samefile(resolved, approved_resolved):
            raise BenchmarkError("LanceDB startup path is outside the exact approved root")
        current = Path(resolved.anchor)
        for part in resolved.parts[1:]:
            current /= part
            info = os.lstat(current)
            if stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0)
                                              & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
                raise BenchmarkError("LanceDB startup path contains a link or reparse point")
        if not stat.S_ISDIR(os.lstat(resolved).st_mode):
            raise BenchmarkError("LanceDB startup root is not a real directory")
    except (FileNotFoundError, NotADirectoryError):
        raise BenchmarkError("LanceDB startup root must already exist") from None
    return resolved


@contextmanager
def allow_existing_lancedb_noop(path, *, approved_root, approved_callers):
    """Skip only LanceDB's verified mkdir(exist_ok=True) on one existing real root."""
    approved = _existing_real_directory(path, approved_root)
    from lancedb.db import LanceDBConnection
    lancedb_init = LanceDBConnection.__init__.__code__
    original = Path.mkdir

    def mkdir(target, mode=0o777, parents=False, exist_ok=False):
        caller = sys._getframe(1)
        in_approved_startup = False
        frame = caller
        while frame is not None:
            if frame.f_code in approved_callers:
                in_approved_startup = True
                break
            frame = frame.f_back
        if caller.f_code is lancedb_init and in_approved_startup:
            if parents is not True or exist_ok is not True:
                raise BenchmarkError("LanceDB startup mkdir is not the approved no-op form")
            _existing_real_directory(target, approved)
            return None
        return original(target, mode=mode, parents=parents, exist_ok=exist_ok)

    if Path.mkdir is not original:
        raise BenchmarkError("Path.mkdir is already modified")
    Path.mkdir = mkdir
    try:
        yield approved
    finally:
        if Path.mkdir is not mkdir:
            raise BenchmarkError("Path.mkdir changed during protected startup")
        Path.mkdir = original


def install_boundary(*, protected_roots, protected_test):
    # Capture code identities, not mutable function names or hostname strings.
    import asyncio.proactor_events
    pair_code = getattr(socket.socketpair, "__code__", None)
    pipe_code = asyncio.proactor_events.BaseProactorEventLoop._make_self_pipe.__code__
    roots = tuple(Path(p).resolve() for p in protected_roots)
    test = Path(protected_test).resolve()

    def internal_pair(event, args, caller):
        if os.name != "nt" or caller.f_code is not pair_code or caller.f_back.f_code is not pipe_code:
            return False
        sock, address = args
        if sock.family != socket.AF_INET or sock.type != socket.SOCK_STREAM:
            return False
        local = caller.f_locals
        listener = local.get("lsock")
        if event == "socket.bind":
            return sock is listener and address == ("127.0.0.1", 0)
        if event == "socket.connect" and sock is local.get("csock") and listener is not None:
            endpoint = listener.getsockname()
            return (listener.family == socket.AF_INET and listener.type == socket.SOCK_STREAM
                    and endpoint[0] == "127.0.0.1" and endpoint[1] > 0
                    and address == endpoint and listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1)
        return False

    def audit(event, args):
        if event in ("socket.connect", "socket.bind"):
            if not internal_pair(event, args, sys._getframe(1)):
                raise BenchmarkError("network operation denied")
        elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
                       "socket.getnameinfo", "socket.sendto", "socket.sendmsg"):
            raise BenchmarkError("DNS/datagram network operation denied")
        candidates = []
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            target = Path(os.fsdecode(args[0])).resolve()
            if target == test:
                raise BenchmarkError("protected TEST access denied")
            mode, flags = args[1], args[2]
            if (mode and any(c in mode for c in "wax+")) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                candidates.append(target)
        elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.rename", "os.link", "os.symlink"):
            candidates.extend(args[:2] if event in ("os.rename", "os.link", "os.symlink") else args[:1])
        for value in candidates:
            if isinstance(value, (str, bytes, os.PathLike)):
                target = Path(os.fsdecode(value)).resolve()
                if any(target == root or root in target.parents for root in roots):
                    raise BenchmarkError("production-data write forbidden")

    sys.addaudithook(audit)
