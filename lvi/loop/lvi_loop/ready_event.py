"""Wake a single ROS executor on flushed keyframe commits. Linux inotify."""

import ctypes
import errno
import os
from select import select
from threading import Thread

_libc = ctypes.CDLL(None, use_errno=True)
_libc.inotify_init1.argtypes = [ctypes.c_int]
_libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
_MODIFY, _MOVED_TO, _CREATE = 0x2, 0x80, 0x100


def check(fd):
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return fd


class ReadyEvent:
    """The CSV cursor remains the source of truth even for coalesced events."""

    def __init__(self, path, wake):
        self.path = path
        self.wake = wake
        self.error = None
        self.fd = check(_libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK))
        self.stop, self.signal = os.pipe2(os.O_CLOEXEC)
        self.thread = Thread(target=self._watch, name="kf-ready", daemon=True)
        try:
            # The writer may already have created the file, or create it later.
            check(_libc.inotify_add_watch(self.fd, os.fsencode(path.parent), _CREATE | _MOVED_TO))
            self.bound = self._attach()
            self.thread.start()
        except BaseException:
            self._release()
            raise

    def _attach(self):
        result = _libc.inotify_add_watch(self.fd, os.fsencode(self.path), _MODIFY)
        if result < 0 and ctypes.get_errno() == errno.ENOENT:
            return False
        check(result)
        return True

    def _watch(self):
        try:
            if self.bound:
                self.wake()
            while True:
                ready, _, _ = select((self.fd, self.stop), (), ())
                if self.stop in ready:
                    return
                data = os.read(self.fd, 65536)
                if not self.bound:
                    self.bound = self._attach()
                if self.bound and data:
                    # All pending rows are consumed in one callback. No file
                    # reads, pose selection or queue operations on this thread.
                    self.wake()
        except Exception as exc:
            self.error = exc
            self.wake()

    def _release(self):
        for fd in (self.stop, self.signal, self.fd):
            os.close(fd)

    def close(self):
        if self.stop is not None:
            os.write(self.signal, b"1")
            self.thread.join()
            self._release()
            self.stop = None
