"""Single-leader election for server processes that share one data dir.

Every Claude Code session starts its own write-like-me server, and all of them
read and write the same ``profile.json`` and ``examples.db``. Before this
module, each process ran its own corpus watcher and its own rebuilds, so one
edited note made every open session re-walk the whole corpus at once.

Now exactly one process leads: it holds an exclusive ``flock`` on
``leader.lock`` for its whole life and is the only one that watches and
rebuilds. Every other process follows: it serves the leader's
``profile.json`` and waits in a daemon thread, blocked in ``flock``, which
costs no CPU. The kernel releases the lock when the leader exits for any
reason (clean shutdown, crash, kill), and one waiting follower is woken and
takes over.

On platforms without ``fcntl`` (non-POSIX) there is no election: every process
leads, which is the behavior before this module.
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import IO, Callable, Optional

try:  # pragma: no cover - import branch depends on the platform
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Named constants
# ---------------------------------------------------------------------------

#: Filename of the leader lock inside the profile's data dir.
LEADER_LOCK_FILENAME: str = "leader.lock"

#: Name of the daemon thread that waits for leadership.
_WAITER_THREAD_NAME: str = "write-like-me-leader-wait"

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler(stream=sys.stderr)
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
    logger.propagate = False


class Leadership:
    """Holds or waits for the leader lock of one data dir.

    Args:
        lock_path: Path of the lock file (normally
            ``<profile_dir>/leader.lock``). Its parent is created if missing.
    """

    def __init__(self, lock_path: Path) -> None:
        self._lock_path = lock_path
        self._handle: Optional[IO[str]] = None
        self._released = threading.Event()
        self._state_lock = threading.Lock()

    @property
    def is_leader(self) -> bool:
        """Whether this process currently holds the leader lock."""
        return self._handle is not None or fcntl is None

    def _open(self) -> IO[str]:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        return open(self._lock_path, "a+")

    def try_acquire(self) -> bool:
        """Take the lead now if no other process holds it.

        Returns:
            ``True`` if this process leads (or locking is unavailable),
            ``False`` if another process already leads.
        """
        if fcntl is None:  # pragma: no cover - non-POSIX platforms
            return True
        if self._handle is not None:
            return True
        handle = self._open()
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def wait_in_background(self, on_elected: Callable[[], None]) -> None:
        """Wait for the lead in a daemon thread, then call ``on_elected``.

        The thread blocks in ``flock`` (no polling, no CPU). If :meth:`release`
        ran before the lock came free, the thread gives the lock back at once
        and never calls ``on_elected``.

        Args:
            on_elected: Called once, from the waiter thread, after this process
                becomes the leader.
        """
        if fcntl is None:  # pragma: no cover - non-POSIX platforms
            return

        def _wait() -> None:
            handle = self._open()
            try:
                fcntl.flock(handle, fcntl.LOCK_EX)
            except OSError:  # pragma: no cover - interrupted wait
                handle.close()
                return
            with self._state_lock:
                if self._released.is_set():
                    fcntl.flock(handle, fcntl.LOCK_UN)
                    handle.close()
                    return
                self._handle = handle
            logger.info("Previous leader exited; this server now leads")
            try:
                on_elected()
            except Exception:  # pragma: no cover - never let the waiter die loudly
                logger.exception("Leader takeover hook raised an exception")

        threading.Thread(target=_wait, name=_WAITER_THREAD_NAME, daemon=True).start()

    def release(self) -> None:
        """Give up the lead (if held) and stop any pending wait from taking it."""
        with self._state_lock:
            self._released.set()
            handle, self._handle = self._handle, None
        if handle is not None and fcntl is not None:
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            finally:
                handle.close()
