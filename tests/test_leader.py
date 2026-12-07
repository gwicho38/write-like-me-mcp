"""Tests for single-leader election across server processes.

Each Claude Code session starts its own write-like-me server, and all of them
share one data dir. Only one of them (the leader) may watch the corpus and
rebuild; the others follow. ``flock`` locks belong to an open file description,
so two separate ``open()`` calls in one process contend exactly like two
processes, which lets these tests run in a single process.
"""

from __future__ import annotations

import threading
from pathlib import Path

from write_like_me_mcp.leader import Leadership

#: Upper bound, in seconds, for a waiter to notice the lock was freed.
_ELECTION_TIMEOUT: float = 5.0


def test_only_one_process_can_lead(tmp_path: Path) -> None:
    lock = tmp_path / "leader.lock"
    first = Leadership(lock)
    second = Leadership(lock)
    try:
        assert first.try_acquire() is True
        assert first.is_leader is True
        assert second.try_acquire() is False
        assert second.is_leader is False
    finally:
        first.release()
        second.release()


def test_waiting_follower_is_elected_when_leader_exits(tmp_path: Path) -> None:
    lock = tmp_path / "leader.lock"
    leader = Leadership(lock)
    follower = Leadership(lock)
    elected = threading.Event()
    try:
        assert leader.try_acquire() is True
        follower.wait_in_background(elected.set)
        assert not elected.wait(0.3), "follower must not lead while the leader lives"

        leader.release()

        assert elected.wait(_ELECTION_TIMEOUT), "follower never took over"
        assert follower.is_leader is True
    finally:
        leader.release()
        follower.release()


def test_released_waiter_does_not_take_over(tmp_path: Path) -> None:
    """A follower that shut down before the leader left must not become leader."""
    lock = tmp_path / "leader.lock"
    leader = Leadership(lock)
    follower = Leadership(lock)
    elected = threading.Event()
    try:
        assert leader.try_acquire() is True
        follower.wait_in_background(elected.set)
        follower.release()
        leader.release()

        assert not elected.wait(0.5)
        assert follower.is_leader is False
        # The lock is free again for a new process.
        newcomer = Leadership(lock)
        try:
            assert newcomer.try_acquire() is True
        finally:
            newcomer.release()
    finally:
        leader.release()
        follower.release()
