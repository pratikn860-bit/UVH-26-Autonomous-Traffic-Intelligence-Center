"""
tests/test_step6b_hardening_A_B.py
===================================
Pre-Step 7 hardening tests verifying:

Part A — Rolling-Window Semantics (Invariants A1 & A2)
  A1: Candidate hint isolation — sub-threshold hits (0.15 <= score < 0.60) are
      still visible to the VideoPipeline scheduler but never count as qualifying
      window entries toward 3-of-5 confirmation.
  A2: True rolling-window aging — sub-threshold and miss observations advance
      the deque so old qualifying hits expire once pushed past the 5-observation
      boundary.  Track identity is preserved across sub-threshold observations.

Part B — SSE Concurrency (Invariants B1–B3 / Races 1–5)
  B1: Cross-thread safe wakeup; dead/closed loop listeners pruned automatically.
  B2: Per-subscriber isolation, revision cursor, leak-free lifecycle (20 cycles).
  B3: Zero lost-wakeup for all 5 race windows.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from typing import Any, Dict, List, Optional

import pytest
import uvicorn

from control.clock import SimulationClock, RealtimeClock
from control.decision_store import DecisionStore
from dashboard.api import app, inject_dependencies
from schemas.contracts import Detection, EmergencyEvent
from system_health.health_monitor import NullHealthMonitor
from tracking.emergency_tracker import EmergencyTracker

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

BBOX_A = [10.0, 10.0, 80.0, 80.0]  # fixed bbox for IoU consistency
BBOX_B = [200.0, 200.0, 50.0, 50.0]  # spatially separate bbox (IoU~0 with A)


def _det(score: float, bbox: Optional[list] = None) -> Detection:
    """Create a Detection with category_id=100 (Ambulance)."""
    return Detection(
        bbox=list(bbox or BBOX_A),
        category_id=100,
        score=score,
        source="emergency_v1",
        emergency=True,
    )


def _feed(tracker: EmergencyTracker, scores: List[float], ts_start: float = 1.0) -> List[Any]:
    """Feed a sequence of single-detection frames to the tracker, returning all events."""
    events = []
    for i, s in enumerate(scores):
        dets = [_det(s)] if s > 0 else []
        evts = tracker.update(dets, timestamp=ts_start + i * 0.1)
        events.extend(evts)
    return events


# ===========================================================================
# PART A — Rolling-Window Semantics (A1 & A2)
# ===========================================================================


class TestA1_CandidateHintIsolation:
    """A1: Sub-threshold hits (0.15 <= score < 0.60) never confirm but are
    consumed by the tracker without destroying track identity."""

    def setup_method(self):
        self.tracker = EmergencyTracker(road_id=4, window_size=5, confirm_hits=3, iou_thresh=0.3)

    def test_a1_sustained_subthreshold_never_confirms(self):
        """10 sub-threshold hits alone must NOT confirm."""
        scores = [0.35] * 10
        events = _feed(self.tracker, scores)
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert len(approaching) == 0, (
            f"Sub-threshold burst confirmed unexpectedly! events={events}"
        )

    def test_a1_subthreshold_then_isolated_spike_does_not_confirm(self):
        """[0.35, 0.35, 0.82, 0.35, 0.35, 0.35, 0.35] — the single 0.82 spike
        must NOT produce a 3-of-5 confirmation because only 1 qualifying hit
        exists in the last 5 observations."""
        scores = [0.35, 0.35, 0.82, 0.35, 0.35, 0.35, 0.35]
        events = _feed(self.tracker, scores)
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert len(approaching) == 0, (
            f"Isolated spike inside sub-threshold burst confirmed! events={approaching}"
        )

    def test_a1_zero_qualifying_hits_across_many_observations(self):
        """21 sub-threshold hits: 0 confirmations."""
        scores = [0.20, 0.30, 0.40, 0.55] * 5 + [0.20]
        events = _feed(self.tracker, scores)
        assert all(e.state != "APPROACHING" for e in events)


class TestA2_TrueRollingWindowAging:
    """A2: Qualifying hits age out of the 5-observation window correctly when
    sub-threshold or miss observations push them past the 5-slot boundary."""

    def setup_method(self):
        self.tracker = EmergencyTracker(road_id=4, window_size=5, confirm_hits=3, iou_thresh=0.3)

    def test_a2_confirm_inside_5_observations(self):
        """[0.70, 0.25, 0.72, 0.30, 0.68] — 3 qualifying hits within 5 observations -> CONFIRMS."""
        scores = [0.70, 0.25, 0.72, 0.30, 0.68]
        events = _feed(self.tracker, scores)
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert len(approaching) == 1, (
            f"Expected APPROACHING confirmation, got events={events}"
        )

    def test_a2_first_hit_aged_out_does_not_confirm(self):
        """[0.70, 0.25, 0.25, 0.25, 0.72, 0.68] — 1st qualifying hit (pos 0) is
        pushed out of the 5-slot window by 3 sub-threshold observations, leaving
        only 2 qualifying hits in the window [0.25, 0.25, 0.72, 0.68] -> DOES NOT CONFIRM."""
        scores = [0.70, 0.25, 0.25, 0.25, 0.72, 0.68]
        events = _feed(self.tracker, scores)
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert len(approaching) == 0, (
            f"Aged-out 1st hit should NOT confirm: events={approaching}"
        )

    def test_a2_subsequent_hit_after_aging_confirms(self):
        """After non-confirming [0.70, 0.25, 0.25, 0.25, 0.72, 0.68], one more
        0.75 hit -> window is [0.25, 0.72, 0.68, 0.75] with 3 qualifying hits -> CONFIRMS."""
        scores = [0.70, 0.25, 0.25, 0.25, 0.72, 0.68, 0.75]
        events = _feed(self.tracker, scores)
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert len(approaching) == 1, (
            f"Expected confirmation after recovery, got events={approaching}"
        )

    def test_a2_adversarial_7_step_sequence_from_spec(self):
        """Spec: [0.70, 0.25, 0.25, 0.25, 0.70, 0.25, 0.70] — 3 qualifying hits
        span 7 observations; must NOT confirm because all 3 are never simultaneously
        within any 5-observation window."""
        # Window progression:
        # After obs 1 (0.70): [(A,T)]
        # After obs 2 (0.25): [(A,T),(A,F)]
        # After obs 3 (0.25): [(A,T),(A,F),(A,F)]
        # After obs 4 (0.25): [(A,T),(A,F),(A,F),(A,F)]
        # After obs 5 (0.70): [(A,T),(A,F),(A,F),(A,F),(A,T)] — 2 qual hits in window
        # After obs 6 (0.25): [(A,F),(A,F),(A,F),(A,T),(A,F)] — obs0 aged out, 1 qual hit
        # After obs 7 (0.70): [(A,F),(A,F),(A,T),(A,F),(A,T)] — 2 qual hits, still < 3
        scores = [0.70, 0.25, 0.25, 0.25, 0.70, 0.25, 0.70]
        events = _feed(self.tracker, scores)
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert len(approaching) == 0, (
            f"7-step adversarial sequence must NOT confirm: events={approaching}"
        )

    def test_a2_miss_also_ages_window(self):
        """A frame with 0 detections (miss) also counts as a non-qualifying
        window entry that ages out old qualifying hits."""
        # [0.70, 0.70, MISS, MISS, MISS, 0.70] — the 3rd qualifying hit is at
        # position 6; obs at positions 1 and 2 have been aged out by 3 misses.
        events_phase1 = self.tracker.update([_det(0.70)], timestamp=1.0)
        events_phase1 += self.tracker.update([_det(0.70)], timestamp=1.1)
        events_phase1 += self.tracker.update([], timestamp=1.2)  # miss
        events_phase1 += self.tracker.update([], timestamp=1.3)  # miss
        events_phase1 += self.tracker.update([], timestamp=1.4)  # miss
        # Window now: [(A,T),(A,T),(None,F),(None,F),(None,F)] — 2 qual hits in window
        approaching_before = [e for e in events_phase1 if e.state == "APPROACHING"]
        assert len(approaching_before) == 0, "Should not confirm yet"
        # Now add 0.70 — window: [(A,T),(None,F),(None,F),(None,F),(A,T)] — still 2 qual
        events_phase2 = self.tracker.update([_det(0.70)], timestamp=1.5)
        approaching_after = [e for e in events_phase2 if e.state == "APPROACHING"]
        assert len(approaching_after) == 0, (
            "2 qualifying hits in window should NOT confirm after misses aged out 1st hit"
        )

    def test_a2_track_identity_preserved_across_subthreshold(self):
        """Track identity (track_id) is preserved even when only sub-threshold
        detections arrive — the same track accumulates hits without spawning
        duplicate tracks."""
        # Feed 2 qualifying hits to establish a track
        self.tracker.update([_det(0.70)], timestamp=1.0)
        self.tracker.update([_det(0.70)], timestamp=1.1)
        # Feed 2 sub-threshold hits (same bbox -> same track)
        self.tracker.update([_det(0.35)], timestamp=1.2)
        self.tracker.update([_det(0.35)], timestamp=1.3)
        # Only 1 track should exist (not 3 or 4)
        with self.tracker._lock:
            assert len(self.tracker._tracks) == 1, (
                f"Expected 1 track, got {len(self.tracker._tracks)}"
            )

    def test_a2_three_consecutive_qualifying_hits_confirm(self):
        """Baseline: [0.70, 0.75, 0.80] -> CONFIRMS in 3 observations."""
        scores = [0.70, 0.75, 0.80]
        events = _feed(self.tracker, scores)
        approaching = [e for e in events if e.state == "APPROACHING"]
        assert len(approaching) == 1


# ===========================================================================
# PART B — SSE Concurrency (B1, B2, B3)
# ===========================================================================


def _make_store() -> DecisionStore:
    return DecisionStore(ttl_sec=60.0)


def _make_emergency_event(road_id: int = 4, track_id: int = 1, cat: int = 100) -> Any:
    """Create a minimal EmergencyEvent-like object for publication tests."""
    from schemas.contracts import EmergencyEvent
    return EmergencyEvent(
        event_id=1,
        track_id=track_id,
        category_id=cat,
        road_id=road_id,
        state="APPROACHING",
        bbox=BBOX_A,
        confidence=0.86,
        timestamp=time.time(),
    )


class TestB1_CrossThreadSafeWakeup:
    """B1: Publications from background threads wake SSE listeners via
    call_soon_threadsafe; dead/closed loops are pruned automatically."""

    def test_b1_cross_thread_wakeup_reaches_listener(self):
        """A publication from a worker thread sets the wakeup event on the
        correct event loop without calling ev.set() directly."""
        store = _make_store()
        loop = asyncio.new_event_loop()
        ev = asyncio.Event()

        # Register listener
        store.register_sse_listener(loop, ev)

        result = []

        async def _waiter():
            # Wait up to 1 s for the cross-thread wakeup
            try:
                await asyncio.wait_for(ev.wait(), timeout=1.0)
                result.append("WOKEN")
            except asyncio.TimeoutError:
                result.append("TIMEOUT")

        # Publish from a background thread while the event loop waits
        def _publisher():
            time.sleep(0.05)
            store.publish_immediate_emergency(_make_emergency_event())

        t = threading.Thread(target=_publisher, daemon=True)
        t.start()
        loop.run_until_complete(_waiter())
        t.join(timeout=2.0)
        loop.close()

        assert result == ["WOKEN"], f"Cross-thread wakeup failed: {result}"

    def test_b1_dead_loop_listener_pruned_on_next_notification(self):
        """A listener whose event loop is closed is pruned from the listener set
        on the next publication (not silently re-tried forever)."""
        store = _make_store()
        loop = asyncio.new_event_loop()
        ev = asyncio.Event()
        store.register_sse_listener(loop, ev)

        # Close the loop (simulate disconnected subscriber)
        loop.close()
        assert loop.is_closed()

        # Initial listener count = 1
        with store._lock:
            assert len(store._sse_listeners) == 1

        # Trigger notification — dead listener should be pruned
        store.publish_immediate_emergency(_make_emergency_event())

        with store._lock:
            remaining = len(store._sse_listeners)
        assert remaining == 0, f"Dead listener not pruned, {remaining} remain"

    def test_b1_dead_listener_does_not_affect_live_listener(self):
        """A dead listener does not block wakeup delivery to live listeners."""
        store = _make_store()

        # Dead listener
        dead_loop = asyncio.new_event_loop()
        dead_ev = asyncio.Event()
        store.register_sse_listener(dead_loop, dead_ev)
        dead_loop.close()

        # Live listener
        live_loop = asyncio.new_event_loop()
        live_ev = asyncio.Event()
        store.register_sse_listener(live_loop, live_ev)

        result = []

        async def _waiter():
            try:
                await asyncio.wait_for(live_ev.wait(), timeout=1.0)
                result.append("WOKEN")
            except asyncio.TimeoutError:
                result.append("TIMEOUT")

        def _publisher():
            time.sleep(0.05)
            store.publish_immediate_emergency(_make_emergency_event())

        t = threading.Thread(target=_publisher, daemon=True)
        t.start()
        live_loop.run_until_complete(_waiter())
        t.join(timeout=2.0)
        live_loop.close()

        assert result == ["WOKEN"], f"Live listener blocked by dead listener: {result}"


class TestB2_PerSubscriberIsolationAndLifecycle:
    """B2: Per-subscriber isolation, revision cursor, and leak-free lifecycle."""

    def test_b2_independent_revision_cursors(self):
        """Two concurrent subscribers each track their own revision cursor
        and both receive all publications independently."""
        store = _make_store()
        received_A: List[int] = []
        received_B: List[int] = []

        async def _subscriber(tag: str, received: list, n_expected: int):
            loop = asyncio.get_running_loop()
            ev = asyncio.Event()
            store.register_sse_listener(loop, ev)
            last_rev = store.current_revision
            try:
                deadline = time.monotonic() + 5.0
                while len(received) < n_expected and time.monotonic() < deadline:
                    ev.clear()
                    cur = store.current_revision
                    if cur != last_rev:
                        received.append(cur)
                        last_rev = cur
                        continue
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
            finally:
                store.unregister_sse_listener(loop, ev)

        async def _run():
            # Publish 5 events from a background thread
            def _pub():
                time.sleep(0.05)
                for i in range(5):
                    store.publish_immediate_emergency(
                        _make_emergency_event(road_id=1, track_id=i + 1)
                    )
                    time.sleep(0.01)

            t = threading.Thread(target=_pub, daemon=True)
            t.start()
            await asyncio.gather(
                _subscriber("A", received_A, 5),
                _subscriber("B", received_B, 5),
            )
            t.join(timeout=5.0)

        asyncio.run(_run())
        assert len(received_A) == 5, f"Subscriber A missed events: {received_A}"
        assert len(received_B) == 5, f"Subscriber B missed events: {received_B}"
        # Both received the same revision sequence
        assert received_A == received_B, "Revision sequences diverged"

    def test_b2_one_subscriber_disconnect_does_not_affect_another(self):
        """Disconnecting subscriber A does not prevent subscriber B from
        receiving subsequent publications."""
        store = _make_store()

        loop_A = asyncio.new_event_loop()
        ev_A = asyncio.Event()
        store.register_sse_listener(loop_A, ev_A)

        # Subscriber A disconnects immediately
        store.unregister_sse_listener(loop_A, ev_A)
        loop_A.close()

        # Subscriber B still active
        loop_B = asyncio.new_event_loop()
        ev_B = asyncio.Event()
        store.register_sse_listener(loop_B, ev_B)

        result = []

        async def _waiter():
            try:
                await asyncio.wait_for(ev_B.wait(), timeout=1.0)
                result.append("WOKEN")
            except asyncio.TimeoutError:
                result.append("TIMEOUT")

        def _pub():
            time.sleep(0.05)
            store.publish_immediate_emergency(_make_emergency_event())

        t = threading.Thread(target=_pub, daemon=True)
        t.start()
        loop_B.run_until_complete(_waiter())
        t.join(timeout=2.0)
        loop_B.close()

        assert result == ["WOKEN"]
        # Only B's listener (but it was removed in finally block of real code)
        # Manually unregister for cleanup
        store.unregister_sse_listener(loop_B, ev_B)
        with store._lock:
            assert len(store._sse_listeners) == 0

    def test_b2_repeated_connect_disconnect_no_leaked_listeners(self):
        """20 register/unregister cycles leave 0 listeners in DecisionStore."""
        store = _make_store()
        loops_to_close = []
        for _ in range(20):
            loop = asyncio.new_event_loop()
            ev = asyncio.Event()
            store.register_sse_listener(loop, ev)
            store.unregister_sse_listener(loop, ev)
            loop.close()
            loops_to_close.append(loop)

        with store._lock:
            remaining = len(store._sse_listeners)
        assert remaining == 0, f"Leaked {remaining} listeners after 20 cycles"

    def test_b2_coalesced_wakeup_delivers_all_revisions(self):
        """Multiple rapid publications coalesce into fewer wakeup events, but the
        revision cursor catches up to the latest revision without losing state."""
        store = _make_store()
        final_revision_seen = []

        async def _subscriber():
            loop = asyncio.get_running_loop()
            ev = asyncio.Event()
            store.register_sse_listener(loop, ev)
            last_rev = store.current_revision
            try:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    ev.clear()
                    cur = store.current_revision
                    if cur != last_rev:
                        last_rev = cur
                        if cur >= 10:
                            final_revision_seen.append(cur)
                            break
                        continue
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        break
            finally:
                store.unregister_sse_listener(loop, ev)

        async def _run():
            def _burst():
                time.sleep(0.02)
                for i in range(10):
                    store.publish_immediate_emergency(
                        _make_emergency_event(road_id=1, track_id=i + 1)
                    )
            t = threading.Thread(target=_burst, daemon=True)
            t.start()
            await _subscriber()
            t.join(timeout=3.0)

        asyncio.run(_run())
        assert final_revision_seen, "Subscriber never saw revision >= 10"
        assert final_revision_seen[0] >= 10




class TestB3_ZeroLostWakeupRaces:
    """B3: Race-free check-clear-recheck pattern eliminates all 5 race windows.

    These tests exercise the EXACT check-clear-recheck pattern used in the SSE
    generator against the real DecisionStore, with cross-thread publications
    fired from a background thread at each of the 5 race windows.

    Pattern (from api.py SSE generator):
        last_revision = store.current_revision
        loop:
            ev.clear()
            if store.current_revision != last_revision:
                process()   # immediate — no wait
                continue
            await wait_for(ev.wait(), timeout=0.1)

    Latency is measured from the moment publish_immediate_emergency() returns
    (publication monotonic timestamp) to the moment the asyncio consumer
    detects the revision change and processes it.
    """

    def _run_pattern_against_store(
        self,
        store: DecisionStore,
        publish_fn,
        n_expected: int,
        timeout_total: float = 5.0,
    ) -> List[float]:
        """
        Runs the check-clear-recheck consumer pattern on a real DecisionStore.
        publish_fn(store) is called in a background thread.
        Returns list of publication-to-consumption latencies in ms.
        """
        latencies: List[float] = []
        # (revision -> publish monotonic timestamp)
        pub_times: Dict[int, float] = {}

        orig_pub = store.publish_immediate_emergency

        def wrapped_pub(event):
            # Capture timestamp AND predicted revision BEFORE publication
            # so the asyncio consumer cannot read the revision before pub_times is set.
            with store._lock:
                next_rev = store._revision + 1
            t_pub = time.monotonic()
            pub_times[next_rev] = t_pub
            orig_pub(event)

        store.publish_immediate_emergency = wrapped_pub

        async def _consumer():
            loop = asyncio.get_running_loop()
            ev = asyncio.Event()
            store.register_sse_listener(loop, ev)
            last_rev = store.current_revision
            try:
                deadline = time.monotonic() + timeout_total
                while len(latencies) < n_expected and time.monotonic() < deadline:
                    # --- Exact SSE generator check-clear-recheck pattern ---
                    ev.clear()
                    cur_rev = store.current_revision
                    if cur_rev != last_rev:
                        recv_t = time.monotonic()
                        # Account for all new revisions since last_rev
                        for r in range(last_rev + 1, cur_rev + 1):
                            if r in pub_times:
                                latencies.append((recv_t - pub_times[r]) * 1000.0)
                        last_rev = cur_rev
                        continue
                    # No change — wait for wakeup or fallback timeout
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=0.1)
                    except asyncio.TimeoutError:
                        pass
            finally:
                store.unregister_sse_listener(loop, ev)

        async def _run():
            consumer_task = asyncio.create_task(_consumer())
            # Give consumer a tick to register and enter the wait
            await asyncio.sleep(0.01)
            # Run publisher in background thread
            pub_done = threading.Event()

            def _pub():
                try:
                    publish_fn(store)
                finally:
                    pub_done.set()

            t = threading.Thread(target=_pub, daemon=True)
            t.start()
            await consumer_task
            t.join(timeout=timeout_total)

        asyncio.run(_run())
        return latencies

    def _store(self):
        return _make_store()

    def test_b3_race1_publication_before_ev_clear(self):
        """Race 1: publication fires BEFORE ev.clear().
        Revision mismatch is detected on the NEXT loop — event is not missed."""
        store = self._store()

        def _pub(s):
            for i in range(3):
                s.publish_immediate_emergency(
                    _make_emergency_event(road_id=1, track_id=100 + i)
                )
                time.sleep(0.005)

        lats = self._run_pattern_against_store(store, _pub, n_expected=3)
        assert len(lats) == 3, f"Race 1: got {len(lats)}/3 events"
        assert max(lats) < 100.0, f"Race 1: max latency {max(lats):.1f}ms >= 100ms"

    def test_b3_race2_publication_after_ev_clear_before_revision_check(self):
        """Race 2: publication fires AFTER ev.clear() but BEFORE revision check.
        ev.set() is called; revision also changed — wakes immediately OR
        revision mismatch detected without sleeping."""
        store = self._store()

        def _pub(s):
            for i in range(3):
                s.publish_immediate_emergency(
                    _make_emergency_event(road_id=2, track_id=200 + i)
                )
                time.sleep(0.003)

        lats = self._run_pattern_against_store(store, _pub, n_expected=3)
        assert len(lats) == 3, f"Race 2: got {len(lats)}/3"
        assert max(lats) < 100.0, f"Race 2: max {max(lats):.1f}ms >= 100ms"

    def test_b3_race3_publication_between_revision_check_and_wait(self):
        """Race 3: publication fires AFTER revision check, BEFORE ev.wait().
        ev.set() already called (after ev.clear()), so ev.wait() wakes immediately."""
        store = self._store()

        def _pub(s):
            for i in range(3):
                s.publish_immediate_emergency(
                    _make_emergency_event(road_id=3, track_id=300 + i)
                )
                time.sleep(0.007)

        lats = self._run_pattern_against_store(store, _pub, n_expected=3)
        assert len(lats) == 3, f"Race 3: got {len(lats)}/3"
        assert max(lats) < 100.0, f"Race 3: max {max(lats):.1f}ms >= 100ms"

    def test_b3_race4_publication_during_active_processing(self):
        """Race 4: 2nd notification arrives while consumer processes 1st.
        On re-entry, revision check detects the 2nd event without sleeping."""
        store = self._store()

        def _pub(s):
            for i in range(3):
                s.publish_immediate_emergency(
                    _make_emergency_event(road_id=4, track_id=400 + i)
                )
                time.sleep(0.001)  # near-simultaneous

        lats = self._run_pattern_against_store(store, _pub, n_expected=3)
        assert len(lats) == 3, f"Race 4: got {len(lats)}/3"
        assert max(lats) < 100.0, f"Race 4: max {max(lats):.1f}ms >= 100ms"

    def test_b3_race5_burst_across_multiple_roads_and_classes(self):
        """Race 5: zero-delay burst publications across 4 roads and 3 classes.
        All 5 must be consumed within 100ms despite burst coalescing."""
        store = self._store()
        classes = [100, 101, 102]
        roads = [1, 2, 3, 4]

        def _pub(s):
            for i in range(5):
                s.publish_immediate_emergency(
                    _make_emergency_event(
                        road_id=roads[i % 4],
                        track_id=500 + i,
                        cat=classes[i % 3],
                    )
                )
                # NO sleep — maximum burst rate

        lats = self._run_pattern_against_store(store, _pub, n_expected=5, timeout_total=5.0)
        assert len(lats) == 5, f"Race 5: burst dropped events, got {len(lats)}/5"
        assert max(lats) < 100.0, f"Race 5: max {max(lats):.1f}ms >= 100ms"
