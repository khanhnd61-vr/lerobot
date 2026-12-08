# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Asynchronous inference on top of :class:`~lerobot.vla_cpp.client.VlaCppClient`.

The synchronous client stops the control loop for a whole round trip every time its
queue runs dry. This module moves the round trip to a worker thread and keeps a
**timestep-aligned action queue**, the scheme of lerobot's own
:mod:`~lerobot.async_inference`: an observation is stamped with the timestep of the
last action executed, the chunk it produces covers that timestep onwards, and when
the chunk arrives the actions whose timesteps have already passed are dropped, the
ones that overlap the queue are blended with an aggregate function, and the rest are
appended. The robot keeps executing the old chunk while the new one is computed.

Only one request is in flight at a time, because the client's socket is REQ and the
server serves one model. Freshness comes from *when* the request is made: the control
loop offers an observation every tick and the worker takes one only when it is idle
and the queue has drained to ``chunk_size_threshold``, so the observation the model
sees is at most one tick old when it leaves.

With :class:`RtcSettings`, each request also carries **Real-Time Chunking** guidance
(see vla.cpp's ``docs/ASYNC.md``): the plan the robot is still executing goes along as
``prev_chunk``, aligned so that its row ``i`` is the action for the same timestep as
row ``i`` of the chunk being predicted, and the model continues it instead of starting
afresh. The rows sent are the server's own (:attr:`VlaCppClient.last_raw_chunk`),
because ``prev_chunk`` must be in the units the server replied in, which for the GR00T
archs is before the client un-normalizes them.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import vla_pb2
from .client import VlaCppClient

logger = logging.getLogger(__name__)

AggregateFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

#: How two chunks' actions for the same timestep are combined. Same names and
#: weights as :data:`lerobot.async_inference.configs.AGGREGATE_FUNCTIONS`; kept here
#: so the vla.cpp path needs neither torch tensors nor grpc.
AGGREGATE_FUNCTIONS: dict[str, AggregateFn] = {
    "weighted_average": lambda old, new: 0.3 * old + 0.7 * new,
    "latest_only": lambda old, new: new,
    "average": lambda old, new: 0.5 * old + 0.5 * new,
    "conservative": lambda old, new: 0.7 * old + 0.3 * new,
}

#: Consecutive failed round trips before the worker gives up and sets ``failed``.
MAX_CONSECUTIVE_FAILURES = 10


#: Round trips the automatic ``inference_delay`` looks back over.
RTC_LATENCY_WINDOW = 8

RTC_SCHEDULES = ("LINEAR", "EXP", "ONES", "ZEROS")


@dataclass
class RtcSettings:
    """Real-Time Chunking guidance for every request after the first of an episode.

    Args:
        execution_horizon: Rows over which the previous plan's pull fades out.
        max_guidance_weight: Cap on the guidance weight.
        schedule: One of :data:`RTC_SCHEDULES`.
        inference_delay: Rows of the new chunk held fully to the previous plan. ``None``
            derives it from the slowest of the last :data:`RTC_LATENCY_WINDOW` round
            trips: the steps executed while a reply is in flight, plus the stamp row.
    """

    execution_horizon: int = 10
    max_guidance_weight: float = 10.0
    schedule: str = "LINEAR"
    inference_delay: int | None = None

    def __post_init__(self):
        """Refuse values the server would reject or misread."""
        if self.schedule not in RTC_SCHEDULES:
            raise ValueError(f"rtc schedule must be one of {RTC_SCHEDULES}, got {self.schedule!r}")
        if self.execution_horizon < 1:
            raise ValueError(f"rtc execution_horizon must be >= 1, got {self.execution_horizon}")
        if not self.max_guidance_weight > 0:
            raise ValueError(f"rtc max_guidance_weight must be positive, got {self.max_guidance_weight}")
        if self.inference_delay is not None and self.inference_delay < 0:
            raise ValueError(f"rtc inference_delay must be >= 0, got {self.inference_delay}")


def get_aggregate_function(name: str) -> AggregateFn:
    """Look an aggregate function up by name."""
    if name not in AGGREGATE_FUNCTIONS:
        raise ValueError(
            f"unknown aggregate function {name!r}; expected one of {sorted(AGGREGATE_FUNCTIONS)}"
        )
    return AGGREGATE_FUNCTIONS[name]


class TimedActionQueue:
    """Actions keyed by the timestep they are meant for, oldest first.

    Thread-safe. ``latest_action`` is the timestep of the last action popped, -1
    before any was; it is what the next observation is stamped with. Each action can
    carry the server's raw row it came from, which :meth:`plan_from` hands back for
    Real-Time Chunking.
    """

    def __init__(self, aggregate_fn: AggregateFn):
        """Create an empty queue that blends overlapping actions with `aggregate_fn`."""
        self._aggregate_fn = aggregate_fn
        self._lock = threading.Lock()
        self._queue: deque[tuple[int, np.ndarray, np.ndarray | None]] = deque()
        self.latest_action = -1
        self._latest_raw: np.ndarray | None = None

    def __len__(self) -> int:
        """How many actions are queued."""
        with self._lock:
            return len(self._queue)

    def clear(self) -> None:
        """Drop everything and forget the last executed timestep."""
        with self._lock:
            self._queue.clear()
            self.latest_action = -1
            self._latest_raw = None

    def pop(self) -> np.ndarray | None:
        """The next action, or ``None`` when starved."""
        with self._lock:
            if not self._queue:
                return None
            timestep, action, raw = self._queue.popleft()
            self.latest_action = timestep
            self._latest_raw = raw
            return action

    def peek_timesteps(self) -> list[int]:
        """The queued timesteps, oldest first, without popping anything."""
        with self._lock:
            return [t for t, _, _ in self._queue]

    def plan_from(self, timestep: int, max_rows: int) -> np.ndarray | None:
        """The raw rows of the current plan for ``timestep``, ``timestep + 1``, ...

        Starts at the last action popped when that is ``timestep`` (it is, for the
        stamp of an observation offered now) and continues through the queue, stopping
        at the first gap, at a row without a raw counterpart, or after `max_rows`.
        ``None`` when there is no such row.
        """
        with self._lock:
            rows: list[np.ndarray] = []
            expected = timestep
            if self.latest_action == timestep and self._latest_raw is not None:
                rows.append(self._latest_raw)
                expected += 1
            for t, _, raw in self._queue:
                if len(rows) >= max_rows or t != expected or raw is None:
                    break
                rows.append(raw)
                expected += 1
            return np.stack(rows[:max_rows]) if rows else None

    def merge(
        self, first_timestep: int, chunk: np.ndarray, raw: np.ndarray | None = None
    ) -> tuple[int, int, int]:
        """Fold a chunk whose row ``i`` is the action for ``first_timestep + i``.

        `raw`, when given, holds the server's rows the chunk was made from (same row
        count, any width); they are kept beside the actions for :meth:`plan_from`.
        Returns ``(dropped, blended, appended)``: rows already executed, rows that
        overlapped the queue and were aggregated, and rows added at the tail.
        """
        if raw is not None and len(raw) != len(chunk):
            raise ValueError(f"raw has {len(raw)} rows for a {len(chunk)}-row chunk")
        with self._lock:
            incoming = {
                first_timestep + i: (
                    np.asarray(row, dtype=np.float32),
                    None if raw is None else np.asarray(raw[i], dtype=np.float32),
                )
                for i, row in enumerate(chunk)
            }
            dropped = sum(1 for t in incoming if t <= self.latest_action)
            fresh = {t: v for t, v in incoming.items() if t > self.latest_action}

            merged: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
            blended = 0
            for t, old, old_raw in self._queue:
                if t <= self.latest_action:
                    continue
                if t in fresh:
                    new, new_raw = fresh.pop(t)
                    action = np.asarray(self._aggregate_fn(old, new), dtype=np.float32)
                    # The raw row follows the action: blended the same way when both
                    # sides have one, so plan_from returns what is actually queued.
                    if old_raw is not None and new_raw is not None:
                        new_raw = np.asarray(self._aggregate_fn(old_raw, new_raw), dtype=np.float32)
                    merged[t] = (action, new_raw)
                    blended += 1
                else:
                    merged[t] = (old, old_raw)
            appended = len(fresh)
            merged.update(fresh)

            self._queue = deque((t, a, w) for t, (a, w) in sorted(merged.items()))
            return dropped, blended, appended


class AsyncVlaCppClient:
    """A worker thread that keeps a :class:`TimedActionQueue` filled from a server.

    The control loop calls :meth:`pop_action` every tick and :meth:`offer` with a
    fresh observation whenever it has one; the worker takes an observation only when
    it is idle and the queue is at or below ``actions_per_chunk * chunk_size_threshold``
    entries, and merges each chunk back as it arrives. Preprocessing and the round trip
    both happen on the worker, so a tick costs the control thread nothing but the
    observation.

    The wrapped ``client`` is used from the worker thread only, which is what its
    one-socket design requires; do not call it from elsewhere while this is running.
    """

    def __init__(
        self,
        client: VlaCppClient,
        *,
        actions_per_chunk: int,
        chunk_size_threshold: float = 0.5,
        aggregate_fn: AggregateFn | str = "weighted_average",
        fps: float = 30.0,
        rtc: RtcSettings | None = None,
    ):
        """Wrap `client`; nothing runs until :meth:`start`.

        Args:
            client: The synchronous client whose `predict_chunk` does the round trip.
            actions_per_chunk: Rows of each chunk to keep; the rest are discarded.
            chunk_size_threshold: Fraction of `actions_per_chunk` at or below which the
                queue is refilled. Must exceed `latency * fps / actions_per_chunk`.
            aggregate_fn: A key of :data:`AGGREGATE_FUNCTIONS` or a callable blending
                the queued and the incoming action for one timestep.
            fps: Control rate: paces retries after a failed round trip and turns the
                measured latency into an RTC ``inference_delay``.
            rtc: Send Real-Time Chunking guidance with every request that has a plan
                to continue. Use it with ``aggregate_fn="latest_only"``: the new chunk
                already continues the old one, and blending would undo part of that.
        """
        if actions_per_chunk < 1:
            raise ValueError(f"actions_per_chunk must be >= 1, got {actions_per_chunk}")
        if not 0.0 <= chunk_size_threshold <= 1.0:
            raise ValueError(f"chunk_size_threshold must be in [0, 1], got {chunk_size_threshold}")
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self.client = client
        self.actions_per_chunk = actions_per_chunk
        self._effective_chunk_size = actions_per_chunk
        self.chunk_size_threshold = chunk_size_threshold
        self.aggregate_fn = (
            get_aggregate_function(aggregate_fn) if isinstance(aggregate_fn, str) else aggregate_fn
        )
        self.dt = 1.0 / fps
        self.fps = fps
        self.rtc = rtc
        self.queue = TimedActionQueue(self.aggregate_fn)

        self._cv = threading.Condition()
        self._pending: tuple[int, dict[str, Any], np.ndarray | None] | None = None
        self._in_flight = False
        self._stop = False
        self._thread: threading.Thread | None = None

        self.failed = False
        self.failure: BaseException | None = None
        self._consecutive_failures = 0
        self.queries = 0
        self.last_latency_ms = 0.0
        self.last_delay_steps = 0
        self.last_report = ""
        self._latencies_s: deque[float] = deque(maxlen=RTC_LATENCY_WINDOW)
        #: The guidance the last request carried, ``None`` if it carried none.
        self.last_rtc: Any | None = None

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> AsyncVlaCppClient:
        """Start the worker thread. Returns self so it can be chained."""
        if self._thread is not None:
            raise RuntimeError("already started")
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="vla-cpp-inference", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float | None = None) -> None:
        """Stop the worker. Waits for a round trip in progress, up to ``timeout``."""
        with self._cv:
            self._stop = True
            self._pending = None
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def reset(self) -> None:
        """Drop queued actions and any offered observation. Call between episodes."""
        with self._cv:
            self._pending = None
            self._effective_chunk_size = self.actions_per_chunk
        self.queue.clear()
        self.last_rtc = None

    def __enter__(self) -> AsyncVlaCppClient:
        """Start the worker for the duration of a `with` block."""
        return self.start()

    def __exit__(self, *_) -> None:
        """Stop the worker."""
        self.stop()

    # -- the control-loop side ----------------------------------------------

    @property
    def in_flight(self) -> bool:
        """True while a round trip is in progress on the worker."""
        with self._cv:
            return self._in_flight

    @property
    def qsize(self) -> int:
        """How many actions are queued."""
        return len(self.queue)

    def ready_to_send(self) -> bool:
        """True when an observation offered now would go out immediately."""
        with self._cv:
            if self._in_flight or self._pending is not None or self._stop or self.failed:
                return False
        return len(self.queue) <= self._effective_chunk_size * self.chunk_size_threshold

    def offer(self, observation: dict[str, Any]) -> bool:
        """Hand the worker an observation, stamped with the last executed timestep.

        Returns False, and does nothing, when a request is already in flight or the
        queue is still above the threshold. Call it every tick; it is cheap.
        """
        if not self.ready_to_send():
            return False
        with self._cv:
            if self._in_flight or self._pending is not None or self._stop or self.failed:
                return False
            timestep = max(self.queue.latest_action, 0)
            # Captured here, at the stamp, so the plan lines up with the chunk the
            # observation will produce even if more actions are popped before it leaves.
            plan = self.queue.plan_from(timestep, self._max_plan_rows()) if self.rtc else None
            self._pending = (timestep, observation, plan)
            self._in_flight = True
            self._cv.notify()
        return True

    def pop_action(self) -> np.ndarray | None:
        """The action for this tick, or ``None`` when the queue is empty."""
        return self.queue.pop()

    # -- the worker ---------------------------------------------------------

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    self._in_flight = False
                    return
                timestep, observation, plan = self._pending
                self._pending = None
            try:
                self._query(timestep, observation, plan)
                self._consecutive_failures = 0
            except Exception as e:  # noqa: BLE001 - the thread must report, not die
                self._consecutive_failures += 1
                logger.warning(
                    "vla.cpp query failed (%d/%d): %s",
                    self._consecutive_failures,
                    MAX_CONSECUTIVE_FAILURES,
                    e,
                )
                if self._consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    self.failure = e
                    self.failed = True
                    with self._cv:
                        self._in_flight = False
                    return
                time.sleep(min(0.5, self.dt))
            finally:
                with self._cv:
                    self._in_flight = False

    def _max_plan_rows(self) -> int:
        """``prev_chunk`` may not exceed the server's chunk size, known after one reply."""
        raw = self.client.last_raw_chunk
        return raw.shape[0] if raw is not None else self.actions_per_chunk

    def rtc_inference_delay(self) -> int:
        """Rows of the next chunk to hold to the plan.

        The stamp row plus the steps the slowest recent round trip lasted, or the
        configured value.
        """
        if self.rtc is None:
            return 0
        if self.rtc.inference_delay is not None:
            return self.rtc.inference_delay
        if not self._latencies_s:
            return 1
        return 1 + math.ceil(max(self._latencies_s) * self.fps)

    def _rtc_request(self, plan: np.ndarray | None) -> Any | None:
        if self.rtc is None or plan is None:
            return None
        msg = vla_pb2.RtcGuidance()
        msg.prev_chunk.extend(plan.reshape(-1).tolist())
        msg.inference_delay = min(self.rtc_inference_delay(), len(plan))
        msg.execution_horizon = min(self.rtc.execution_horizon, self._max_plan_rows())
        msg.max_guidance_weight = self.rtc.max_guidance_weight
        msg.schedule = vla_pb2.RtcGuidance.Schedule.Value(self.rtc.schedule)
        return msg

    def _query(self, timestep: int, observation: dict[str, Any], plan: np.ndarray | None = None) -> None:
        rtc = self._rtc_request(plan)
        started = time.perf_counter()
        chunk = self.client.predict_chunk(observation, rtc=rtc)
        chunk = chunk[: self.actions_per_chunk, : self.client.action_dim]
        if len(chunk) > 0:
            self._effective_chunk_size = len(chunk)
        latency = time.perf_counter() - started
        raw = self.client.last_raw_chunk
        raw = raw[: len(chunk)] if raw is not None and len(raw) >= len(chunk) else None
        dropped, blended, appended = self.queue.merge(timestep, chunk, raw)

        self.queries += 1
        self.last_rtc = rtc
        self._latencies_s.append(latency)
        self.last_latency_ms = latency * 1000.0
        self.last_delay_steps = max(0, self.queue.latest_action - timestep)
        response = self.client.last_response
        server_ms = response.latency_ms_total if response is not None else 0.0
        self.last_report = (
            f"query {self.queries} | obs t={timestep} | {self.last_latency_ms:.1f} ms round trip "
            f"({server_ms:.1f} ms server) | {self.last_delay_steps} steps elapsed | "
            f"{dropped} dropped, {blended} blended, {appended} appended | queue {len(self.queue)}"
        )
        if rtc is not None:
            self.last_report += f" | rtc {len(plan)} rows, delay {rtc.inference_delay}"
        logger.info(self.last_report)
