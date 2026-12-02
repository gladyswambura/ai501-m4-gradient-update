"""Gradient update audit service.

Request -> validate -> journal ("accepted") -> bounded queue -> worker
-> (retry with backoff+jitter on transient failure) -> apply SGD step under a lock
-> journal ("applied", with loss before/after and size of the change) -> JSON log.

Every applied update records what it changed, so a reviewer can replay the journal
from zero weights and check that the final weights match (verify_replay).
"""
import math
import queue
import random
import threading
import time
import uuid

from .journal import Journal
from .jsonlog import JsonLogger
from .model import loss, sgd_step
from .validation import ValidationError, validate


class TransientError(Exception):
    """Simulated temporary failure (stands in for a dropped message)."""


class UpdateService:
    def __init__(self, journal_path, n_features=4, lr=0.1, workers=4, queue_size=1000,
                 fail_rate=0.0, max_attempts=20, base_delay=0.001, max_delay=0.05,
                 fsync=True, logger=None, seed=None):
        self.path = journal_path
        self.n = n_features
        self.lr = lr
        self.fail_rate = fail_rate
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.log = logger or JsonLogger()
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._q = queue.Queue(maxsize=queue_size)   # bounded: a full queue makes senders wait
        self.stats = {"accepted": 0, "rejected": 0, "duplicates": 0, "applied": 0,
                      "retries": 0, "failed": 0, "errors": 0}
        self.latencies_us = []
        self.w = [0.0] * n_features
        self.b = 0.0
        self.seq = 0
        self._seen, self._applied, self._failed = set(), set(), set()

        pending = self._recover()
        self.journal = Journal(journal_path, fsync=fsync)
        self._threads = [threading.Thread(target=self._run, daemon=True) for _ in range(workers)]
        for t in self._threads:
            t.start()
        for rid, x, y in pending:
            self._q.put(("recovered", rid, x, y, time.perf_counter()))

    # ---------- recovery ----------
    def _recover(self):
        examples, applied = {}, {}
        for r in Journal.read_all(self.path):
            t = r.get("t")
            if t == "accepted":
                examples[r["id"]] = (r["x"], r["y"])
            elif t == "applied":
                applied[r["seq"]] = r
            elif t == "failed":
                self._failed.add(r["id"])
        self._seen = set(examples)
        if applied:
            self.seq = max(applied)
            last = applied[self.seq]
            self.w, self.b = list(last["w"]), last["b"]
        self._applied = {r["id"] for r in applied.values()}
        return [(i, x, y) for i, (x, y) in examples.items()
                if i not in self._applied and i not in self._failed]

    # ---------- public API ----------
    def submit(self, payload):
        t0 = time.perf_counter()
        trace = uuid.uuid4().hex[:16]
        try:
            rid, x, y = validate(payload, self.n)
        except ValidationError as e:
            self._inc("rejected")
            self.log.log("submit", trace, self._us(t0), "REJECTED", reason=str(e))
            raise
        with self._lock:
            if rid in self._seen:
                self.stats["duplicates"] += 1
                dup = True
            else:
                self._seen.add(rid)
                dup = False
        if dup:
            self.log.log("submit", trace, self._us(t0), "DUPLICATE", id=rid)
            return "duplicate"
        self.journal.append({"t": "accepted", "id": rid, "x": x, "y": y})   # write first
        self._inc("accepted")
        self._q.put((trace, rid, x, y, t0))                                 # blocks if full
        self.log.log("submit", trace, self._us(t0), "ACCEPTED", id=rid)
        return "accepted"

    def drain(self):
        self._q.join()

    def stop(self):
        self.drain()
        for _ in self._threads:
            self._q.put(None)
        for t in self._threads:
            t.join()
        self.journal.close()
        self.log.flush()

    def snapshot(self):
        with self._lock:
            return {"w": list(self.w), "b": self.b, "seq": self.seq, "stats": dict(self.stats)}

    def lost(self):
        """Accepted requests that are neither applied nor recorded as failed."""
        with self._lock:
            return len(self._seen - self._applied - self._failed)

    def verify_replay(self):
        """Replay the journal from zero weights. Returns the largest gap to the live weights."""
        records = Journal.read_all(self.path)
        ex = {r["id"]: (r["x"], r["y"]) for r in records if r.get("t") == "accepted"}
        applied = sorted((r for r in records if r.get("t") == "applied"), key=lambda r: r["seq"])
        w, b = [0.0] * self.n, 0.0
        for r in applied:
            x, y = ex[r["id"]]
            w, b = sgd_step(w, b, x, y, r["lr"])
        with self._lock:
            gap = max([abs(a - c) for a, c in zip(w, self.w)] + [abs(b - self.b)])
        return {"ok": gap <= 1e-12, "max_gap": gap, "updates": len(applied)}

    # ---------- internals ----------
    @staticmethod
    def _us(t0):
        return (time.perf_counter() - t0) * 1e6

    def _inc(self, key, n=1):
        with self._lock:
            self.stats[key] += n

    def _run(self):
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                try:
                    self._process(item)
                except Exception as e:                 # never let a worker die silently
                    self._inc("errors")
                    self.log.log("worker", item[0], 0, "ERROR", error=repr(e))
            finally:
                self._q.task_done()

    def _process(self, item):
        trace, rid, x, y, t0 = item
        prev = self.base_delay
        for attempt in range(1, self.max_attempts + 1):
            try:
                if self._rng.random() < self.fail_rate:
                    raise TransientError("simulated failure")
                self._apply(trace, rid, x, y, t0, attempt)
                return
            except TransientError:
                self._inc("retries")
                # decorrelated jitter: sleep = min(cap, random(base, prev * 3))
                prev = min(self.max_delay, self._rng.uniform(self.base_delay, max(prev * 3, self.base_delay)))
                time.sleep(prev)
        self._inc("failed")
        with self._lock:
            self._failed.add(rid)
        self.journal.append({"t": "failed", "id": rid})
        self.log.log("apply", trace, self._us(t0), "FAILED", id=rid, attempts=self.max_attempts)

    def _apply(self, trace, rid, x, y, t0, attempt):
        with self._lock:                                # one update at a time
            if rid in self._applied:
                return
            lb = loss(self.w, self.b, x, y)
            nw, nb = sgd_step(self.w, self.b, x, y, self.lr)
            la = loss(nw, nb, x, y)
            delta = math.sqrt(sum((a - c) ** 2 for a, c in zip(nw, self.w)) + (nb - self.b) ** 2)
            seq = self.seq + 1
            self.journal.append({"t": "applied", "seq": seq, "id": rid, "lr": self.lr,
                                 "loss_before": lb, "loss_after": la, "delta_norm": delta,
                                 "w": nw, "b": nb})     # durable before visible
            self.w, self.b, self.seq = nw, nb, seq
            self._applied.add(rid)
            self.stats["applied"] += 1
            lat = self._us(t0)
            self.latencies_us.append(lat)
        self.log.log("apply", trace, lat, "APPLIED", id=rid, seq=seq, attempt=attempt,
                     loss_before=round(lb, 6), loss_after=round(la, 6), delta_norm=round(delta, 6))
