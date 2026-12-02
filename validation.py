"""Structured JSON logs: ISO-8601 UTC timestamp, trace id, latency in microseconds, status."""
import json
import sys
import threading
from datetime import datetime, timezone


class JsonLogger:
    def __init__(self, stream=None):
        self.stream = stream if stream is not None else sys.stdout
        self._lock = threading.Lock()

    def log(self, event, trace_id, latency_us, status, **extra):
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "trace_id": trace_id,
            "latency_us": int(latency_us),
            "status": status,
        }
        rec.update(extra)
        line = json.dumps(rec)
        with self._lock:
            self.stream.write(line + "\n")

    def flush(self):
        with self._lock:
            self.stream.flush()
