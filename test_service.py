"""Append-only write-ahead journal. One JSON record per line."""
import json
import os
import threading


class Journal:
    def __init__(self, path, fsync=True):
        self.path = path
        self.fsync = fsync
        self._lock = threading.Lock()
        self._f = open(path, "a", encoding="utf-8")

    def append(self, record):
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self._lock:
            self._f.write(line)
            self._f.flush()                      # survives a program crash
            if self.fsync:
                os.fsync(self._f.fileno())       # survives a power cut (slower)

    def close(self):
        with self._lock:
            if not self._f.closed:
                self._f.close()

    @staticmethod
    def read_all(path):
        """Read every complete record. A torn last line (crash mid-write) is skipped."""
        records = []
        if not os.path.exists(path):
            return records
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records
