import io
import json
import random
import pytest
from app.journal import Journal
from app.jsonlog import JsonLogger
from app.service import UpdateService
from app.validation import ValidationError


def payloads(n, seed=3):
    r = random.Random(seed)
    return [{"id": f"r{i}", "x": [r.uniform(-1, 1) for _ in range(4)], "y": r.randint(0, 1)}
            for i in range(n)]


def make(tmp_path, quiet, **kw):
    kw.setdefault("base_delay", 0.0)
    kw.setdefault("fsync", False)
    return UpdateService(str(tmp_path / "j"), logger=quiet, **kw)


def test_all_applied_and_replay_matches_with_many_workers(tmp_path, quiet):
    svc = make(tmp_path, quiet, workers=8)
    for p in payloads(300):
        assert svc.submit(p) == "accepted"
    svc.drain()
    s = svc.snapshot()
    assert s["stats"]["applied"] == 300 and s["seq"] == 300 and svc.lost() == 0
    rep = svc.verify_replay()
    assert rep["ok"] and rep["updates"] == 300
    svc.stop()


def test_duplicate_is_stored_once(tmp_path, quiet):
    svc = make(tmp_path, quiet)
    p = payloads(1)[0]
    assert svc.submit(p) == "accepted"
    assert svc.submit(p) == "duplicate"
    svc.drain()
    assert svc.snapshot()["stats"]["applied"] == 1
    assert svc.snapshot()["stats"]["duplicates"] == 1
    svc.stop()


def test_invalid_is_rejected_and_not_journaled(tmp_path, quiet):
    svc = make(tmp_path, quiet)
    with pytest.raises(ValidationError):
        svc.submit({"id": "x", "x": [1], "y": 1})
    svc.stop()
    assert Journal.read_all(str(tmp_path / "j")) == []


def test_30_percent_failures_lose_nothing(tmp_path, quiet):
    svc = make(tmp_path, quiet, fail_rate=0.3, seed=5, workers=8)
    for p in payloads(500):
        svc.submit(p)
    svc.drain()
    st = svc.snapshot()["stats"]
    assert st["applied"] == 500 and st["failed"] == 0 and svc.lost() == 0
    assert st["retries"] > 0
    assert svc.verify_replay()["ok"]
    svc.stop()


def test_exhausted_retries_are_recorded_not_lost(tmp_path, quiet):
    svc = make(tmp_path, quiet, fail_rate=1.0, max_attempts=3)
    for p in payloads(5):
        svc.submit(p)
    svc.drain()
    st = svc.snapshot()["stats"]
    assert st["failed"] == 5 and st["applied"] == 0 and svc.lost() == 0
    svc.stop()


def test_recovery_requeues_accepted_but_unapplied(tmp_path, quiet):
    path = str(tmp_path / "j")
    j = Journal(path, fsync=False)
    for p in payloads(10):
        j.append({"t": "accepted", "id": p["id"], "x": p["x"], "y": p["y"]})
    j.close()
    svc = UpdateService(path, logger=quiet, fsync=False)
    svc.drain()
    assert svc.snapshot()["stats"]["applied"] == 10 and svc.lost() == 0
    svc.stop()
    again = UpdateService(path, logger=quiet, fsync=False)     # restart: weights restored
    assert again.snapshot()["seq"] == 10 and again.verify_replay()["ok"]
    assert again.submit(payloads(1)[0]) == "duplicate"
    again.stop()


def test_failed_records_survive_restart(tmp_path, quiet):
    svc = make(tmp_path, quiet, fail_rate=1.0, max_attempts=2)
    svc.submit(payloads(1)[0])
    svc.stop()
    again = make(tmp_path, quiet)
    assert again.lost() == 0
    again.stop()


def test_worker_error_is_counted_not_fatal(tmp_path, quiet, monkeypatch):
    svc = make(tmp_path, quiet)
    orig = svc.journal.append

    def boom(rec):
        if rec.get("t") == "applied":
            raise OSError("disk full")
        return orig(rec)

    monkeypatch.setattr(svc.journal, "append", boom)
    svc.submit(payloads(1)[0])
    svc.drain()
    assert svc.snapshot()["stats"]["errors"] == 1
    svc.stop()


def test_logs_are_structured_json():
    buf = io.StringIO()
    import tempfile, os
    d = tempfile.mkdtemp()
    svc = UpdateService(os.path.join(d, "j"), logger=JsonLogger(buf), fsync=False)
    svc.submit(payloads(1)[0])
    svc.stop()
    recs = [json.loads(l) for l in buf.getvalue().splitlines()]
    assert recs
    for r in recs:
        assert {"ts", "trace_id", "latency_us", "status"} <= set(r)
        assert r["ts"].endswith("+00:00")
    assert {"ACCEPTED", "APPLIED"} <= {r["status"] for r in recs}


def test_logger_default_stream_is_stdout(capsys):
    JsonLogger().log("e", "t", 5, "OK")
    assert '"status": "OK"' in capsys.readouterr().out


def test_small_queue_applies_backpressure_without_loss(tmp_path, quiet):
    svc = make(tmp_path, quiet, queue_size=2, workers=1)
    for p in payloads(100):
        svc.submit(p)
    svc.drain()
    assert svc.snapshot()["stats"]["applied"] == 100
    svc.stop()
