"""Hard-crash test: a child process accepts requests then dies with os._exit (no cleanup).
The parent restarts the service on the same journal and checks that nothing is lost."""
import io
import os
import random
import subprocess
import sys
import tempfile

from .bench import make_payload
from .jsonlog import JsonLogger
from .service import UpdateService

TRUE_W = [1.5, -2.0, 0.5, 1.0]


def _child(path, n):  # pragma: no cover  (runs in a subprocess)
    rng = random.Random(7)
    svc = UpdateService(path, n_features=4, workers=4, fsync=True)
    for i in range(n):
        svc.submit(make_payload(i, rng, TRUE_W))
    os._exit(1)                      # sudden exit: no drain, no close


def run(n=500):
    path = os.path.join(tempfile.mkdtemp(), "crash.journal")
    subprocess.run([sys.executable, "-m", "app.crash_test", "--child", path, str(n)],
                   stdout=subprocess.DEVNULL, check=False)
    svc = UpdateService(path, n_features=4, workers=4, fsync=True,
                        logger=JsonLogger(io.StringIO()))    # recovery happens here
    svc.drain()
    replay = svc.verify_replay()
    out = {"sent": n, "recovered_by_restart": svc.snapshot()["stats"]["applied"],
           "total_applied_after_recovery": len(svc._applied), "lost": svc.lost(),
           "replay_ok": replay["ok"]}
    svc.stop()
    return out


if __name__ == "__main__":  # pragma: no cover
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _child(sys.argv[2], int(sys.argv[3]))
    else:
        print(run(int(sys.argv[1]) if len(sys.argv) > 1 else 500))
