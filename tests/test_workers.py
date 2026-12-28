import os
import subprocess
import sys
import time

import pytest

from frcpocket.workers import workerPool

program = """
import os, sys, time
from frcpocket.workers import workerPool
if __name__ == "__main__":
    print(workerPool(1).submit(os.getpid).result(), flush=True)
    time.sleep(60)
"""


def test_a_pool_runs_jobs():
    with workerPool(2) as pool:
        assert list(pool.map(abs, [-1, 2, -3])) == [1, 2, 3]


@pytest.mark.skipif(os.name == "nt", reason="checks the process with a POSIX signal")
def test_workers_end_with_a_killed_parent(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(program)
    parent = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    worker = int(parent.stdout.readline())
    os.kill(worker, 0)  # it runs
    parent.kill()
    parent.wait()
    for _ in range(50):
        try:
            os.kill(worker, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    raise AssertionError("the worker outlived its parent")
