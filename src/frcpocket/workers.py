"""Worker processes that never outlive the program that started them."""

import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor


def leaveWithParent():
    """Run in each worker: end it once the parent is gone, even when the parent was killed
    and could not close its pool."""
    parent = multiprocessing.parent_process()

    def watch():
        parent.join()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def workerPool(count):
    return ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn"), initializer=leaveWithParent)
