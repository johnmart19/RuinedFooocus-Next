"""Updating audio.cpp or removing a model never runs under a job, and the reverse."""

import threading
import time
import unittest

from ruinedfooocus.backends.audiocpp import server


class ExclusiveTests(unittest.TestCase):
    def test_refused_while_a_job_runs_without_wait(self):
        with server.in_use():
            with self.assertRaises(RuntimeError):
                with server.exclusive():
                    pass
        with server.exclusive():  # Free again afterwards.
            pass

    def test_waits_for_the_running_job(self):
        order = []
        started = threading.Event()

        def job():
            with server.in_use():
                started.set()
                time.sleep(0.3)
                order.append("job done")

        thread = threading.Thread(target=job)
        thread.start()
        started.wait(2)
        with server.exclusive(wait=True):
            order.append("update")
        thread.join(2)
        self.assertEqual(order, ["job done", "update"])

    def test_new_job_waits_for_the_update(self):
        order = []
        holding = threading.Event()

        def update():
            with server.exclusive(wait=True):
                holding.set()
                time.sleep(0.3)
                order.append("update")

        thread = threading.Thread(target=update)
        thread.start()
        holding.wait(2)
        with server.in_use():
            order.append("job")
        thread.join(2)
        self.assertEqual(order, ["update", "job"])
        self.assertFalse(server.busy())

    def test_cancelled_wait_gives_up(self):
        with server.in_use():
            with self.assertRaises(RuntimeError):
                with server.exclusive(wait=True, cancelled=lambda: True):
                    pass
            # The give-up left no maintenance hold behind.
            self.assertEqual(server._ACTIVE["maintenance"], 0)


if __name__ == "__main__":
    unittest.main()
