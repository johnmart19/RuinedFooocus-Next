import threading
import unittest

from ruinedfooocus.app.resource_lifecycle import JobIdentity, WorkItem


def _item():
    return WorkItem(identity=JobIdentity(1, "t", ("ui", "local")), cancelled=threading.Event())


def _waiting(item):
    done = threading.Event()

    def step():
        item.wait_while_paused(poll=0.05)
        done.set()

    threading.Thread(target=step, daemon=True).start()
    return done


class JobPauseTests(unittest.TestCase):
    def test_paused_job_waits_until_resumed(self):
        item = _item()
        item.paused.set()
        done = _waiting(item)
        self.assertFalse(done.wait(0.4), "a paused job must not pass its step")
        item.paused.clear()
        self.assertTrue(done.wait(2), "resuming lets the step continue")

    def test_cancel_ends_a_pause(self):
        item = _item()
        item.paused.set()
        done = _waiting(item)
        item.cancelled.set()
        self.assertTrue(done.wait(2))

    def test_running_job_does_not_wait(self):
        done = _waiting(_item())
        self.assertTrue(done.wait(1))


if __name__ == "__main__":
    unittest.main()
