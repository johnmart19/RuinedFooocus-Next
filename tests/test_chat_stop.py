"""Stop ends a chat request at once, also while the engine sends nothing yet."""

from concurrent.futures import CancelledError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.app import resource_lifecycle as lifecycle
from ruinedfooocus.backends.llama import llama_server


class Engine(BaseHTTPRequestHandler):
    """A stand-in for llama-server; ``steps`` says what the next requests get."""

    protocol_version = "HTTP/1.1"
    steps: list = []
    seen: list = []
    reading = threading.Event()

    def log_message(self, *args):
        pass

    def _chunk(self, text):
        data = text.encode()
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append((body, self.headers["Authorization"]))
        step = self.steps.pop(0)
        self.reading.set()
        if step == "reads":  # A long prompt: nothing is sent until the client goes.
            self.connection.settimeout(20)
            self.connection.recv(1)
            self.close_connection = True
            return
        if isinstance(step, tuple):
            status, answer = step
            data = answer.encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for word in step:
            self._chunk(word)
        self._chunk("") if step[-1].startswith("data: [DONE]") else self.connection.close()
        self.close_connection = True


def said(word):
    return "data: " + json.dumps({"choices": [{"delta": {"content": word}}]}) + "\n\n"


class StopRequestTests(unittest.TestCase):
    def setUp(self):
        Engine.steps, Engine.seen = [], []
        Engine.reading.clear()
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        self.engine = object.__new__(llama_server.Server)
        self.engine.url = f"http://127.0.0.1:{self.http.server_port}"
        self.engine.session = SimpleNamespace(headers={"Authorization": "Bearer t"})
        self.job = lifecycle.WorkItem(lifecycle.JobIdentity(1, "t", ("ui",)), threading.Event())

    def ask(self, callback=None, **data):
        with lifecycle.job_scope(self.job):
            return self.engine.handle_chat_completions({"messages": [], **data}, callback)

    def test_stop_while_a_long_chat_is_read(self):
        for callback in (None, lambda chunk: None):
            with self.subTest(stream=callback is not None):
                Engine.steps.append("reads")
                Engine.reading.clear()
                self.job.cancelled.clear()

                def stop():
                    Engine.reading.wait(5)
                    self.job.cancelled.set()

                threading.Thread(target=stop).start()
                started = time.monotonic()
                with self.assertRaises(CancelledError):
                    self.ask(callback)
                self.assertLess(time.monotonic() - started, 5)

    def test_stop_ends_at_once_with_an_engine_that_does_not_react(self):
        import socket

        with socket.create_server(("127.0.0.1", 0)) as deaf:  # Takes the request, says nothing.
            self.engine.url = f"http://127.0.0.1:{deaf.getsockname()[1]}"
            threading.Timer(0.3, self.job.cancelled.set).start()
            started = time.monotonic()
            with self.assertRaises(CancelledError):
                self.ask()
            self.assertLess(time.monotonic() - started, 3)

    def test_a_reply_streams_in_order(self):
        Engine.steps.append([": ping\n\n", said("Hel"), said("lo"), "data: [DONE]\n\n"])
        words = []
        self.ask(lambda chunk: words.append(chunk["choices"][0]["delta"]["content"]))
        self.assertEqual(words, ["Hel", "lo"])
        self.assertEqual(Engine.seen[0][1], "Bearer t")

    def test_a_reply_cut_off_by_the_engine_is_a_fault(self):
        Engine.steps.append([said("Hel")])
        with self.assertRaisesRegex(RuntimeError, "ended the connection"):
            self.ask(lambda chunk: None)

    def test_a_refused_pair_of_thinking_options_is_asked_again(self):
        Engine.steps += [
            (500, "Conflicting thinking settings: enable_thinking=false"),
            (200, '{"ok": true}'),
        ]
        pair = {"enable_thinking": False, "reasoning_effort": "low"}
        self.assertEqual(self.ask(chat_template_kwargs=pair), {"ok": True})
        self.assertEqual(Engine.seen[1][0]["chat_template_kwargs"], {"enable_thinking": False})

    def test_a_refusal_says_why(self):
        Engine.steps.append((400, "exceed_context_size_error"))
        with self.assertRaisesRegex(RuntimeError, "400: exceed_context_size_error"):
            self.ask()


class StopLoadTests(unittest.TestCase):
    def test_a_stopped_load_ends_its_engine(self):
        class InterruptProcessingException(BaseException):
            """As ComfyUI declares it."""

        closed, stopped = [], []

        def check():
            if stopped:
                raise InterruptProcessingException()

        def start(command, **options):
            stopped.append(True)
            return SimpleNamespace(poll=lambda: None, returncode=None), None

        def stop(process, session, job=None):
            closed.append(True)
            session.close()

        identity = {"signature": None}
        with (
            patch.object(llama_server, "resolve_runtime", return_value=("x", {}, False, "CPU", "")),
            patch.object(llama_server, "runtime_identity", return_value=identity),
            patch.object(llama_server, "model_header_evidence", return_value=None),
            patch.object(llama_server, "_read_ahead"),
            patch.object(llama_server, "start_process", start),
            patch.object(llama_server.Server, "_stop", staticmethod(stop)),
            self.assertRaises(InterruptProcessingException),
        ):
            llama_server.Server(__file__, {}, gpu=False, check_cancelled=check)
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
