"""Local protocol checks with a private ephemeral port."""

import base64
import json
from http.client import HTTPConnection
from http.server import HTTPServer
from threading import Thread
from unittest import TestCase

from afterlight.evidence import describe
from afterlight.server import Handler
from afterlight.telemetry import capture


class LocalUI(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scope = capture()
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.server.recorder = cls.scope.__enter__()
        cls.thread = Thread(
            target=cls.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        cls.thread.start()
        cls.origin = "http://127.0.0.1:" + str(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=2)
        cls.server.server_close()
        cls.scope.__exit__(None, None, None)

    def request(self, path, data=None, other=False, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            if data is None:
                conn.request("GET", path, headers=headers or {})
            else:
                conn.request(
                    "POST",
                    path,
                    json.dumps(data),
                    {
                        "Content-Type": "application/json",
                        "Origin": "null" if other else self.origin,
                    },
                )
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def test_live_and_saved_paths(self):
        status, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Afterlight", body)
        self.assertEqual(self.request("/evidence/captures.js")[0], 200)
        self.assertEqual(self.request("/afterlight/agent.py")[0], 404)
        self.assertEqual(self.request("/.env")[0], 404)

    def test_generated_envelopes_are_not_static_files(self):
        self.assertEqual(self.request("/evidence/raw/p00-before-b6.envelope")[0], 404)

    def test_live_runs_are_from_the_wire(self):
        ids = set()
        for p in (0, 11):
            status, data = self.request("/run", {"phase": p, "budget": 6})
            self.assertEqual(status, 200)
            result = json.loads(data)
            self.assertEqual(len(result["traces"]), 3)
            for trace in result["traces"]:
                raw = base64.b64decode(result["raw"][trace["mode"]])
                self.assertEqual(trace, describe(raw))
                self.assertEqual(trace["phase"], p)
                ids.add(trace["id"])
        self.assertEqual(len(ids), 6)

    def test_invalid_inputs_and_untrusted_origin(self):
        for data in (
            {},
            {"phase": 0, "budget": 7},
            {"phase": True, "budget": 2},
            {"phase": -1, "budget": 6},
            {"phase": 0, "budget": 1, "extra": "text"},
            [4],
        ):
            self.assertEqual(self.request("/run", data)[0], 400)
        self.assertEqual(self.request("/run", {"phase": 1, "budget": 3}, other=True)[0], 403)
