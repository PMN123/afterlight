import csv
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from afterlight import evidence, film, study
from afterlight import model as m
from afterlight.telemetry import capture


class ModelTests(unittest.TestCase):
    def test_token_language_and_information_gain(self):
        t = m.prompt(6)
        self.assertEqual(m.words(t), "REPAIR LIMIT_6 F105 F106 F107 F108 F109 F110")
        self.assertEqual(len(set(m.VOCAB)), len(m.VOCAB))
        first = m.generate(t)
        self.assertEqual(m.words(first.tokens), "PROBE F096")
        self.assertAlmostEqual(first.gain, 0.9192068641)
        self.assertAlmostEqual(first.probability, 7 / 24)
        second = m.generate(t + first.tokens + (m.LIT,))
        self.assertEqual(m.words(second.tokens), "PROBE F117")
        self.assertLess(second.probability, m.THRESHOLD)

    def test_query_is_adaptive(self):
        prefix = m.prompt(6) + (m.PROBE, m.POSITION[96], m.LIT, m.PROBE, m.POSITION[117])
        self.assertEqual(m.words(m.generate(prefix + (m.DARK,)).tokens), "PROBE F118")
        self.assertEqual(m.words(m.generate(prefix + (m.LIT,)).tokens), "PROBE F098")

    def test_invalid_token_streams(self):
        task = m.prompt(6)
        read = (m.PROBE, m.POSITION[96], m.DARK)
        for t in [
            (),
            (-1,) + task,
            task + (m.PROBE,),
            task + read + read,
            task + (m.PROBE, m.POSITION[105], m.LIT),
            task + (100, 2, 1),
            task + (m.PROBE, m.POSITION[96], m.PATCH),
            (True,) + task[1:],
        ]:
            with self.subTest(t=t), self.assertRaises(ValueError):
                m.generate(t)

    def test_bounds(self):
        for value in (True, -1, 24, 0.5, "1"):
            with self.assertRaises(ValueError):
                film.fixture(value)
        for value in (False, -1, 0, 7, "6", 6.0):
            with self.assertRaises(ValueError):
                m.prompt(value)

    def test_all_budgets_and_phases_without_missing_pixels(self):
        for p in range(24):
            for limit in range(1, 7):
                t, seen = m.prompt(limit), set()
                while True:
                    gen = m.generate(t)
                    if gen.tokens[0] != m.PROBE:
                        break
                    f = m.INDEX[gen.tokens[1]]
                    self.assertNotIn(f, m.GAP)
                    self.assertNotIn(f, seen)
                    seen.add(f)
                    self.assertLessEqual(len(seen), limit)
                    t += gen.tokens + (m.emit(p, f),)
                if gen.tokens[0] == m.PATCH:
                    self.assertGreaterEqual(gen.probability, m.THRESHOLD)
                    self.assertEqual(gen.tokens[1:], tuple(m.emit(p, f) for f in m.GAP))
                else:
                    self.assertEqual(gen.tokens, (m.HOLD,))
                    self.assertLess(gen.probability, m.THRESHOLD)
                if limit <= 2:
                    self.assertEqual(gen.tokens, (m.HOLD,))
                if limit == 6:
                    self.assertEqual(gen.tokens[0], m.PATCH)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.intact, self.answer = film.fixture(0)

    def test_real_pixels_and_held_out_gap(self):
        self.assertEqual(len(self.intact), 18)
        self.assertTrue(set(m.GAP).isdisjoint(self.intact))
        self.assertEqual(self.answer, "111000")
        self.assertAlmostEqual(film.brightness(self.intact[96]), 250.80)
        self.assertAlmostEqual(film.brightness(self.intact[117]), 42.96)
        for mode in film.MODES:
            scanner = film.Scanner(self.intact, mode)
            scanner.read(96)
            for f in (*m.GAP, 94, 120, False, 96.0):
                with self.assertRaises(ValueError):
                    scanner.read(f)

    def test_regression_and_same_frame_reuse(self):
        bad = film.Scanner(self.intact, "before")
        self.assertFalse(bad.read(96).hit)
        stale = bad.read(117)
        self.assertEqual(
            (stale.key, stale.requested, stale.served, stale.hit), ("sec:4", 117, 96, True)
        )
        fixed = film.Scanner(self.intact, "fixed")
        self.assertTrue(fixed.read(96).lit)
        self.assertFalse(fixed.read(117).lit)
        self.assertTrue(fixed.read(117).hit)
        self.assertFalse(film.Scanner(self.intact, "fixed").read(117).hit)

    def test_identity_guard_rejects_stale_or_corrupted_entries(self):
        guard = film.Scanner(self.intact, "guard")
        guard.read(96)
        with self.assertRaises(film.FrameMismatch):
            guard.read(117)
        fixed = film.Scanner(self.intact, "fixed")
        fixed.cache["frame:117"] = (96, 250.8)
        with self.assertRaises(film.FrameMismatch):
            fixed.read(117)

    def test_unknown_policy(self):
        with self.assertRaises(ValueError):
            film.Scanner(self.intact, "unknown")


class SDKTests(unittest.TestCase):
    def test_local_transport_no_egress(self):
        with (
            patch.object(
                socket.socket, "connect", side_effect=AssertionError("unexpected network")
            ) as conn,
            patch.object(socket, "getaddrinfo", side_effect=AssertionError("unexpected DNS")) as dns,
            patch("sys.argv", ["sensitive-location", "never-include-this"]),
            capture() as sink,
        ):
            ids = set()
            for mode in film.MODES:
                view, raw = study.snapshot(sink, 0, mode, 6)
                ids.add(view["id"])
                for needle in [
                    b"never-include",
                    b"/Users/",
                    b"process.command_args",
                    b"server.address",
                    b"thread.id",
                    b"@127.0.0.1",
                    b"home.directory",
                    b"device.name",
                ]:
                    self.assertNotIn(needle, raw)
                root, children = evidence.unpack(raw)
                self.assertTrue(all(s["parent_span_id"] == root["span_id"] for s in children))
                self.assertTrue(
                    all(
                        "afterlight.phase" not in s["attrs"] and "afterlight.expected" not in s["attrs"]
                        for s in children
                    )
                )
                evidence.audit(raw, {m.DARK: 42.96, m.LIT: 250.8})
            self.assertEqual(len(ids), 3)
            conn.assert_not_called()
            dns.assert_not_called()

    def test_phase_zero_exact_path_and_cost(self):
        with capture() as sink:
            bad, guard, good = [study.snapshot(sink, 0, mode, 6)[0] for mode in film.MODES]
        self.assertEqual((bad["patch"], bad["errors"], bad["mismatches"]), ("000000", 0, 2))
        self.assertEqual((bad["tokensIn"], bad["tokensOut"]), (50, 13))
        self.assertEqual(
            (guard["patch"], guard["stop"], guard["errors"]), ("HOLD", "identity_guard", 1)
        )
        self.assertEqual(guard["steps"][-1]["error"], "FrameMismatch")
        self.assertFalse(guard["steps"][-1]["accepted"])
        self.assertEqual((good["patch"], good["tokensIn"], good["tokensOut"]), ("111000", 93, 17))
        self.assertEqual(
            [s["served"] for s in good["steps"] if s["kind"] == "tool"], [96, 117, 118, 119, 97]
        )
        for v in (bad, guard, good):
            self.assertEqual(v["fee"], 0)
            self.assertGreater(v["duration"], 0)

    def test_trace_tampering(self):
        with capture() as sink:
            _, raw = study.snapshot(sink, 0, "before", 6)
        with self.assertRaises(ValueError):
            evidence.unpack(raw[:-2])
        altered = raw.replace(
            b'"afterlight.patch":{"value":"000000"', b'"afterlight.patch":{"value":"111111"'
        )
        self.assertNotEqual(raw, altered)
        with self.assertRaisesRegex(ValueError, "score"):
            evidence.audit(altered, {m.DARK: 42.96, m.LIT: 250.80})

    def test_saved_study_replay(self):
        # Only derived, synthetic display records are distributed.
        replay = (study.DEFAULT / "captures.js").read_text()
        saved = json.loads(replay.removeprefix("window.AFTERLIGHT=").removesuffix(";\n"))
        runs = saved["traces"]
        self.assertEqual(len(runs), 144)
        self.assertEqual([(r["phase"], r["mode"], r["budget"]) for r in runs], list(study.matrix()))
        for name, blob in study.export(runs).items():
            if name != "sweep.csv":  # Column order in the CSV uses the original insertion order.
                self.assertEqual((study.DEFAULT / name).read_bytes(), blob)
        data = saved["summary"]
        self.assertEqual((data["before"]["exact"], data["before"]["wrong"]), (14, 10))
        self.assertEqual((data["before"]["mismatches"], data["before"]["errors"]), (48, 0))
        self.assertEqual(data["guard"]["hold"], 24)
        self.assertEqual((data["fixed"]["exact"], data["fixed"]["mismatches"]), (24, 0))
        with (study.DEFAULT / "sweep.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all(r["outcome"] == "hold" for r in rows if r["budget"] == "2"))

    def test_fresh_reproduction_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "new"
            report = study.build(folder)
            self.assertEqual(report["traces"], 144)
            self.assertEqual(report["spans"], 948)
            with self.assertRaisesRegex(ValueError, "empty"):
                study.build(folder)
            saved = json.loads((study.DEFAULT / "summary.json").read_text())
            for mode in film.MODES:
                for k, v in saved[mode].items():
                    if not k.endswith("Ms"):
                        self.assertEqual(v, report["sixReadStudy"][mode][k])
            (folder / "summary.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                study.verify(folder)


if __name__ == "__main__":
    unittest.main()
