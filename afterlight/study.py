"""Capture, verify and export the full synthetic experiment without a network."""

import csv
import hashlib
import io
import json
from pathlib import Path

from . import agent, evidence
from .film import ART, MODES, brightness
from .model import DARK, LIT, MAX_READS
from .telemetry import capture

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "evidence"
BUDGETS = (MAX_READS, 2)


def filename(phase, mode, budget):
    return f"p{phase:02d}-{mode}-b{budget}.envelope"


def matrix():
    for budget in BUDGETS:
        for phase in range(24):
            # Rotate first policy across phases. Every run starts with an empty frame cache.
            offset = phase % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                yield phase, mode, budget


def check_destination(out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new or empty output directory to preserve previous evidence")
    out.mkdir(exist_ok=True, parents=True)


def snapshot(sink, phase, mode, budget):
    trace_id = agent.run(phase, mode, budget)
    raw = sink.drain()
    display = evidence.describe(raw)
    evidence.require(trace_id == display["id"], "Unexpected trace in transport")
    return display, raw


def export(runs):
    summary = evidence.summary(runs)
    rows = io.StringIO()
    writer = csv.DictWriter(
        rows,
        fieldnames=[k for k in runs[0] if k != "steps"],
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(runs)
    js = json.dumps({"summary": summary, "traces": runs}, separators=(",", ":"), sort_keys=True)
    return {
        "summary.json": (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode(),
        "sweep.csv": rows.getvalue().encode(),
        "captures.js": ("window.AFTERLIGHT=" + js + ";\n").encode(),
    }


def manifest(out):
    files = sorted(p for p in out.rglob("*") if p.is_file() and p != out / "SHA256SUMS")
    return "".join(
        hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.relative_to(out).as_posix() + "\n"
        for p in files
    ).encode()


def build(out):
    check_destination(out)
    raw_dir = out / "raw"
    raw_dir.mkdir()
    runs = []
    with capture() as sink:
        for mode in MODES:  # Warm SDK and PNG decoder, exclude these three traces.
            snapshot(sink, 0, mode, MAX_READS)
        for phase, mode, budget in matrix():
            view, raw = snapshot(sink, phase, mode, budget)
            (raw_dir / filename(phase, mode, budget)).write_bytes(raw)
            runs.append(view)
    for name, blob in export(runs).items():
        (out / name).write_bytes(blob)
    (out / "SHA256SUMS").write_bytes(manifest(out))
    return verify(out)


def verify(out=DEFAULT):
    evidence.require(manifest(out) == (out / "SHA256SUMS").read_bytes(), "Evidence manifest mismatch")
    lumas = {
        DARK: brightness((ART / "light-off.png").read_bytes()),
        LIT: brightness((ART / "light-on.png").read_bytes()),
    }
    evidence.require(lumas[DARK] < 128 <= lumas[LIT], "Lamp plates no longer separable")
    runs = []
    ids, conversations = set(), set()
    for phase, mode, budget in matrix():
        raw = (out / "raw" / filename(phase, mode, budget)).read_bytes()
        view = evidence.audit(raw, lumas)
        root, _ = evidence.unpack(raw)
        conversation = root["attrs"]["gen_ai.conversation.id"]
        evidence.require(conversation not in conversations and view["id"] not in ids, "Reused ID")
        evidence.require(
            (phase, mode, budget) == (view["phase"], view["mode"], view["budget"]),
            "File and root disagree",
        )
        ids.add(view["id"])
        conversations.add(conversation)
        runs.append(view)
    evidence.require(len(list((out / "raw").iterdir())) == len(runs), "Extra raw files")
    for name, blob in export(runs).items():
        evidence.require((out / name).read_bytes() == blob, "Derived file differs: " + name)
    return {
        "traces": len(runs),
        "spans": sum(len(r["steps"]) + 1 for r in runs),
        "sixReadStudy": evidence.summary(runs),
    }
