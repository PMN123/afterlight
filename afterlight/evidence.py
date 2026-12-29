"""Read Sentry's v2 span envelopes. All displayed measurements start here."""

import json
import math
import re
from collections import Counter
from statistics import median

from . import model as m
from .agent import AGENT, TOOL
from .film import MODES


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def unpack(raw):
    """This instrument emits exactly one v2 span item for each short trace."""
    head, item, payload = raw.split(b"\n", 2)
    meta, headers = json.loads(head), json.loads(item)
    require(
        headers["type"] == "span"
        and headers["content_type"] == "application/vnd.sentry.items.span.v2+json",
        "Expected a v2 Sentry span envelope",
    )
    require(
        len(payload) == headers["length"] + 1 and payload.endswith(b"\n"), "Envelope length mismatch"
    )
    body = json.loads(payload)
    spans = body["items"]
    require(body["version"] == 2 and headers["item_count"] == len(spans), "Bad span count")
    trace_id = meta["trace"]["trace_id"]
    require(
        re.fullmatch("[a-f0-9]{32}", trace_id) and all(s["trace_id"] == trace_id for s in spans),
        "Mixed traces",
    )
    require(len({s["span_id"] for s in spans}) == len(spans), "Duplicate span ID")
    for s in spans:
        s["attrs"] = {key: val["value"] for key, val in s["attributes"].items()}
        require(s["end_timestamp"] >= s["start_timestamp"], "Negative span duration")
        require(
            not any(
                k.startswith(("process.", "server.", "thread.", "user.", "device.")) for k in s["attrs"]
            ),
            "Unexpected machine or user attribute",
        )
        require(s["attrs"]["sentry.sdk.name"] == "sentry.python", "Wrong SDK")
        require(s["attrs"]["gen_ai.agent.name"] == AGENT, "Wrong agent")
    require(sum(s["is_segment"] for s in spans) == 1, "Expected one root")
    root = next(s for s in spans if s["is_segment"])
    children = sorted((s for s in spans if not s["is_segment"]), key=lambda s: s["start_timestamp"])
    require(
        root["attrs"]["sentry.op"] == "gen_ai.invoke_agent" and root["name"] == "invoke_agent " + AGENT,
        "Bad root",
    )
    last = root["start_timestamp"]
    for s in children:
        require(s.get("parent_span_id") == root["span_id"], "Wrong parent")
        require(
            last <= s["start_timestamp"] <= s["end_timestamp"] <= root["end_timestamp"],
            "Overlapping spans or inconsistent wall clock",
        )
        require(
            s["attrs"]["gen_ai.conversation.id"] == root["attrs"]["gen_ai.conversation.id"],
            "Conversation mismatch",
        )
        require(s["attrs"]["afterlight.mode"] == root["attrs"]["afterlight.mode"], "Mixed policies")
        last = s["end_timestamp"]
    return root, children


def ms(s):
    return round((s["end_timestamp"] - s["start_timestamp"]) * 1000, 3)


def describe(raw):
    """Project measured spans into a compact, display-only trace."""
    root, children = unpack(raw)
    a = root["attrs"]
    info = {
        "id": root["trace_id"],
        "root": root["span_id"],
        "sdk": a["sentry.sdk.version"],
        "duration": ms(root),
        "status": root["status"],
        "steps": [],
        **{
            key: a["afterlight." + key]
            for key in ("mode", "phase", "budget", "expected", "patch", "outcome", "stop")
        },
    }
    steps = info["steps"]
    for s in children:
        d = s["attrs"]
        step = {
            "id": s["span_id"],
            "duration": ms(s),
            "status": s["status"],
            "offset": round((s["start_timestamp"] - root["start_timestamp"]) * 1000, 3),
            "turn": d["afterlight.turn"],
        }
        op = d["gen_ai.operation.name"]
        require(d["sentry.op"] == "gen_ai." + op, "Wrong operation")
        if op == "generate_content":
            require(
                s["name"] == op + " " + m.MODEL
                and d["gen_ai.request.model"] == d["gen_ai.response.model"] == m.MODEL,
                "Wrong model",
            )
            step.update(
                kind="model",
                action=d["afterlight.output"],
                prompt=d["afterlight.input"],
                tokensIn=d["gen_ai.usage.input_tokens"],
                tokensOut=d["gen_ai.usage.output_tokens"],
                probability=d["afterlight.patch_probability"],
                bits=d["afterlight.information_bits"],
                fee=d["afterlight.provider_fee_usd"],
            )
            require(
                step["tokensIn"] + step["tokensOut"] == d["gen_ai.usage.total_tokens"],
                "Bad token total",
            )
        elif op == "execute_tool":
            require(s["name"] == op + " " + TOOL and d["gen_ai.tool.name"] == TOOL, "Wrong tool")
            step.update(
                kind="tool",
                error=d.get("error.type", ""),
                **{
                    key: d["afterlight." + key]
                    for key in ("requested", "served", "key", "hit", "luma", "accepted", "mismatch")
                },
            )
        else:
            raise ValueError("Unknown child span")
        steps.append(step)
    models = [s for s in steps if s["kind"] == "model"]
    reads = [s for s in steps if s["kind"] == "tool"]
    info.update(
        models=len(models),
        reads=len(reads),
        mismatches=sum(s["mismatch"] for s in reads),
        errors=sum(s["status"] == "error" for s in reads),
        probability=models[-1]["probability"],
        **{key: sum(s[key] for s in models) for key in ("tokensIn", "tokensOut", "fee")},
    )
    return info


def audit(raw, lumas):
    """Independently replay the token transcript, tool provenance and score."""
    info = describe(raw)
    root, children = unpack(raw)
    mode, phase, budget = info["mode"], info["phase"], info["budget"]
    require(mode in MODES and 0 <= phase < m.FPS, "Invalid fixture")
    tokens = m.prompt(budget)
    truth = "".join("1" if m.emit(phase, f) == m.LIT else "0" for f in m.GAP)
    require(truth == info["expected"], "Wrong held-out target")
    history = json.loads(root["attrs"]["gen_ai.input.messages"])
    require(
        history == [{"role": "user", "parts": [{"type": "text", "content": m.words(tokens)}]}],
        "Unexpected initial prompt",
    )
    patch, stop, request, cached = "HOLD", None, None, {}
    for index, (step, span) in enumerate(zip(info["steps"], children, strict=True)):
        d = span["attrs"]
        require(stop is None and step["turn"] == index // 2 + 1, "Turn order")
        if index % 2 == 0:
            require(step["kind"] == "model" and step["status"] == "ok", "Expected a model call")
            generated = m.generate(tokens)
            emitted = generated.tokens
            require(
                step["prompt"] == m.words(tokens) and step["action"] == m.words(emitted),
                "Token transcript differs from model",
            )
            require(
                len(tokens) == step["tokensIn"] and len(emitted) == step["tokensOut"],
                "Token count differs from model",
            )
            require(
                math.isclose(step["probability"], generated.probability)
                and math.isclose(step["bits"], generated.gain),
                "Posterior or gain differs",
            )
            require(json.loads(d["gen_ai.input.messages"]) == history, "Message history differs")
            (reply,) = json.loads(d["gen_ai.output.messages"])
            history.append(reply)
            if emitted[0] == m.PROBE:
                request = m.INDEX[emitted[1]]
                call = "call_" + step["id"]
                require(
                    reply["parts"]
                    == [
                        {"type": "tool_call", "id": call, "name": TOOL, "arguments": {"frame": request}}
                    ],
                    "Wrong tool request",
                )
            else:
                require(reply["parts"][0]["content"] == m.words(emitted), "Wrong model output")
                if emitted[0] == m.PATCH:
                    patch = "".join("1" if t == m.LIT else "0" for t in emitted[1:])
                    stop = "threshold"
                else:
                    stop = "uncertain"
        else:
            require(
                step["kind"] == "tool"
                and step["requested"] == request
                and d["afterlight.call_id"] == call
                and json.loads(d["gen_ai.tool.call.arguments"]) == {"frame": request},
                "Wrong tool call link",
            )
            key = f"frame:{request}" if mode == "fixed" else f"sec:{request // m.FPS}"
            require(step["key"] == key and step["hit"] == (key in cached), "Wrong cache record")
            served = cached.setdefault(key, request)
            level = m.emit(phase, served)
            mismatch = request != served
            require(
                step["served"] == served
                and step["mismatch"] == mismatch
                and step["luma"] == lumas[level],
                "Wrong frame provenance",
            )
            rejected = mismatch and mode != "before"
            require(
                step["accepted"] != rejected
                and (step["status"], step["error"])
                == (("error", "FrameMismatch") if rejected else ("ok", "")),
                "Wrong identity check",
            )
            value = "FrameMismatch" if rejected else m.VOCAB[level]
            require(
                json.loads(d["gen_ai.tool.call.result"]) == {"result": value, "served": served},
                "Tool record differs",
            )
            if rejected:
                stop = "identity_guard"
            else:
                tokens += emitted + (level,)
                history.append(
                    {
                        "role": "tool",
                        "parts": [
                            {"type": "tool_call_response", "id": call, "name": TOOL, "content": value}
                        ],
                    }
                )
    outcome = "hold" if patch == "HOLD" else "exact" if patch == truth else "wrong"
    require(
        stop and (patch, stop, outcome) == (info["patch"], info["stop"], info["outcome"]),
        "Final score differs",
    )
    require(info["status"] == ("error" if stop == "identity_guard" else "ok"), "Wrong root status")
    return info


def summary(runs):
    report = {}
    for mode in MODES:
        group = [r for r in runs if r["mode"] == mode and r["budget"] == m.MAX_READS]
        require(sorted(r["phase"] for r in group) == list(range(24)), "Incomplete phase sweep")
        timings = sorted(r["duration"] for r in group)
        outcomes = Counter(r["outcome"] for r in group)
        report[mode] = {
            "n": len(group),
            "medianMs": round(median(timings), 3),
            "p95Ms": timings[math.ceil(0.95 * len(timings)) - 1],
            **{key: outcomes[key] for key in ("exact", "wrong", "hold")},
            **{
                key: sum(r[key] for r in group)
                for key in ("models", "reads", "mismatches", "errors", "tokensIn", "tokensOut", "fee")
            },
        }
    return report
