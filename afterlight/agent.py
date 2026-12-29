"""One agent turn. The answer key is used for scoring only after the turn."""

import json
from dataclasses import dataclass
from uuid import uuid4

from . import model as m
from .film import FrameMismatch, Scanner, fixture
from .telemetry import AGENT, sentry_sdk, start

TOOL = "scan_lamp"
DEFINITION = {"name": TOOL, "description": "Read a lamp from one intact frame"}


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True)


def message(role, text):
    return {"role": role, "parts": [{"type": "text", "content": text}]}


@dataclass(frozen=True)
class Answer:
    patch: str
    reason: str


def generate(context, messages, tokens, turn):
    """Each real model evaluation is one sibling span, ending before its tool."""
    args = {
        "gen_ai.provider.name": "afterlight",
        "gen_ai.request.model": m.MODEL,
        "gen_ai.input.messages": encode(messages),
        "gen_ai.tool.definitions": encode([DEFINITION]),
        "afterlight.input": m.words(tokens),
        "afterlight.turn": turn,
    }
    with start("generate_content", m.MODEL, context, args) as span:
        result = m.generate(tokens)
        output = m.words(result.tokens)
        action = result.tokens[0] == m.PROBE
        if action:
            frame = m.INDEX[result.tokens[1]]
            part = {
                "type": "tool_call",
                "name": TOOL,
                "id": "call_" + span.span_id,
                "arguments": {"frame": frame},
            }
            reply = {"role": "assistant", "parts": [part]}
        else:
            reply = message("assistant", output)
        span.set_attribute("gen_ai.response.model", m.MODEL)
        span.set_attribute("gen_ai.response.id", "gen_" + span.span_id)
        span.set_attribute(
            "gen_ai.response.finish_reasons", encode(["tool_calls" if action else "stop"])
        )
        span.set_attribute("gen_ai.usage.input_tokens", len(tokens))
        span.set_attribute("gen_ai.usage.output_tokens", len(result.tokens))
        span.set_attribute("gen_ai.usage.total_tokens", len(tokens) + len(result.tokens))
        span.set_attribute("gen_ai.output.messages", encode([reply]))
        span.set_attribute("afterlight.output", output)
        span.set_attribute("afterlight.patch_probability", result.probability)
        span.set_attribute("afterlight.information_bits", result.gain)
        span.set_attribute("afterlight.provider_fee_usd", 0.0)
    return result.tokens, reply


def scan(context, scanner, request, turn):
    frame = request["arguments"]["frame"]
    attrs = {
        "gen_ai.tool.name": TOOL,
        "gen_ai.tool.description": DEFINITION["description"],
        "gen_ai.tool.call.arguments": encode(request["arguments"]),
        "afterlight.call_id": request["id"],
        "afterlight.requested": frame,
        "afterlight.turn": turn,
    }
    with start("execute_tool", TOOL, context, attrs) as span:
        try:
            sample = scanner.read(frame)
            accepted = True
        except FrameMismatch as exc:
            sample, accepted = exc.sample, False
            span.status = "error"
            span.set_attribute("error.type", "FrameMismatch")
        span.set_attribute("afterlight.served", sample.served)
        span.set_attribute("afterlight.key", sample.key)
        span.set_attribute("afterlight.hit", sample.hit)
        span.set_attribute("afterlight.luma", sample.luma)
        span.set_attribute("afterlight.accepted", accepted)
        span.set_attribute("afterlight.mismatch", sample.served != frame)
        content = ("LIT" if sample.lit else "DARK") if accepted else "FrameMismatch"
        span.set_attribute(
            "gen_ai.tool.call.result", encode({"result": content, "served": sample.served})
        )
    if not accepted:
        return None
    return {
        "role": "tool",
        "parts": [
            {"type": "tool_call_response", "id": request["id"], "name": TOOL, "content": content}
        ],
    }


def restore(scanner, context, tokens, messages):
    """Only the task and accepted observations become model tokens."""
    for turn in range(1, m.MAX_READS + 2):
        output, reply = generate(context, messages, tokens, turn)
        messages.append(reply)
        if output[0] == m.PATCH:
            return Answer("".join("1" if t == m.LIT else "0" for t in output[1:]), "threshold")
        if output[0] == m.HOLD:
            return Answer("", "uncertain")
        response = scan(context, scanner, reply["parts"][0], turn)
        if response is None:
            return Answer("", "identity_guard")
        messages.append(response)
        tokens += output + (m.TOK[response["parts"][0]["content"]],)
    raise RuntimeError("Agent exceeded hard limit")


def run(phase=0, mode="fixed", budget=m.MAX_READS):
    tokens = m.prompt(budget)
    intact, truth = fixture(phase)
    scanner = Scanner(intact, mode)
    messages = [message("user", m.words(tokens))]
    context = {"gen_ai.conversation.id": "afterlight-" + uuid4().hex, "afterlight.mode": mode}
    with sentry_sdk.isolation_scope():
        sentry_sdk.new_trace()
        with start(
            "invoke_agent",
            AGENT,
            context,
            {
                "gen_ai.input.messages": encode(messages),
                "afterlight.budget": budget,
            },
        ) as agent:
            answer = restore(scanner, context, tokens, messages)
            # Post-decision evaluation is attached to the root span only.
            outcome = ("exact" if answer.patch == truth else "wrong") if answer.patch else "hold"
            agent.set_attribute("afterlight.phase", phase)
            agent.set_attribute("afterlight.expected", truth)
            agent.set_attribute("afterlight.patch", answer.patch or "HOLD")
            agent.set_attribute("afterlight.outcome", outcome)
            agent.set_attribute("afterlight.stop", answer.reason)
            agent.set_attribute(
                "gen_ai.output.messages",
                encode([message("assistant", f"PATCH {answer.patch}" if answer.patch else "HOLD")]),
            )
            if answer.reason == "identity_guard":
                agent.status = "error"
                agent.set_attribute("error.type", "FrameMismatch")
            return agent.trace_id
