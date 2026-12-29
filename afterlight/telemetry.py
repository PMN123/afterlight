"""Sentry Python 3 streaming span instrumentation. Only an in-memory sink here."""

import os
from contextlib import contextmanager
from datetime import UTC, datetime

# Applies only to this process. Never attach an incoming ambient trace to a demo.
os.environ["SENTRY_USE_ENVIRONMENT"] = "false"

import sentry_sdk
from sentry_sdk.transport import Transport

AGENT = "Afterlight"
RELEASE = "afterlight@1.0.0"
OFFLINE = "http://offline@127.0.0.1:1/1"  # inert project identifier, no listener


def clean_attributes(span, hint):
    """Allow only SDK trace semantics and our fixed, synthetic attribute schema."""
    span["attributes"] = {
        k: v
        for k, v in span["attributes"].items()
        if k.startswith(("gen_ai.", "afterlight.", "sentry.segment.", "sentry.sdk."))
        or k
        in {
            "sentry.op",
            "sentry.origin",
            "sentry.platform",
            "sentry.environment",
            "sentry.release",
            "sentry.trace_lifecycle",
            "error.type",
        }
    }
    return span


def sdk_options():
    return {
        "release": RELEASE,
        "environment": "afterlight-lab",
        "server_name": "",
        "traces_sample_rate": 1.0,
        "default_integrations": False,
        "auto_enabling_integrations": False,
        "enable_backpressure_handling": False,
        "auto_session_tracking": False,
        "send_client_reports": False,
        "debug": False,
        "spotlight": False,
        "before_send_span": clean_attributes,
        "data_collection": {"gen_ai": {"inputs": False, "outputs": False}},
    }


class Recorder(Transport):
    """Collect the exact wire serialization of each envelope. No HTTP client."""

    def __init__(self):
        super().__init__()
        self.pending: list[bytes] = []

    def capture_envelope(self, envelope):
        self.pending.append(envelope.serialize())

    def drain(self):
        sentry_sdk.flush(timeout=5)
        envelopes, self.pending = self.pending, []
        if len(envelopes) != 1:
            raise RuntimeError(f"Expected one SDK envelope per run, got {len(envelopes)}")
        return envelopes[0]


@contextmanager
def capture():
    recorder = Recorder()
    sentry_sdk.init(dsn=OFFLINE, transport=recorder, **sdk_options())
    try:
        yield recorder
    finally:
        sentry_sdk.get_client().close(timeout=5)


def start(operation, label, context, extra):
    attrs = {
        "sentry.op": f"gen_ai.{operation}",
        "gen_ai.operation.name": operation,
        "gen_ai.agent.name": AGENT,
        **context,
        **extra,
    }
    # Use the same UTC wall clock for both boundaries, including short children.
    return sentry_sdk.start_span(
        name=f"{operation} {label}", attributes=attrs, start_timestamp=datetime.now(UTC)
    )
