"""Command-line entry point."""

import argparse
import json
from pathlib import Path

from .film import MODES
from .model import MAX_READS
from .study import build, check_destination, filename, snapshot, verify
from .telemetry import capture


def main():
    parser = argparse.ArgumentParser(prog="python -m afterlight")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser(
        "run", help="run all three cache policies and print their trace summaries"
    )
    demo.add_argument("--phase", type=int, choices=range(24), default=0)
    demo.add_argument("--budget", type=int, choices=range(1, MAX_READS + 1), default=MAX_READS)
    demo.add_argument("--out", type=Path, help="save raw envelopes in a new or empty directory")
    commands.add_parser("study", help="generate a fresh, verified experiment").add_argument(
        "--out", required=True, type=Path
    )
    commands.add_parser("verify", help="replay all saved evidence").add_argument(
        "--path", required=True, type=Path
    )
    commands.add_parser("serve", help="start the local interactive viewer").add_argument(
        "--port", type=int, default=0
    )
    args = parser.parse_args()
    if args.command == "serve":
        from .server import serve

        serve(args.port)
    elif args.command == "verify":
        print(json.dumps(verify(args.path), indent=2))
    elif args.command == "study":
        print(json.dumps(build(args.out), indent=2))
    else:
        if args.out:
            check_destination(args.out)
        print(f"Local SDK capture   |   phase {args.phase:02}   |   up to {args.budget} reads")
        with capture() as sink:
            for mode in MODES:
                v, raw = snapshot(sink, args.phase, mode, args.budget)
                if args.out:
                    (args.out / filename(args.phase, mode, args.budget)).write_bytes(raw)
                print(
                    f"{mode:>6}   {v['patch']:<6}  {v['outcome']:5}  {v['duration']:7.2f} ms  "
                    f"{v['tokensIn']} in + {v['tokensOut']} out   {v['id']}"
                )
                print(
                    "         "
                    + "   ".join(
                        f"{s['requested']}→{s['served']}" for s in v["steps"] if s["kind"] == "tool"
                    )
                )
        print(f"Held-out answer   {v['expected']}   |   no hosted send")


if __name__ == "__main__":
    main()
