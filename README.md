# Afterlight

[Try the lamp comparison](https://pmn123.github.io/demo-lab/afterlight/). Choose **Compare lamp** to inspect the original and repaired light at the same position. Drag the divider or use the arrow keys to move it.

A lighthouse blinks in a loop. Six frames lose their lamp track, and a cached result quietly returns the wrong frame. Compare three repair policies and inspect the request that led to each prediction.

## Try the saved experiment

Open [index.html](index.html) directly in your browser. Choose **Before**, **Guard only** and **Fixed**. Inspect a mismatched frame, then change the read budget from six to two and select **Replay traces**.

The viewer includes derived display records for 24 phase shifts, three policies and two budgets. With six reads, the original policy patched 14 of 24 clips exactly. The guard alone withheld all 24 patches. The repaired policy matched all 24. These are shifts of one synthetic signal. There is no hosted model or live Sentry service. Durations reflect the original local capture.

## Reproduce locally

Use Python 3.11 or newer in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m afterlight run --phase 0 --budget 6
python -m afterlight serve
```

The local server prints its loopback address. **Run comparison** decodes the original PNGs and collects fresh Sentry SDK spans in memory. Download an envelope only from a fresh run. No raw envelopes ship with this repository.

For an independent local replay, run `python -m afterlight study --out .work/study` with an empty output folder, followed by `python -m afterlight verify --path .work/study`. With Playwright and Chromium available, `node tests/browser.mjs` checks the saved viewer offline.

The [Sentry Python SDK](https://github.com/getsentry/sentry-python) supplies instrumentation and Pillow renders the [original synthetic plates](static/art/ART.md). OpenAI Codex assisted with the design, art generator, code, tests and documentation. The viewer is an independent rendering of local data.
