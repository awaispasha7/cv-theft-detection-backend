"""Score an events.jsonl against a hand-labelled truth CSV (columns time_s,type[,camera]).

    python scripts/score_events.py --events data/replay/run1/events.jsonl --truth truth.csv [--tolerance-s 3] [--start-ms 0] [--json]
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict

import numpy as np
from scipy.optimize import linear_sum_assignment

_NO_MATCH = 1e9


def score(events: list, truth: list[dict], tolerance_s: float = 3.0, start_ms: int = 0) -> dict:
    """Per type, one-to-one: the most truth rows matched to an event of their type (and camera, when the
    row names one) within the tolerance, then the closest such matching. Events are dicts or Event objects."""
    events = [e if isinstance(e, dict) else asdict(e) for e in events]
    truth = [(float(r["time_s"]), r["type"].strip(), (r.get("camera") or "").strip()) for r in truth]
    out = {}
    for typ in sorted({r[1] for r in truth} | {e["type"] for e in events}):
        rows = [r for r in truth if r[1] == typ]
        evs = [e for e in events if e["type"] == typ]
        cost = np.full((len(rows), len(evs)), _NO_MATCH)
        for i, (t, _, cam) in enumerate(rows):
            for j, e in enumerate(evs):
                d = abs((e["ts_ms"] - start_ms) / 1000 - t)
                if d <= tolerance_s and (not cam or e["camera_id"] == cam):
                    cost[i, j] = d
        ri, ci = linear_sum_assignment(cost)
        hit = int((cost[ri, ci] < _NO_MATCH).sum())
        n_truth, n_events = len(rows), len(evs)
        out[typ] = {
            "truth": n_truth,
            "found": hit,
            "missed": n_truth - hit,
            "false_alarms": n_events - hit,
            "recall": hit / n_truth if n_truth else None,
            "precision": hit / n_events if n_events else None,
        }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--tolerance-s", type=float, default=3.0)
    ap.add_argument("--start-ms", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    with open(args.events, encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    with open(args.truth, encoding="utf-8-sig", newline="") as f:  # -sig: Excel's "CSV UTF-8" starts with a BOM
        truth = list(csv.DictReader(f))

    result = score(events, truth, args.tolerance_s, args.start_ms)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    def fmt(x: float | None) -> str:
        return "-" if x is None else f"{x:.2f}"

    print(f"{'type':<16}{'truth':>6}{'found':>6}{'missed':>7}{'false':>6}{'recall':>8}{'prec':>7}")
    for typ, s in result.items():
        print(
            f"{typ:<16}{s['truth']:>6}{s['found']:>6}{s['missed']:>7}{s['false_alarms']:>6}"
            f"{fmt(s['recall']):>8}{fmt(s['precision']):>7}"
        )


if __name__ == "__main__":
    main()
