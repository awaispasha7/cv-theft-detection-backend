"""Process every video in a folder offline, one process per clip, and write a results report.

    python scripts/batch_offline.py --media ../test-media --configs configs/samples --out data/batch/run1
        [--only GLOB] [--force] [--no-evidence] [--profile overrides.yaml] [--base configs/replay.sample.yaml]
        [--fps N] [--max-hours H] [--rescore]

Sheets next to each config: <stem>.truth.csv, <stem>.incidents.csv, <stem>.thief.csv (thief positions: the person
check). --rescore only re-scores finished runs against the current sheets.
Per run <out>/<stem>/: events/alerts/ledger.jsonl, evidence/, run.log, config.used.yaml, done.json.
<out>/summary.json and <out>/REPORT.md are rebuilt from the done.json files on every invocation (also after
--only, and after a crash or Ctrl-C); a run whose done.json says ok with an unchanged config is skipped (resume)
unless --force. Exit code: 0 when every run is ok, 1 when not, 2 for a refused profile.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.ingest.replay import duration_s
from scripts.score_events import score

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".ts", ".dav"}
_VERDICTS = ["right", "wrong_person", "unknown", "false"]
# config sections that describe the models / behaviour, kept for a video that has no config of its own
_NOT_MODEL = {"cameras", "replay", "offline"}


def deep_merge(a: dict, b: dict) -> dict:
    """b over a: dicts merge key by key, lists and scalars replace."""
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _cam(raw: dict) -> dict:
    return raw["cameras"][0]


def _rois(raw: dict) -> dict:
    return _cam(raw).get("rois") or {}


def load_sheet(path: Path, kind: str, warns: list[str]) -> list[dict] | None:
    """Rows of a truth (time_s,type[,camera]), incidents (start_s,end_s,thief,note) or thief
    (time_s,x,y,incident[,note][,member]) CSV. An incident keeps its row number `n` (bad rows count, blank ones do not). A bad row is skipped with a warning naming file and line; blank rows (Excel's ,,,) are skipped silently.
    None = unusable (wrong header, or rows but none valid): the run is not scored. [] = header only: no theft."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # Excel's plain "CSV" on Windows
        text = raw.decode("cp1252", errors="replace")
    reader = csv.DictReader(text.splitlines())
    need = {"truth": ["time_s", "type"], "incidents": ["start_s", "end_s"], "thief": ["time_s", "x", "y", "incident"]}[kind]
    if not set(need) <= set(reader.fieldnames or []):
        warns.append(f"{path.name} line 1: header must contain {', '.join(need)} (file ignored, run not scored)")
        return None
    rows, seen = [], 0
    for r in reader:
        if not any((v or "").strip() for v in r.values() if isinstance(v, str)):
            continue
        seen += 1
        g = lambda k: (r.get(k) or "").strip()  # noqa: E731
        try:
            if kind == "truth":
                if not g("type"):
                    raise ValueError("no type")
                rows.append({"time_s": float(g("time_s")), "type": g("type"), "camera": g("camera")})
            elif kind == "thief":
                if int(g("incident")) < 1:
                    raise ValueError("incident must be a row number from 1")
                rows.append({"time_s": float(g("time_s")), "x": float(g("x")), "y": float(g("y")),
                             "incident": int(g("incident")), "note": g("note"), "member": g("member")})
            else:
                s, e = float(g("start_s")), float(g("end_s"))
                if e < s:
                    raise ValueError("end_s before start_s")
                rows.append({"start_s": s, "end_s": e, "thief": g("thief"), "note": g("note"), "n": seen})
        except ValueError as ex:
            warns.append(f"{path.name} line {reader.line_num}: {ex} (row skipped)")
    if seen and not rows:
        warns.append(f"{path.name}: no valid row (file ignored, run not scored)")
        return None
    return rows


def discover(media: Path, configs: Path, base: dict) -> tuple[list[dict], list[str]]:
    """-> runs [{stem, video, raw, truth, incidents}] sorted by stem, and warnings."""
    videos = sorted(p for p in media.iterdir() if p.suffix.lower() in VIDEO_EXT and p.is_file())
    by_name = {v.name.lower(): v for v in videos}
    runs, warnings, covered = [], [], set()
    for f in sorted(configs.glob("*.yaml")):
        try:
            raw = yaml.safe_load(f.read_text(encoding="utf-8"))
            cams = raw["cameras"]
            if len(cams) != 1:
                warnings.append(f"config {f.name} has {len(cams)} cameras: only one-camera configs are run (skipped)")
                continue
            v = by_name.get(Path(cams[0].get("rtsp_url") or cams[0].get("source") or "").name.lower())
        except (OSError, yaml.YAMLError, TypeError, KeyError, AttributeError):
            warnings.append(f"config {f.name} cannot be read as a one-camera config (skipped)")
            continue
        if v is None:
            warnings.append(f"config {f.name} matches no video in {media}")
            continue
        cams[0]["rtsp_url"] = str(v.resolve())  # replay the discovered file, whatever the config's own path says
        covered.add(v)
        runs.append({"stem": f.stem, "video": v, "raw": raw})
    stems = {r["stem"] for r in runs}
    for v in videos:
        if v in covered:
            continue
        if v.stem in stems:
            warnings.append(f"config {v.stem}.yaml has the same name as the generated run for {v.name}: that video is skipped")
            continue
        raw = {k: val for k, val in base.items() if k not in _NOT_MODEL}  # model sections only, one camera, no zones
        raw["cameras"] = [{"id": "cam", "rtsp_url": str(v.resolve())}]
        runs.append({"stem": v.stem, "video": v, "raw": raw})
    for r in runs:
        for kind in ("truth", "incidents", "thief"):
            p = configs / f"{r['stem']}.{kind}.csv"
            r[kind] = load_sheet(p, kind, warnings) if p.exists() else None
        known = {inc["n"] for inc in r["incidents"] or []}
        lost = sorted({p["incident"] for p in r["thief"] or []} - known)
        if lost:
            warnings.append(f"{r['stem']}.thief.csv: incident {', '.join(map(str, lost))} is not a row of the incidents"
                            " sheet (those points are ignored)")
    return sorted(runs, key=lambda r: r["stem"]), warnings


def probe(video: Path) -> tuple[float, str]:
    """-> (duration s as the pipeline's decoder sees it, 'WxH'); duration 0 when unreadable."""
    cap = cv2.VideoCapture(str(video))
    size = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
    cap.release()
    return duration_s(str(video)), size


def window_s(raw: dict, duration: float) -> float:
    """Footage seconds the run will replay: the file after the camera offset, cut to offline.seconds."""
    left = max(duration - float(_cam(raw).get("start_offset_s", 0.0)), 0.0)
    cut = (raw.get("offline") or {}).get("seconds")
    return min(left, float(cut)) if cut is not None else left


def time_limit(footage_s: float) -> float:
    return max(600.0, 5 * footage_s)


def run_process(cfg_path: Path, out: Path, fps: float | None, evidence: bool, timeout_s: float) -> dict:
    """The real per-run function: replay_offline.py in its own process. -> {status, footage_s}."""
    cmd = [sys.executable, str(ROOT / "scripts" / "replay_offline.py"), "--config", str(cfg_path), "--out", str(out)]
    if fps:
        cmd += ["--fps", str(fps)]
    if evidence:
        cmd.append("--evidence")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with open(out / "run.log", "w", encoding="utf-8") as log:
        try:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout_s).returncode
            status = "ok" if code == 0 else "failed"
        except subprocess.TimeoutExpired:  # subprocess.run has already killed the child
            status = "timeout"
    m = re.search(r"footage ([\d.]+) s", (out / "run.log").read_text(encoding="utf-8", errors="replace"))
    return {"status": status, "footage_s": float(m.group(1)) if m else 0.0}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def thief_at(points: list[dict], t: float) -> list[tuple[float, float]]:
    """Where one incident's thieves are at t, per member (`member` column; one member when it is empty), joined.
    Per member: interpolated between the points just before and after (one each, at most 3 s apart), else the
    point(s) at the nearest time within 1.5 s (an unnamed group has several), else none."""
    out = []
    for m in sorted({p.get("member") or "" for p in points}):
        mine = [p for p in points if (p.get("member") or "") == m]
        before, after = [p for p in mine if p["time_s"] <= t], [p for p in mine if p["time_s"] >= t]
        if before and after:
            t0, t1 = max(p["time_s"] for p in before), min(p["time_s"] for p in after)
            a, b = [p for p in before if p["time_s"] == t0], [p for p in after if p["time_s"] == t1]
            if t1 - t0 <= 3 and len(a) == len(b) == 1:
                k = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                out.append((a[0]["x"] + k * (b[0]["x"] - a[0]["x"]), a[0]["y"] + k * (b[0]["y"] - a[0]["y"])))
                continue
        near = sorted((abs(p["time_s"] - t), p["time_s"]) for p in mine if abs(p["time_s"] - t) <= 1.5)
        out += [(p["x"], p["y"]) for p in mine if near and p["time_s"] == near[0][1]]
    return out


def _person_boxes(alert: dict) -> list[list[float]]:
    p = alert.get("payload") or {}
    return p.get("person_boxes") or ([p["bbox"]] if p.get("bbox") else [])  # `bbox`: alerts of the first I1 runs


def _on_thief(boxes: list[list[float]], pts: list[tuple[float, float]]) -> bool:
    for box in boxes:
        gx, gy = 0.05 * (box[2] - box[0]), 0.05 * (box[3] - box[1])  # the box grown by 10 %
        if any(box[0] - gx <= x <= box[2] + gx and box[1] - gy <= y <= box[3] + gy for x, y in pts):
            return True
    return False


def score_incidents(alerts: list[dict], incidents: list[dict], thief: list[dict] | None = None) -> dict:
    """Detected = an alert that was open at some time in [start_s - 2, end_s + 5] (first ts_ms to last_ts_ms);
    false alerts = alerts that touch no window.
    With thief points (time_s, x, y, incident) each alert also gets a verdict: right = a thief point of a window it
    touches lies in one of its person boxes (payload.person_boxes) at its first time; wrong_person = a thief point is
    near in time but outside the boxes; unknown = no thief point near in time (or no box); false = outside every
    window. An incident is right (True), not on the thief (False: missed, or only wrong_person) or not checked (None:
    detected, but every alert in its window is unknown)."""
    span = [(a["ts_ms"] / 1000, a.get("last_ts_ms", a["ts_ms"]) / 1000) for a in alerts]
    res, inside, verdict = [], set(), ["false"] * len(alerts)
    for n, inc in enumerate(incidents, 1):
        n = inc.get("n", n)
        lo, hi = inc["start_s"] - 2, inc["end_s"] + 5
        hit = [i for i, (t0, t1) in enumerate(span) if t0 <= hi and t1 >= lo]
        inside.update(hit)
        first = min((span[i][0] for i in hit), default=None)
        row = {**inc, "detected": bool(hit), "delay_s": round(first - inc["start_s"], 1) if hit else None}
        if thief is not None:
            pts, mine = [p for p in thief if p["incident"] == n], []
            for i in hit:
                at, boxes = thief_at(pts, span[i][0]), _person_boxes(alerts[i])
                v = "right" if _on_thief(boxes, at) else "wrong_person" if at and boxes else "unknown"
                mine.append(v)
                verdict[i] = min(verdict[i], v, key=_VERDICTS.index)  # the best verdict over the windows it touches
            row["right"] = True if "right" in mine else False if not mine or "wrong_person" in mine else None
        res.append(row)
    out = {"incidents": res, "detected": sum(r["detected"] for r in res), "total": len(res),
           "false_alerts": len(alerts) - len(inside)}
    if thief is not None:
        out.update(verdicts=verdict, right_detected=sum(r["right"] is True for r in res),
                   unchecked=sum(r["right"] is None for r in res),
                   wrong_alerts=sum(v in ("false", "wrong_person") for v in verdict),
                   wrong_person=verdict.count("wrong_person"), unknown_alerts=verdict.count("unknown"))
    return out


def analyse(out: Path, truth: list[dict] | None, incidents: list[dict] | None, thief: list[dict] | None = None) -> dict:
    events, alerts = _jsonl(out / "events.jsonl"), _jsonl(out / "alerts.jsonl")
    res = {"events": dict(sorted(Counter(e["type"] for e in events).items())),
           "alerts": [{"ts_s": round(a["ts_ms"] / 1000, 1), "type": a["type"], "severity": a["severity"],
                       "subject_id": a.get("subject_id"), "snapshot": (a.get("evidence") or {}).get("snapshot"),
                       "clip": (a.get("evidence") or {}).get("clip"), "person_boxes": _person_boxes(a)}
                      for a in alerts]}
    if truth is not None:
        res["truth"] = score(events, truth)
        like = [{**e, "type": "pick"} if e["type"] == "unknown_product_pick" else e for e in events]
        res["pick_like"] = score(like, [r for r in truth if r["type"] == "pick"]).get("pick")
    if incidents is not None:
        # a clip without a theft needs no thief sheet: every alert there is false
        res["incident_score"] = score_incidents(alerts, incidents, thief if thief is not None or incidents else [])
        for x, v in zip(res["alerts"], res["incident_score"].get("verdicts", [])):
            x["verdict"] = v
    return res


def _fmt_dur(s: float) -> str:
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m" if s >= 3600 else f"{int(s // 60)}m{int(s % 60):02d}s"


def _read_done(p: Path) -> dict | None:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return {"stem": p.parent.name, "video": "?", "status": "failed", "error": "unreadable result", "footage_s": 0.0,
                "wall_s": 0.0, "resolution": "?", "no_zones": False, "analysis": {}}


def _is_done(rd: Path, cfg_text: str) -> bool:
    d = _read_done(rd / "done.json")
    try:
        return bool(d) and d["status"] == "ok" and "analysis_error" not in d and (rd / "config.used.yaml").read_text(encoding="utf-8") == cfg_text
    except OSError:
        return False


def _link(label: str, stem: str, rel: str) -> str:
    t = f"{stem}/evidence/{rel}"
    return f"[{label}](<{t}>)" if " " in t else f"[{label}]({t})"


def report(out: Path, stems: list[str], selected: set[str], warnings: list[str]) -> tuple[dict, str]:
    done = [d for s in stems if (d := _read_done(out / s / "done.json"))]
    ok = [d for d in done if d["status"] == "ok" and "analysis_error" not in d]
    scored = [d for d in ok if "incident_score" in d["analysis"]]
    footage, wall = sum(d["footage_s"] for d in ok), sum(d["wall_s"] for d in ok)
    sc_h = sum(d["footage_s"] for d in scored) / 3600
    false = sum(d["analysis"]["incident_score"]["false_alerts"] for d in scored)
    checked = [d["analysis"]["incident_score"] for d in scored if "verdicts" in d["analysis"]["incident_score"]]
    ch_h = sum(d["footage_s"] for d in scored if "verdicts" in d["analysis"]["incident_score"]) / 3600
    wrong = sum(c["wrong_alerts"] for c in checked)
    not_run = [s for s in stems if s in selected and not (out / s / "done.json").exists()]
    t = {
        "videos": len({d["video"] for d in done}), "runs": len(done), "runs_planned": len(stems),
        "footage_hours": round(footage / 3600, 3), "wall_s": round(wall, 1),
        "speed_factor": round(footage / wall, 2) if wall else None,
        "incidents_detected": sum(d["analysis"]["incident_score"]["detected"] for d in scored),
        "incidents_total": sum(d["analysis"]["incident_score"]["total"] for d in scored),
        "false_alerts": false, "false_alerts_per_hour": round(false / sc_h, 2) if sc_h else None,
        "scored_hours": round(sc_h, 3), "scored_runs": len(scored),
        "incidents_right": sum(c["right_detected"] for c in checked), "incidents_checked": sum(c["total"] for c in checked),
        "incidents_unchecked": sum(c.get("unchecked", 0) for c in checked),
        "wrong_alerts": wrong, "wrong_alerts_per_hour": round(wrong / ch_h, 2) if ch_h else None,
        "unknown_alerts": sum(c["unknown_alerts"] for c in checked), "checked_hours": round(ch_h, 3),
        "checked_runs": len(checked),
        "runs_not_ok": len(done) - len(ok), "runs_not_run": len(not_run),
        "runs_not_selected": len(stems) - len(done) - len(not_run),
    }
    summary = {"totals": t, "warnings": warnings, "runs": done}
    per_h = f", {t['wrong_alerts_per_hour']} per hour" if ch_h else ""
    L = ["# Batch report", "",
         f"- Videos: {t['videos']}, runs: {t['runs']} of {t['runs_planned']}",
         f"- Footage: {t['footage_hours']} h (ok runs), wall time {_fmt_dur(wall)}, speed x{t['speed_factor'] or '-'}",
         f"- Incidents detected: {t['incidents_detected']} of {t['incidents_total']} (ok runs with an incidents sheet)",
         f"- {false} false alerts in {t['scored_hours']} hours of footage with an incidents sheet ({len(scored)} runs)"
         + (f", {t['false_alerts_per_hour']} per hour" if sc_h else ""),
         f"- Person check ({len(checked)} runs with a thief sheet or no theft, {t['checked_hours']} h): "
         f"{t['incidents_right']} of {t['incidents_checked']} incidents with an alert on the thief "
         f"({t['incidents_unchecked']} not checkable); {wrong} wrong alerts "
         f"(false or wrong person){per_h}; "
         f"{t['unknown_alerts']} alerts not checkable (no thief point near in time)",
         f"- Runs failed, timed out or unreadable: {t['runs_not_ok']}; not run: {t['runs_not_run']}; "
         f"not selected: {t['runs_not_selected']}", ""]
    L += [f"WARNING: {w}" for w in warnings] + ([""] if warnings else [])
    L += ["| run | footage | resolution | speed | events | alerts | incidents | false alerts | status |",
          "|---|---|---|---|---|---|---|---|---|"]
    by = {d["stem"]: d for d in done}
    for s in stems:
        d = by.get(s)
        if d is None:
            L.append(f"| {s} | - | - | - | - | - | - | - | {'not run' if s in selected else 'not selected'} |")
            continue
        a = d["analysis"]
        inc = a.get("incident_score")
        good = d in ok
        ev = ", ".join(f"{k} {v}" for k, v in a.get("events", {}).items()) or "-"
        status = d["status"] + (" (analysis failed)" if "analysis_error" in d else "") + (" (no zones drawn)" if d["no_zones"] else "")
        if any("no detector model file" in w for w in d.get("model_warnings", [])):
            status += " - ran WITHOUT a detection model"
        inc_s = (f"{inc['detected']}/{inc['total']}" if inc else "-") if good else "not scored"
        false_s = (inc["false_alerts"] if inc else "-") if good else "not scored"
        if good and inc and "verdicts" in inc:
            inc_s += f" (right person {inc['right_detected']})"
            false_s = f"{false_s} (wrong {inc['wrong_alerts']}, unknown {inc['unknown_alerts']})"
        spd = "x%.1f" % (d["footage_s"] / d["wall_s"]) if good and d["wall_s"] else "-"
        L.append(f"| {s} | {_fmt_dur(d['footage_s'])} | {d['resolution']} | {spd} | {ev} | {len(a.get('alerts', []))} | "
                 f"{inc_s} | {false_s} | {status} |")
    for d in done:
        L += ["", f"## {d['stem']}", ""]
        if d["status"] != "ok":
            L.append(f"FAILED: {d['status']}{(' - ' + d['error']) if d.get('error') else ''}. Not scored. See {d['stem']}/run.log.")
        if "analysis_error" in d:
            L.append(f"Results could not be analysed (not scored): {d['analysis_error']}")
        if d["no_zones"]:
            L.append("No zones drawn: people are tracked but no alert can be raised.")
        L += [f"WARNING in run.log: {w}" for w in d.get("model_warnings", [])]
        a = d["analysis"]
        rows = {**a.get("truth", {}), **({"pick-like (pick or unknown_product_pick)": a["pick_like"]} if a.get("pick_like") else {})}
        if rows:
            L += ["| truth check | truth | found | missed | false alarms |", "|---|---|---|---|---|"]
            L += [f"| {k} | {v['truth']} | {v['found']} | {v['missed']} | {v['false_alarms']} |" for k, v in rows.items()]
            L.append("")
        for i in (a.get("incident_score") or {}).get("incidents", []):
            L.append(f"- incident {i['start_s']}-{i['end_s']} s ({i.get('note', '')}): "
                     + (f"detected after {i['delay_s']} s" if i["detected"] else "MISSED")
                     + ({True: ", right person", False: ", NOT on the thief", None: ", person not checked"}[i["right"]]
                        if i["detected"] and "right" in i else ""))
        L += [f"- {x['ts_s']} s  {x['type']}  {x['severity']}  person {x['subject_id']}"
              + (f"  [{x['verdict']}]" if x.get("verdict") else "")
              + "".join("  " + _link(n, d["stem"], x[n]) for n in ("snapshot", "clip") if x[n]) for x in a.get("alerts", [])]
    return summary, "\n".join(L) + "\n"


def main(argv: list[str] | None = None, runner=run_process) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--media", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--base", default=str(ROOT / "configs" / "replay.sample.yaml"))
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--rescore", action="store_true", help="only re-score finished runs against the current sheets")
    args = ap.parse_args(argv)

    out, configs, media = Path(args.out).resolve(), Path(args.configs).resolve(), Path(args.media).resolve()
    base = yaml.safe_load(Path(args.base).resolve().read_text(encoding="utf-8"))
    profile = (yaml.safe_load(Path(args.profile).resolve().read_text(encoding="utf-8")) or {}) if args.profile else {}
    if "cameras" in profile:
        print("ERROR: the profile may not contain `cameras:` (every clip has its own camera)")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    all_runs, warnings = discover(media, configs, base)
    for w in warnings:
        print(f"WARNING: {w}")
    runs = [r for r in all_runs if not args.only or fnmatch.fnmatch(r["stem"], args.only)]
    for r in runs:
        r["raw"] = deep_merge(r["raw"], profile)
        r["cfg_text"] = yaml.safe_dump(r["raw"], sort_keys=False)
        r["duration_s"], r["resolution"] = probe(r["video"])
        r["footage_est"] = window_s(r["raw"], r["duration_s"])
    todo = [r for r in runs if args.force or not _is_done(out / r["stem"], r["cfg_text"])]
    if args.rescore:
        todo = []
        for r in runs:
            p = out / r["stem"] / "done.json"
            d = _read_done(p)
            if d and d["status"] == "ok":
                d.pop("analysis_error", None)
                try:
                    d["analysis"] = analyse(p.parent, r["truth"], r["incidents"], r["thief"])
                except Exception as e:  # same as after a run: recorded, not fatal
                    d["analysis"], d["analysis_error"] = {}, f"{type(e).__name__}: {e}"
                p.write_text(json.dumps(d, indent=1), encoding="utf-8")

    t_batch, spent, footage_done = time.perf_counter(), 0.0, 0.0
    try:
        for i, r in enumerate(todo, 1):
            if args.max_hours is not None and (time.perf_counter() - t_batch) > args.max_hours * 3600:
                print(f"--max-hours reached: {len(todo) - i + 1} runs not started")
                break
            rd = out / r["stem"]
            rd.mkdir(parents=True, exist_ok=True)
            changed = (rd / "config.used.yaml").exists() and _read_done(rd / "done.json") is not None \
                and (rd / "config.used.yaml").read_text(encoding="utf-8") != r["cfg_text"] and not args.force
            for n in ("done.json", "events.jsonl", "alerts.jsonl", "ledger.jsonl", "run.log"):
                (rd / n).unlink(missing_ok=True)  # nothing of an earlier run may be read as this run's result
            shutil.rmtree(rd / "evidence", ignore_errors=True)
            (rd / "config.used.yaml").write_text(r["cfg_text"], encoding="utf-8")
            print(f"[{i}/{len(todo)}] start {r['stem']} ({_fmt_dur(r['footage_est'])} of footage"
                  f"{', settings changed since the last run' if changed else ''})", flush=True)
            t0, error = time.perf_counter(), None
            if r["duration_s"] <= 0:
                res, error = {"status": "failed", "footage_s": 0.0}, "cannot read video"
            else:
                try:
                    res = runner(rd / "config.used.yaml", rd, args.fps, not args.no_evidence, time_limit(r["footage_est"]))
                except Exception as e:  # one bad clip must not stop the batch
                    res, error = {"status": "failed", "footage_s": 0.0}, f"{type(e).__name__}: {e}"
            wall = time.perf_counter() - t0
            done = {"stem": r["stem"], "video": r["video"].name, "status": res["status"], "error": error,
                    "footage_s": res["footage_s"], "wall_s": round(wall, 1), "resolution": r["resolution"],
                    "no_zones": not any(_rois(r["raw"]).get(k) for k in ("shelves", "exits", "checkouts")),
                    "model_warnings": [], "analysis": {}}
            try:
                log = (rd / "run.log").read_text(encoding="utf-8", errors="replace") if (rd / "run.log").exists() else ""
                done["model_warnings"] = [x for x in log.splitlines() if x.startswith("WARNING:") and "model file" in x][:5]
                if res["status"] == "ok":
                    done["analysis"] = analyse(rd, r["truth"], r["incidents"], r["thief"])
            except Exception as e:  # a torn result file must not stop the batch or block the resume
                done["analysis"], done["analysis_error"] = {}, f"{type(e).__name__}: {e}"
            (rd / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
            spent, footage_done = spent + wall, footage_done + r["footage_est"]
            eta = sum(x["footage_est"] for x in todo[i:]) * spent / footage_done if footage_done else 0
            print(f"[{i}/{len(todo)}] {r['stem']} {res['status']}, {_fmt_dur(wall)}, "
                  f"speed x{res['footage_s'] / wall if wall else 0:.1f}, ETA {_fmt_dur(eta)}", flush=True)
    finally:
        summary, text = report(out, [r["stem"] for r in all_runs], {r["stem"] for r in runs}, warnings)
        (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        (out / "REPORT.md").write_text(text, encoding="utf-8")
        print(f"report -> {out / 'REPORT.md'}")
    t = summary["totals"]
    return 0 if t["runs_not_ok"] + t["runs_not_run"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
