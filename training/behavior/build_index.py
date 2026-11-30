"""Build the behaviour sample index from downloaded MEVA clips.

python -I training/behavior/build_index.py   ->  datasets/behavior/{samples.csv, boxes/, splits.json, ATTRIBUTION.md}
Contract columns: sample_id,dataset,split,video,fps,t0_s,t1_s,actor_id,label,src_label,box_file,min_h_px,med_h_px
Box files cover the span and the span middle +- BOX_MARGIN_S (as far as the actor is tracked), so a tube of any
allowed window gets a real box on every frame; t0_s/t1_s and min_h/med_h stay those of the span.
"""
import csv, hashlib, json, os, statistics, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:  # also under `python -I`
    sys.path.insert(0, ROOT)
from training.behavior import meva_fetch as mf  # noqa: E402
from training.behavior.tubes import ALLOWED_WINDOWS_S  # noqa: E402

OUT = os.environ.get("BEHAVIOR_DIR", r"D:\CV-Theft-Detection\datasets\behavior")
COLS = "sample_id,dataset,split,video,fps,t0_s,t1_s,actor_id,label,src_label,box_file,min_h_px,med_h_px".split(",")
LABEL_ORDER = ["pickup", "putback", "handover", "theft", "pay", "normal"]
MIN_BOXES = 3
BOX_MARGIN_S = max(ALLOWED_WINDOWS_S) / 2  # half the longest tube window


def compact(g: dict) -> tuple:
    """{frame: (x1, y1, x2, y2)} -> (sorted frames, N x 4 boxes): ~10x less memory than the parsed dict (all 157
    clips' parsed geom took 5.5 GB; with every normal candidate's box list the full build hit Windows' commit limit)."""
    f = sorted(g)
    return np.array(f, np.int64), np.array([g[k] for k in f], np.float64).reshape(-1, 4)


def clip_samples(stem, row, info, acts, types, geom, dropped=None, same_person=None):
    """-> (positives, normal_candidates) as dicts with frame ranges; geometry already in 960x540 px.
    `boxes` cover the span and its middle +- BOX_MARGIN_S, `h` = box heights inside the span only.
    Positives with fewer than MIN_BOXES boxes in their span are counted per label into `dropped`. Normal candidates
    carry `make` instead of boxes (most are dropped by pick_normal): write_all builds the kept ones.
    A normal window is also dropped (counted in `same_person`) when another person actor has a NOT_NORMAL span in
    the window's widest tube window and its box overlaps this actor's with IoU > 0.5 on a shared frame: MEVA gives
    activity actors their own track ids, so that is the same person seen under another id."""
    geom = {a: g if isinstance(g, tuple) else compact(g) for a, g in geom.items()}
    fps = info["fps"]
    sx, sy = mf.OUT_W / info["src_w"], mf.OUT_H / info["src_h"]
    persons = {a for a, t in types.items() if t == "person" and a in geom}
    margin = BOX_MARGIN_S * fps
    dropped = Counter() if dropped is None else dropped
    same_person = Counter() if same_person is None else same_person

    def where(actor, f0, f1):
        f = geom[actor][0]
        return int(np.searchsorted(f, f0, "left")), int(np.searchsorted(f, f1, "right"))

    def boxes(actor, f0, f1):
        i, j = where(actor, f0, f1)
        f, b = geom[actor][0][i:j].tolist(), geom[actor][1][i:j].tolist()
        return [[round(t / fps, 3), round(x1 * sx, 1), round(y1 * sy, 1), round(x2 * sx, 1), round(y2 * sy, 1)]
                for t, (x1, y1, x2, y2) in zip(f, b)]

    def sample(actor, f0, f1, label, src, lazy=False):
        i, j = where(actor, f0, f1)
        s = {"actor": actor, "f0": f0, "f1": f1, "label": label, "src": src, "n_span": j - i}
        if lazy:
            s["make"] = lambda: sample(actor, f0, f1, label, src)
            return s
        mid = (f0 + f1) / 2
        s["h"] = [b[4] - b[2] for b in boxes(actor, f0, f1)]
        s["boxes"] = boxes(actor, min(f0, mid - margin), max(f1, mid + margin))
        return s

    pos, busy = [], {}
    for a in acts:
        for actor in a["actors"]:
            if actor in persons:
                for s in a["spans"].get(actor) or [(a["t0"], a["t1"])]:
                    if a["name"] in mf.NOT_NORMAL:
                        busy.setdefault(actor, []).append(s)
        if a["name"] not in mf.LABELS:
            continue
        for actor in a["actors"]:
            if actor not in persons:
                continue
            sp = a["spans"].get(actor) or [(a["t0"], a["t1"])]  # an actor without its own timespan
            s = sample(actor, min(x[0] for x in sp), max(x[1] for x in sp), mf.LABELS[a["name"]], a["name"])
            if s["n_span"] >= MIN_BOXES:
                pos.append(s)
            else:
                dropped[s["label"]] += 1
    def is_other_id(actor, f0, f1):
        lo, hi = (f0 + f1) / 2 - margin, (f0 + f1) / 2 + margin
        i, j = where(actor, lo, hi)
        fa, ba = geom[actor][0][i:j], geom[actor][1][i:j]
        for other, sp in busy.items():
            for s0, s1 in sp:
                if other == actor or s1 < lo or s0 > hi:
                    continue
                k, m = where(other, max(lo, s0), min(hi, s1))
                _, ia, ib = np.intersect1d(fa, geom[other][0][k:m], return_indices=True)
                if not len(ia):
                    continue
                p, q = ba[ia], geom[other][1][k:m][ib]
                w = np.clip(np.minimum(p[:, 2], q[:, 2]) - np.maximum(p[:, 0], q[:, 0]), 0, None)
                h = np.clip(np.minimum(p[:, 3], q[:, 3]) - np.maximum(p[:, 1], q[:, 1]), 0, None)
                inter = w * h
                union = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]) + (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1]) - inter
                if np.any(inter > 0.5 * np.maximum(union, 1e-9)):
                    return True
        return False

    spans = {a: (int(geom[a][0][0]), int(geom[a][0][-1])) for a in persons}
    wins = mf.normal_windows(spans, busy, fps, n_every=1)
    kept = [w for w in wins if not is_other_id(*w)]
    same_person["n"] += len(wins) - len(kept)
    norm = [sample(a, f0, f1, "normal", "none", lazy=True) for a, f0, f1 in kept]
    return [x for x in pos], [n for n in norm if n["n_span"] >= MIN_BOXES]


def pick_normal(cands, n_pos):
    """Every n-th candidate window (deterministic, in clip/actor/time order) so normal ~ positives."""
    n = max(1, round(len(cands) / max(1, n_pos)))
    return n, cands[::n]


def write_all(clips, norm_every=None, planned=None):
    os.makedirs(os.path.join(OUT, "boxes"), exist_ok=True)
    P, N, dropped, skipped, same_person = [], [], Counter(), {}, Counter()
    for c in clips:
        w, h = c["info"]["src_w"], c["info"]["src_h"]
        if w < h:  # the 960x540 re-encode squashed a portrait source (G639: 1072x1920) 3.2x
            skipped[c["stem"]] = f"portrait source {w}x{h}"
            continue
        pos, norm = clip_samples(c["stem"], c["row"], c["info"], c["acts"], c["types"], c["geom"], dropped, same_person)
        for s in pos + norm:
            s.update(stem=c["stem"], row=c["row"], info=c["info"])
        P += pos
        N += norm
    n_every, N = pick_normal(N, len(P)) if norm_every is None else (norm_every, N[::norm_every])
    for s in N:
        s.update(s.pop("make")())
    rows = []
    for s in P + N:
        fps = s["info"]["fps"]
        hs = s["h"]
        sid = f"meva_{s['stem']}_a{s['actor']}_f{s['f0']}_{s['label']}"
        bf = os.path.join("boxes", sid + ".json")
        with open(os.path.join(OUT, bf), "w") as f:
            json.dump(s["boxes"], f, separators=(",", ":"))
        rows.append({"sample_id": sid, "dataset": "meva", "split": mf.split_of(s["row"]["date"]),
                     "video": os.path.join(mf.ROOT, "video960", s["row"]["date"], s["stem"] + ".mp4"),
                     "fps": round(fps, 4), "t0_s": round(s["f0"] / fps, 3), "t1_s": round((s["f1"] + 1) / fps, 3),
                     "actor_id": s["actor"], "label": s["label"], "src_label": s["src"], "box_file": bf,
                     "min_h_px": round(min(hs), 1), "med_h_px": round(statistics.median(hs), 1)})
    rows.sort(key=lambda r: r["sample_id"])
    path = os.path.join(OUT, "samples.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    counts = {s: {l: sum(r["split"] == s and r["label"] == l for r in rows) for l in LABEL_ORDER} for s in mf.SPLIT_DATES}
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(OUT, "splits.json"), "w") as f:
        json.dump({"partial": planned is not None and len(clips) < planned, "clips_indexed": len(clips) - len(skipped),
                   "clips_planned": planned, "skipped_clips": skipped, "rule": mf.SPLIT_RULE, "dates": mf.SPLIT_DATES,
                   "normal_every_nth_window": n_every, "box_margin_s": BOX_MARGIN_S,
                   "dropped_positives_min_boxes": dict(dropped),
                   "normal_dropped_same_person": same_person["n"], "counts": counts, "samples_csv_sha256": sha},
                  f, indent=1)
    with open(os.path.join(OUT, "ATTRIBUTION.md"), "w") as f:
        f.write(ATTRIBUTION)
    return rows, counts


ATTRIBUTION = """# Attribution

Video and annotations: MEVA (Multiview Extended Video with Activities), Kitware, Inc., for IARPA DIVA.
Source: https://mevadata.org and https://gitlab.kitware.com/meva/meva-data-repo
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/ (video terms: https://mevadata.org/resources/MEVA-data-license.txt).

Changes made: clips re-encoded to 960x540 H.264 without audio; annotations converted to per-actor window
samples (samples.csv, boxes/*.json) with labels remapped to this project's names. Not endorsed by Kitware or IARPA.
Only the `drops-123-r13` video drop is used (not `drop-4-hadcv22`).
"""


def _load(job):
    r, e = job
    meta = mf.p("video960", r["date"], r["stem"] + ".mp4.json")
    d = lambda k: mf.load_yaml(mf.p("annotations", e["root"], e["date"], e["hour"], f"{r['stem']}.{k}.yml"))
    with open(meta) as f:
        info = json.load(f)
    return {"stem": r["stem"], "row": r, "info": info, "acts": mf.parse_activities(d("activities")),
            "types": mf.parse_types(d("types")), "geom": {a: compact(g) for a, g in mf.parse_geom(d("geom")).items()}}


def load_clips():
    with open(mf.p("clips.csv")) as f:
        rows = list(csv.DictReader(f))
    with open(mf.p("annotations", "index.json")) as f:
        idx = json.load(f)
    rows = [r for r in rows if os.path.exists(mf.p("video960", r["date"], r["stem"] + ".mp4.json"))]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:  # polite: <= 4 parallel; geom files take ~1 min each
        list(ex.map(mf.dl_ann, [(r["stem"], idx[r["stem"]], k) for r in rows for k in ("types", "geom")]))
    with ProcessPoolExecutor(3) as ex:  # YAML parsing is CPU-bound (~40 min for 157 clips in one process)
        return list(ex.map(_load, [(r, idx[r["stem"]]) for r in rows]))


if __name__ == "__main__":
    rows, counts = write_all(load_clips(), planned=sum(1 for _ in open(mf.p("clips.csv"))) - 1)
    print(len(rows), "samples")
    for s, c in counts.items():
        print(s, c)
