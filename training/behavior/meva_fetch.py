"""MEVA KF1 (CC BY 4.0): annotations, clip choice, download, 960x540 re-encode. Resumable.

Steps (each skips finished work):  python training/behavior/meva_fetch.py list | acts | choose | fetch [--gb N]
Public files only: GitLab raw API (<= 4 parallel) and the anonymous S3 bucket over HTTPS.
"""
import argparse, csv, gzip, json, os, re, shutil, subprocess, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import yaml

ROOT = os.environ.get("MEVA_DIR", r"D:\CV-Theft-Detection\datasets\meva")
GL = "https://gitlab.kitware.com/api/v4/projects/4078/repository"
ANN = "annotation/DIVA-phase-2/MEVA/"
ROOTS = ("kitware-meva-training", "kitware")  # training-level first: wins on duplicate clips
S3 = "https://mevadata-public-01.s3.us-east-1.amazonaws.com/"
S3_PREFIX = "drops-123-r13/"  # NOT drop-4-hadcv22 (barred from ActEV training)
OUT_W, OUT_H = 960, 540
FREE_FLOOR = 15 * 2**30
BUDGET_XFER = 25e9
BUDGET_KEPT = 10e9

# MEVA activity -> our label. Order = priority when the same name maps once.
LABELS = {"person_picks_up_object": "pickup", "person_puts_down_object": "putback",
          "person_transfers_object": "handover", "person_steals_object": "theft",
          "person_purchases": "pay"}
NOT_NORMAL = set(LABELS) | {"hand_interacts_with_person"}
WEIGHT = {"theft": 40, "pay": 40, "handover": 8, "pickup": 1, "putback": 1}

# split rule, written once: by recording date, all cameras of a date together
SPLIT_DATES = {"train": ["2018-03-05", "2018-03-07", "2018-03-09", "2018-03-11"],
               "val": ["2018-03-12", "2018-03-14"], "test": ["2018-03-13", "2018-03-15"]}
SPLIT_RULE = ("by recording date, all cameras of a date together: train 03-05/07/09/11, val 03-12 (+03-14 if "
              "present), test 03-13/03-15")


def split_of(date):
    for s, ds in SPLIT_DATES.items():
        if date in ds:
            return s
    return None


# ---- KPF parsing (yaml.safe_load only) ----
def load_yaml(path):
    with open(path, "rb") as f:
        return yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or []


def parse_activities(items):
    """-> [{name, src, t0, t1, actors:[id,...]}]; frames are at the clip's frame rate."""
    out = []
    for it in items:
        a = it.get("act") if isinstance(it, dict) else None
        if not a:
            continue
        name = max(a["act2"], key=a["act2"].get)
        spans = [s["tsr0"] for s in a.get("timespan", []) if "tsr0" in s]
        if not spans:
            continue
        out.append({"name": name, "t0": min(s[0] for s in spans), "t1": max(s[1] for s in spans),
                    "actors": [x["id1"] for x in a.get("actors", [])],
                    "spans": {x["id1"]: [(s["tsr0"][0], s["tsr0"][1]) for s in x.get("timespan", []) if "tsr0" in s]
                              for x in a.get("actors", [])}})
    return out


def parse_types(items):
    return {it["types"]["id1"]: max(it["types"]["cset3"], key=it["types"]["cset3"].get)
            for it in items if isinstance(it, dict) and "types" in it}


def parse_geom(items):
    """-> {actor_id: {frame: (x1,y1,x2,y2)}} in source pixels."""
    out = defaultdict(dict)
    for it in items:
        g = it.get("geom") if isinstance(it, dict) else None
        if g and "g0" in g:
            out[g["id1"]][g["ts0"]] = tuple(float(v) for v in str(g["g0"]).split())
    return out


def activity_counts(acts):
    return Counter(LABELS[a["name"]] for a in acts if a["name"] in LABELS)


# ---- normal-window rule: deterministic ----
def normal_windows(person_spans, busy, fps, n_every=3, win_s=2.0):
    """person_spans {actor: (f0, f1)} tracked frame range; busy {actor: [(f0,f1)]} frames inside any
    non-normal activity. Cuts each actor's range into consecutive 2 s windows, keeps every n_every-th
    window (index 0, n, 2n, ...) that does not overlap a busy span. -> [(actor, f0, f1)]"""
    w = int(round(win_s * fps))
    out = []
    for actor in sorted(person_spans):
        f0, f1 = person_spans[actor]
        for k, s in enumerate(range(f0, f1 - w + 2, w)):
            if k % n_every:
                continue
            e = s + w - 1
            if any(s <= b1 and e >= b0 for b0, b1 in busy.get(actor, [])):
                continue
            out.append((actor, s, e))
    return out


# ---- http ----
def get(url, dest=None, tries=4, timeout=60):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "meva-fetch/1.0 (research)", "Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                gz = r.headers.get("Content-Encoding") == "gzip"
                if dest is None:
                    return gzip.decompress(r.read()) if gz else r.read()
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    f.write(gzip.decompress(r.read()) if gz else r.read())
                os.replace(tmp, dest)
                return None
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def get_resumable(url, dest, min_bps=300_000, window_s=15, max_stalls=40):
    """Download with Range resume. A connection slower than min_bps over window_s is dropped and the
    transfer resumes on a new connection (the S3 endpoint stalls per connection, not per network)."""
    tmp = dest + ".part"
    t_all = time.time()
    stalls = 0
    while True:
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "meva-fetch/1.0 (research)",
                                                       "Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "ab") as f:
                total = have + int(r.headers.get("Content-Length", 0))
                w_t, w_b = time.time(), 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    w_b += len(b)
                    dt = time.time() - w_t
                    if dt >= window_s:
                        if w_b / dt < min_bps:
                            raise TimeoutError("slow connection")
                        w_t, w_b = time.time(), 0
            if os.path.getsize(tmp) >= total:
                os.replace(tmp, dest)
                return time.time() - t_all
        except Exception:
            stalls += 1
            if stalls > max_stalls:
                raise
            time.sleep(1)


def free_bytes():
    return shutil.disk_usage(ROOT).free


def p(*a):
    return os.path.join(ROOT, *a)


def raw_url(path):
    return f"{GL}/files/{urllib.parse.quote(path, safe='')}/raw?ref=master"


# ---- step: list annotation trees ----
def cmd_list(_):
    os.makedirs(p("annotations"), exist_ok=True)
    idx = {}
    for root in ROOTS:
        page = 1
        while page:
            q = urllib.parse.urlencode({"path": ANN + root, "recursive": "true", "per_page": 100, "page": page})
            r = urllib.request.urlopen(urllib.request.Request(f"{GL}/tree?{q}", headers={"User-Agent": "meva-fetch/1.0"}), timeout=60)
            for e in json.load(r):
                m = re.match(r"(?:.*/)(\d{4}-\d\d-\d\d)/(\d\d)/(.+)\.(activities|geom|types)\.yml$", e["path"])
                if m:
                    date, hour, stem, kind = m.groups()
                    idx.setdefault(stem, {"date": date, "hour": hour, "root": root, "kinds": []})
                    if idx[stem]["root"] == root:
                        idx[stem]["kinds"].append(kind)
            page = int(r.headers.get("X-Next-Page") or 0)
    json.dump(idx, open(p("annotations", "index.json"), "w"), indent=0)
    print(len(idx), "clips; by root", Counter(v["root"] for v in idx.values()))


def ann_path(stem, e, kind):
    return ANN + f"{e['root']}/{e['date']}/{e['hour']}/{stem}.{kind}.yml"


def dl_ann(args):
    stem, e, kind = args
    dest = p("annotations", e["root"], e["date"], e["hour"], f"{stem}.{kind}.yml")
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    get(raw_url(ann_path(stem, e, kind)), dest)
    return 1


def cmd_acts(_):
    idx = json.load(open(p("annotations", "index.json")))
    jobs = [(s, e, "activities") for s, e in idx.items() if "activities" in e["kinds"]]
    with ThreadPoolExecutor(4) as ex:  # polite: <= 4 parallel
        n = sum(ex.map(dl_ann, jobs))
    print("downloaded", n, "of", len(jobs))


# ---- step: s3 sizes ----
def s3_sizes(dates):
    sizes = {}
    for d in dates:
        marker = ""
        while True:
            q = urllib.parse.urlencode({"prefix": f"{S3_PREFIX}{d}/", "marker": marker})
            root = ET.fromstring(get(f"{S3}?{q}"))
            ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
            keys = [(c.find(ns + "Key").text, int(c.find(ns + "Size").text)) for c in root.findall(ns + "Contents")]
            for k, sz in keys:
                sizes[k] = sz
            if root.find(ns + "IsTruncated").text != "true":
                break
            marker = keys[-1][0]
    return sizes


def s3_key(stem, e):
    return f"{S3_PREFIX}{e['date']}/{e['hour']}/{stem}.r13.avi"


# ---- step: choose ----
def clip_stats():
    idx = json.load(open(p("annotations", "index.json")))
    rows = []
    for stem, e in sorted(idx.items()):
        f = p("annotations", e["root"], e["date"], e["hour"], f"{stem}.activities.yml")
        if not os.path.exists(f):
            continue
        c = activity_counts(parse_activities(load_yaml(f)))
        rows.append({"stem": stem, **e, "counts": c})
    return rows


def cmd_choose(a):
    rows = clip_stats()
    sizes = s3_sizes(sorted({r["date"] for r in rows}))
    by_date = defaultdict(Counter)
    tot = Counter()
    for r in rows:
        by_date[r["date"]].update(r["counts"])
        tot.update(r["counts"])
    labs = ["pickup", "putback", "handover", "theft", "pay"]
    with open(p("counts_by_date.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "clips", "clips_with_video"] + labs)
        for d in sorted(by_date):
            w.writerow([d, sum(r["date"] == d for r in rows), sum(r["date"] == d and s3_key(r["stem"], r) in sizes for r in rows)] + [by_date[d][l] for l in labs])
        w.writerow(["ALL", len(rows), sum(s3_key(r["stem"], r) in sizes for r in rows)] + [tot[l] for l in labs])
    cand = []
    for r in rows:
        k = s3_key(r["stem"], r)
        if k not in sizes or split_of(r["date"]) is None:
            continue
        sc = sum(WEIGHT[l] * n for l, n in r["counts"].items())
        if sc:
            cand.append({**r, "key": k, "bytes": sizes[k], "score": sc, "split": split_of(r["date"]),
                         "indoor": int(r["stem"].split(".")[3] != "school" or True)})
    # greedy by score per MB, indoor-ish sites first on ties; budget share per split so each split gets examples
    share = {"train": 0.60, "val": 0.20, "test": 0.20}
    budget = a.gb * 1e9
    chosen = []
    for s, fr in share.items():
        spent = 0
        for r in sorted((c for c in cand if c["split"] == s), key=lambda c: (-c["score"] / c["bytes"], c["stem"])):
            if spent + r["bytes"] > budget * fr:
                continue
            spent += r["bytes"]
            chosen.append(r)
    with open(p("clips.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "date", "hour", "split", "root", "key", "bytes", "score"] + labs)
        for r in sorted(chosen, key=lambda c: c["stem"]):
            w.writerow([r["stem"], r["date"], r["hour"], r["split"], r["root"], r["key"], r["bytes"], r["score"]] + [r["counts"][l] for l in labs])
    pc = Counter()
    for r in chosen:
        for l in labs:
            pc[(r["split"], l)] += r["counts"][l]
    print("candidates", len(cand), "chosen", len(chosen), "bytes", sum(r["bytes"] for r in chosen))
    for s in share:
        print(s, sum(r["split"] == s for r in chosen), {l: pc[(s, l)] for l in labs})


# ---- step: fetch + re-encode ----
def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=width,height,avg_frame_rate,nb_read_frames:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    n, d = s["avg_frame_rate"].split("/")
    return {"w": s["width"], "h": s["height"], "fps": float(n) / float(d), "frames": int(s["nb_read_frames"]),
            "dur": float(j["format"]["duration"])}


def nvenc_ok():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.split(",")
        return float(o[1]) - float(o[0]) > 1500  # leave room for the VLM job
    except Exception:
        return False


def encode(src, dst, fps, use_nvenc):
    vf = f"scale={OUT_W}:{OUT_H}"
    base = ["ffmpeg", "-y", "-v", "error", "-i", src, "-an", "-vf", vf, "-r", f"{fps:.6f}"]
    enc = (["-c:v", "h264_nvenc", "-cq", "26", "-preset", "p4"] if use_nvenc else
           ["-c:v", "libx264", "-crf", "23", "-preset", "veryfast"])
    r = subprocess.run(base + enc + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], capture_output=True, text=True)
    return r.returncode == 0


def process(row, use_nvenc):
    stem = row["stem"]
    vdir = p("video960", row["date"])
    os.makedirs(vdir, exist_ok=True)
    dst = os.path.join(vdir, stem + ".mp4")
    meta = dst + ".json"
    if os.path.exists(meta):
        return json.load(open(meta))
    raw = p("raw", stem + ".avi")
    os.makedirs(p("raw"), exist_ok=True)
    t0 = time.time()
    get_resumable(S3 + row["key"], raw)
    t1 = time.time()
    pr = probe(raw)
    ok = encode(raw, dst + ".tmp.mp4", pr["fps"], use_nvenc)
    if not ok and use_nvenc:
        ok = encode(raw, dst + ".tmp.mp4", pr["fps"], False)
    t2 = time.time()
    if not ok:
        raise RuntimeError("encode failed " + stem)
    po = probe(dst + ".tmp.mp4")
    if abs(po["frames"] - pr["frames"]) > 1 or abs(po["dur"] - pr["dur"]) > 0.1:
        os.remove(dst + ".tmp.mp4")
        raise RuntimeError(f"verify failed {stem}: {pr} vs {po}")
    os.replace(dst + ".tmp.mp4", dst)
    info = {"stem": stem, "src_w": pr["w"], "src_h": pr["h"], "fps": pr["fps"], "frames": po["frames"],
            "dur": po["dur"], "raw_bytes": os.path.getsize(raw), "out_bytes": os.path.getsize(dst),
            "dl_s": t1 - t0, "enc_s": t2 - t1, "nvenc": use_nvenc}
    os.remove(raw)
    json.dump(info, open(meta, "w"))
    return info


def cmd_fetch(a):
    rows = list(csv.DictReader(open(p("clips.csv"))))
    if a.only_split:
        rows = [r for r in rows if r["split"] == a.only_split]
    t_start, xfer, kept, speeds, n_done = time.time(), 0, 0, [], 0
    stop = []
    nv = nvenc_ok() and not a.cpu

    def work(ir):
        i, r = ir
        if stop or time.time() - t_start > a.hours * 3600:
            return None
        if i % 20 == 0:
            fb = free_bytes()
            print(f"[check] D: free {fb / 2**30:.1f} GiB", flush=True)
        if free_bytes() - 4 * int(r["bytes"]) < FREE_FLOOR:
            stop.append("free space floor"); return None
        try:
            return r, process(r, nv)
        except Exception as e:
            print("FAIL", r["stem"], e, flush=True); return None

    rows.sort(key=lambda r: (-float(r["score"]) / float(r["bytes"]), r["stem"]))  # best clips first, if time runs out
    todo = [(i, r) for i, r in enumerate(rows) if not os.path.exists(p("video960", r["date"], r["stem"] + ".mp4.json"))]
    done_rows = [r for r in rows if os.path.exists(p("video960", r["date"], r["stem"] + ".mp4.json"))]
    with ThreadPoolExecutor(3) as ex:  # at most 3 clips in flight
        for res in ex.map(work, todo):
            if not res:
                continue
            r, info = res
            xfer += info["raw_bytes"]; kept += info["out_bytes"]; n_done += 1
            spd = info["raw_bytes"] / 1e6 / max(info["dl_s"], 1e-3)
            speeds.append(spd)
            print(f"{n_done}/{len(todo)} {r['stem']} raw {info['raw_bytes'] / 1e6:.0f} MB -> {info['out_bytes'] / 1e6:.0f} MB "
                  f"dl {spd:.2f} MB/s (per clip, 3 in flight) enc {info['enc_s']:.0f}s xfer {xfer / 1e9:.2f} GB "
                  f"elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)
            if xfer > BUDGET_XFER:
                stop.append("transfer budget")
            if len(speeds) == 10 and sorted(speeds)[5] < 1.0:
                stop.append("median speed < 1 MB/s after 10 clips")
    print("stopped:", stop or "none", "| clips done now", n_done, "| transferred this run", xfer, "| already done before", len(done_rows))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list"); sub.add_parser("acts")
    c = sub.add_parser("choose"); c.add_argument("--gb", type=float, default=24.0)
    f = sub.add_parser("fetch"); f.add_argument("--hours", type=float, default=3.0)
    f.add_argument("--cpu", action="store_true"); f.add_argument("--only-split")
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    {"list": cmd_list, "acts": cmd_acts, "choose": cmd_choose, "fetch": cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
