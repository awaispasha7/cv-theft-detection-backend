"""Second opinion on a finished batch run (offline: it never changes an alert; it lists what a veto would remove).

    python scripts/second_opinion.py data/batch/<name> [--out FILE.csv] [--picks] [--veto-below P] [--pick-veto-below P]
        [--question staff|person|took|hid] [--input context|person] [--scale S] [--pick-scale S] [--fps N] [--media DIR]

Exit code: 0 done (also when the folder has no alerts: the model is not loaded), 1 some rows failed (no score, the
reason in the `error` column; the other rows are scored), 2 the folder does not exist.

Qwen3-VL-4B-Instruct in 4 bit (nf4; requirements-vlm.txt) answers one yes/no question per alert and, with --picks, per
pick / unknown_product_pick event. p_yes = P(yes) at the first answer token (greedy, deterministic); p_keep = the
chance the alert or pick is real (p_yes, or 1 - p_yes for the staff question). --veto-below P marks the alerts (and
--pick-veto-below the picks) with p_keep < P and lists them. The defaults are the setting chosen on the TUNING sample
clips (staff question, context crops at 2x, picks at 1x; there a veto at 0.5 for alerts and 0.578 for picks was best,
which is no proof that it helps on other footage).
Alert input: 6 frames of the evidence clip with the alert person cropped and boxed in red (boxes from
<clip>.boxes.json, written next to the clip by the recorder), in a 2x3 grid. Pick input: 6 frames of the source video
around the pick, cut out round the shelf spot that changed (yellow box). The model is read from the Hugging Face cache
(HF_HOME); nothing is downloaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.ingest.replay import iter_frames, step_index  # noqa: E402

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
ANS = " Answer yes or no."
_ORDER = "in time order (top row left to right, then the bottom row)"
CTX_ALERT = (f"These are 6 low-resolution CCTV pictures from a shop, {_ORDER}, taken over about 12 seconds. "
             "Each shows the same tracked person in a red box.")
CTX_PICK = (f"These are 6 low-resolution CCTV pictures from a shop, {_ORDER}, over 2.5 seconds, cut out round a shelf "
            "spot (yellow box) where the system saw something change.")
QUESTIONS = {  # id -> (question, a "yes" means the alert / pick is real)
    "person": ("Look only at the red boxes. Do they show a real human being (not a mannequin, a statue, hanging clothes, "
               "a picture, an object or a reflection in glass)?", True),
    "staff": ("Is the person in the red boxes a shop employee?", False),
    "took": ("Did the person in the red boxes take an item from a shelf, rack or counter?", True),
    "hid": ("Did the person in the red boxes put an item into a pocket, a bag or their clothes?", True),
    "pick": ("Did a person's hand take an item from the place in the yellow box?", True),
}
PAD = {"person": 0.1, "context": 0.5}  # alert crop = the person's box grown by this share of its height on every side
PICK_PAD = 1.5  # pick crop = the changed spot grown by 1.5 x its larger side on every side
PICK_OFFS_MS = (-1000, -500, 0, 500, 1000, 1500)  # around the ledger's pick time (the hand at the shelf)
RED, YELLOW, GREY = (0, 0, 255), (0, 255, 255), (114, 114, 114)
FIELDS = ["run", "kind", "id", "type", "ts_s", "subject", "question", "input", "p_yes", "p_keep", "veto", "note", "error"]


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def spread(idx: list[int], n: int = 6) -> list[int]:
    """n indices evenly over idx, first and last included (all of them when there are fewer)."""
    if len(idx) <= n:
        return list(idx)
    return [idx[round(k * (len(idx) - 1) / (n - 1))] for k in range(n)]


def grow(boxes: list[list[float]], m: float) -> tuple[int, int, int, int]:
    """The union of boxes grown by m pixels on every side, never above or left of the image (slicing cuts the rest)."""
    x1, y1 = min(b[0] for b in boxes) - m, min(b[1] for b in boxes) - m
    x2, y2 = max(b[2] for b in boxes) + m, max(b[3] for b in boxes) + m
    return max(0, int(x1)), max(0, int(y1)), max(1, int(np.ceil(x2))), max(1, int(np.ceil(y2)))


def tile(img: np.ndarray, boxes: list[list[float]], region: tuple[int, int, int, int], scale: float, colour) -> np.ndarray | None:
    """The region of img, upscaled by scale, with the boxes drawn after the upscale (None when it is off the image)."""
    x1, y1, x2, y2 = region
    t = img[y1:y2, x1:x2]
    if t.size == 0:
        return None
    t = cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else t.copy()
    for b in boxes:
        p = [round((v - o) * scale) for v, o in zip(b, (x1, y1, x1, y1))]
        cv2.rectangle(t, (p[0], p[1]), (p[2], p[3]), colour, max(1, round(scale)))
    return t


def grid(tiles: list[np.ndarray], cols: int = 3, gap: int = 4) -> np.ndarray:
    """Tiles row by row on a grey sheet (cell = the largest tile) -> RGB."""
    ch, cw = max(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles)
    rows, cols = -(-len(tiles) // cols), min(cols, len(tiles))
    sheet = np.full((rows * ch + (rows - 1) * gap, cols * cw + (cols - 1) * gap, 3), GREY, np.uint8)
    for i, t in enumerate(tiles):
        y, x = i // cols * (ch + gap), i % cols * (cw + gap)
        sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
    return np.ascontiguousarray(sheet[:, :, ::-1])


def alert_image(clip: Path, inp: str = "context", scale: float = 1) -> tuple[np.ndarray | None, str]:
    """2x3 grid of the alert person from the evidence clip and its boxes sidecar -> (RGB image or None, note)."""
    side = clip.with_suffix(".boxes.json")
    if not clip.exists():
        return None, "no evidence clip"
    if not side.exists():
        return None, "no boxes sidecar (clip recorded before the sidecar existed)"
    rows = json.loads(side.read_text(encoding="utf-8"))
    want = spread([i for i, (_, b) in enumerate(rows) if b])
    if not want:
        return None, "subject not boxed in the clip"
    tiles = []
    with av.open(str(clip)) as c:
        for i, f in enumerate(c.decode(c.streams.video[0])):
            if i in want:
                b = rows[i][1]
                t = tile(f.to_ndarray(format="bgr24"), b, grow(b, PAD[inp] * (max(x[3] for x in b) - min(x[1] for x in b))), scale, RED)
                tiles += [t] if t is not None else []
            if i >= want[-1]:
                break
    return (grid(tiles), "") if tiles else (None, "no clip frame for the boxes")


def pick_items(run_dir: Path) -> list[dict]:
    """pick / unknown_product_pick events -> [{event, pick_ts_ms (ledger: the hand at the shelf), spot (the changed
    cell, else the product's first box)}]."""
    led = {r["record_id"]: r for r in jsonl(run_dir / "ledger.jsonl") if r.get("action") == "add"}
    out = []
    for e in jsonl(run_dir / "events.jsonl"):
        if e["type"] in ("pick", "unknown_product_pick"):
            r = led.get(e["payload"].get("record_id"), {})
            out.append({"event": e, "pick_ts_ms": r.get("pick_ts_ms", e["ts_ms"]), "spot": e["payload"].get("bbox") or r.get("origin")})
    return out


def source_video(recorded: str, media: str | None = None) -> str:
    """The run's source video: the path batch_offline.py recorded, else the same file name in --media."""
    if Path(recorded).is_file():
        return recorded
    alt = Path(media) / Path(recorded).name if media else None
    if alt is not None and alt.is_file():
        return str(alt)
    raise FileNotFoundError(f"source video {recorded} not found{f' (nor {alt})' if alt else ''}: pass --media <folder "
                            f"that holds {Path(recorded).name}> or re-run scripts/batch_offline.py")


def pick_images(run_dir: Path, items: list[dict], scale: float = 1, fps: float | None = None,
                media: str | None = None) -> list[tuple[np.ndarray | None, str]]:
    """One 2x3 grid per pick item from the run's source video, at the pipeline's own frame times
    (scripts/replay_offline.run_offline). Only the crops are kept, so memory stays small on long footage."""
    cfg = yaml.safe_load((run_dir / "config.used.yaml").read_text(encoding="utf-8"))
    fps = fps or float(cfg["runtime"]["target_fps"])
    cam = cfg["cameras"][0]
    video = source_video(cam["rtsp_url"], media)
    regions, wanted = {}, {}
    for k, it in enumerate(items):
        if it["spot"]:
            s = it["spot"]
            regions[k] = grow([s], PICK_PAD * max(s[2] - s[0], s[3] - s[1]))
            for d in PICK_OFFS_MS:
                if it["pick_ts_ms"] + d >= 0:
                    wanted.setdefault(round(round((it["pick_ts_ms"] + d) * fps / 1000) / fps * 1000), []).append(k)
    crops: dict[int, list] = {}
    if wanted:
        last = max(wanted)
        # ponytail: decodes from the start to the last pick; seek per pick if hours of footage get slow
        for pos, img in iter_frames(video, float(cam.get("start_offset_s", 0.0)), fps):
            ts = round(step_index(pos, fps) / fps * 1000)
            for k in wanted.get(ts, []):
                t = tile(img, [items[k]["spot"]], regions[k], scale, YELLOW)
                if t is not None:
                    crops.setdefault(k, []).append(t)
            if ts >= last:
                break
    return [(grid(crops[k]), "") if crops.get(k) else (None, "no spot" if not it["spot"] else "no source frames")
            for k, it in enumerate(items)]


class Scorer:
    """Qwen3-VL in nf4 on the GPU. Every nn.Linear but the (tied) lm_head becomes a bitsandbytes Linear4bit, the same
    modules transformers' BitsAndBytesConfig(load_in_4bit, nf4, bf16 compute) quantises, but without accelerate."""

    def __init__(self, model_id: str = MODEL):
        import bitsandbytes as bnb
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        try:
            model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                                    local_files_only=True)
            self.proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        except OSError as e:
            raise SystemExit(f"{model_id} is not in the Hugging Face cache (HF_HOME); fetch it once with `hf download {model_id}`"
                             f" ({e})") from None
        for name, m in list(model.named_modules()):
            if type(m) is torch.nn.Linear and name != "lm_head":
                q = bnb.nn.Linear4bit(m.in_features, m.out_features, m.bias is not None, torch.bfloat16,
                                      compress_statistics=False, quant_type="nf4", device="meta")
                q.weight = bnb.nn.Params4bit(m.weight.data, requires_grad=False, compress_statistics=False, quant_type="nf4", module=q)
                if m.bias is not None:
                    q.bias = m.bias
                model.set_submodule(name, q)
        self.model = model.to("cuda").eval()  # moving a Params4bit to the GPU quantises it
        tok = self.proc.tokenizer
        first = lambda ws: sorted({tok.encode(w, add_special_tokens=False)[0] for w in ws})  # noqa: E731
        self.yes, self.no = first(["yes", "Yes", " yes", " Yes"]), first(["no", "No", " no", " No"])

    def p_yes(self, content: list[dict], images: list[np.ndarray]) -> float:
        """content: chat items ({"type": "text", "text": ...} / {"type": "image"}), images: RGB arrays in order."""
        torch = self.torch
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        with torch.inference_mode():
            inp = self.proc(text=[text], images=images, return_tensors="pt").to("cuda")
            logits = self.model(**inp, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            return float(torch.sigmoid(torch.logsumexp(logits[self.yes], 0) - torch.logsumexp(logits[self.no], 0)))


def ask(scorer, ctx: str, q: str, image: np.ndarray) -> float:
    return scorer.p_yes([{"type": "text", "text": ctx}, {"type": "image"}, {"type": "text", "text": QUESTIONS[q][0] + ANS}], [image])


def row(run: str, kind: str, id_, typ: str, ts_ms: int | None, subject, q: str, inp: str, p: float | None, note: str,
        veto_below: float | None, error: str = "") -> dict:
    keep = None if p is None else p if QUESTIONS[q][1] else 1 - p
    return {"run": run, "kind": kind, "id": id_, "type": typ, "ts_s": "" if ts_ms is None else round(ts_ms / 1000, 1),
            "subject": subject, "question": q, "input": inp, "p_yes": "" if p is None else round(p, 5),
            "p_keep": "" if keep is None else round(keep, 5),
            "veto": "" if veto_below is None or keep is None else "yes" if keep < veto_below else "no", "note": note,
            "error": error}


def _why(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:300]


def run_dirs(batch: Path) -> list[Path]:
    """A batch output folder -> its run folders (or the folder itself when it is one run)."""
    return [batch] if (batch / "alerts.jsonl").exists() else sorted(d for d in batch.iterdir() if (d / "alerts.jsonl").exists())


def has_work(dirs: list[Path], picks: bool) -> bool:
    for d in dirs:
        try:
            if jsonl(d / "alerts.jsonl") or (picks and pick_items(d)):
                return True
        except Exception:  # a torn file: score_batch reports it as an error row
            return True
    return False


def score_batch(scorer, batch: Path, question: str = "staff", inp: str = "context", scale: float = 2, picks: bool = False,
                pick_scale: float = 1, veto_below: float | None = None, fps: float | None = None,
                pick_veto_below: float | None = None, media: str | None = None):
    """Yields one row per alert (and per pick). A bad file or decode error costs only its own rows: they get no score
    and the reason in `error`; a run folder whose result files cannot be read gets one `run` row."""
    for rd in run_dirs(batch):
        try:
            alerts = jsonl(rd / "alerts.jsonl")
            items = pick_items(rd) if picks else []
        except Exception as e:
            yield row(rd.name, "run", "", "", None, "", question, "", None, "", None, _why(e))
            continue
        for a in alerts:
            img = p = None
            note = err = ""
            try:
                clip = (a.get("evidence") or {}).get("clip")
                img, note = alert_image(rd / "evidence" / clip, inp, scale) if clip else (None, "no evidence clip")
                p = ask(scorer, CTX_ALERT, question, img) if img is not None else None
            except Exception as e:
                err = _why(e)
            yield row(rd.name, "alert", a.get("alert_id"), a.get("type"), a.get("ts_ms"), a.get("subject_id"), question,
                      f"{inp}_x{scale:g}", p, note, veto_below, err)
        if not items:
            continue
        try:
            images, run_err = pick_images(rd, items, pick_scale, fps, media), ""
        except Exception as e:  # e.g. the source video was moved: every pick of this run
            images, run_err = [(None, "")] * len(items), _why(e)
        for it, (img, note) in zip(items, images):
            e, p, err = it["event"], None, run_err
            try:
                p = ask(scorer, CTX_PICK, "pick", img) if img is not None else None
            except Exception as ex:
                err = _why(ex)
            yield row(rd.name, "pick", e["payload"].get("record_id"), e["type"], e["ts_ms"], e.get("subject_id"),
                      "pick", f"spot_x{pick_scale:g}", p, note, pick_veto_below, err)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", help="a scripts/batch_offline.py output folder (or one run folder in it)")
    ap.add_argument("--out", default=None, help="CSV path (default <batch>/second_opinion.csv)")
    ap.add_argument("--picks", action="store_true", help="also score every pick / unknown_product_pick event")
    ap.add_argument("--veto-below", type=float, default=None, help="mark and list the alerts with p_keep below this")
    ap.add_argument("--pick-veto-below", type=float, default=None, help="the same for picks (default: --veto-below)")
    ap.add_argument("--question", default="staff", choices=[q for q in QUESTIONS if q != "pick"])
    ap.add_argument("--input", default="context", choices=list(PAD))
    ap.add_argument("--scale", type=float, default=2, help="alert crops upscaled by this factor")
    ap.add_argument("--pick-scale", type=float, default=1, help="pick crops upscaled by this factor")
    ap.add_argument("--fps", type=float, default=None, help="only when the batch ran with --fps")
    ap.add_argument("--media", default=None, help="folder of the source videos, if they moved since the batch ran (picks)")
    a = ap.parse_args(argv)
    batch = Path(a.batch)
    if not batch.is_dir():
        print(f"error: {batch} is not a folder (give a scripts/batch_offline.py output folder)", file=sys.stderr)
        return 2
    if not has_work(run_dirs(batch), a.picks):  # before the model load (17-33 s)
        print(f"no alerts found in {batch}" + (" (and no picks)" if a.picks else ""))
        return 0
    pick_veto = a.veto_below if a.pick_veto_below is None else a.pick_veto_below
    scorer = Scorer()
    out, rows = Path(a.out) if a.out else batch / "second_opinion.csv", []
    with open(out, "w", newline="", encoding="utf-8") as f:  # row by row: an interrupted run keeps its scores
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in score_batch(scorer, batch, a.question, a.input, a.scale, a.picks, a.pick_scale, a.veto_below, a.fps,
                             pick_veto, a.media):
            w.writerow(r)
            f.flush()
            rows.append(r)
    print(f"{len(rows)} rows -> {out}")
    if a.veto_below is not None or pick_veto is not None:
        gone = [r for r in rows if r["veto"] == "yes"]
        print(f"a veto (alerts p_keep < {a.veto_below}, picks < {pick_veto}) would remove {len(gone)} of {len(rows)} rows"
              " (no alert is changed):")
        for r in gone:
            print(f"  {r['run']} {r['kind']} {r['id']} {r['type']} {r['ts_s']} s {r['subject']} p_keep {r['p_keep']}")
    failed = [r for r in rows if r["error"]]
    if failed:
        print(f"{len(failed)} of {len(rows)} rows failed (no score; the reason is in the error column), e.g. {failed[0]['error']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
