# Development Plan: recorded footage as live cameras

**Updated:** 2026-11-27, after the accuracy round (results: `ACCURACY_RESULTS.md`).
Replaces the task list in `PROJECT_STATUS.md`. Results of the full run: `LOW_RES_RESULTS.md`.

We cannot reach live CCTV now. So we play recorded footage as if it were live cameras, build and
test every feature on it, and switch to the real cameras later by changing one line per camera.

Main goal: notice suspicious shoplifting **behaviour** (reach into a shelf, something leaves the
shelf, it is hidden, the person leaves without paying) without having to recognise each product.

## 0. Where we are

How to read "tested" in this document:

- **Auto** = automatic tests on scripted or made-up input. Run them with `python -m pytest`. They prove the logic, not the accuracy.
- **Sample** = also run on sample video: three development clips, and 15 public shoplifting CCTV clips (320x240, not your shop).
- **Shop footage** = can only be judged on your recordings. Nothing in this column is done yet.

| Area | Built | Auto | Sample video | Still needs your shop footage |
|---|---|---|---|---|
| Recorded files played as synchronized live cameras; fast offline run; scoring | Yes | Yes | Yes: 3 clips in step, same result on every run | DVR export formats (`.dav`, H.265) |
| Live RTSP cameras | Only the RTSP reader itself is unchanged. The code that gathers frames from all cameras and the processing loop are new | - | **Not run with RTSP today.** The new loop has only ever run with recorded files (needs the test RTSP server, see section 9) | One day with the real DVR |
| ByteTrack tracking | Yes (replaces the simple tracker) | Yes | Yes | Crowds, thresholds |
| One ID per person with OSNet | Yes | Yes | Same camera only | Across your cameras. Two different women in dark clothes scored 0.71 against a limit of 0.70 |
| Pose (hands, shoulders, hips) | Yes | Yes | Good on the larger sample clip; at 320x240 about half of the wrists are usable (49 %, was 35 % before the wider crop for small pictures) | Hands at your shelf distance |
| Shelf change (something left / came back) | Yes | Yes | Bottle clip: 8 of 8 real changes found, about 10 false ones | Shadows, reflections, your shelves |
| Pick and return records that stay when the product is hidden | Yes | Yes | Yes | All distance and time settings |
| Unknown-product pickup | Yes | Yes | Yes, with false alarms (section 2) | False-alarm rate |
| Concealment (hand to pocket / clothes / bag; item vanishes while carried) | Yes | Yes | Not usable at 320x240: 2 of 19 found on the 15 clips, with 72 false ones | Acted scenes at 720p or more |
| Checkout zone | Yes | Yes | One scene only | Till data. Today "stood at the till" counts as "paid" |
| Exit zone and suspicious-exit alert | Yes | Yes | An alert on the right person in 8 of 18 thefts (checked by eye); 18 wrong alerts per hour of footage (section 2) | Zones at your doors |
| Staff areas (3 s in a marked staff area = staff: no alerts) and "too small to judge" (no pickup for a person under 60 px) | Yes | Yes | Wrong alerts 9 to 3 on the tuning clips; no change on the held-out clips | Staff areas drawn on your cameras |
| Scorer checks the person in the alert box (thief positions marked on the clips) | Yes | Yes | Agrees with the eye on every alert it can check (29 of 29) | Thief positions for your test thefts |
| Alert de-duplication | Yes | Yes | Yes | Cooldown time |
| Video evidence (picture + clip per alert) | Yes | Yes | Yes (12-second H.264 MP4) | A person checking playback in the browser |
| Alerts page (frontend) | Yes | Type check and build pass | **Not seen with live data in a browser** | - |
| Batching and TensorRT | Yes | Yes | Measured (section 2) | Speed with your number of people and cameras |
| Whole folder in one command (offline, GPU, no Docker), with scores, alert pictures, clips and a report | Yes | Yes | All 18 videos, twice, no failed run | Zones and a theft list for your recordings |
| Pictures below 720 lines | One automatic change (wider pose crop). Other ideas were measured and left out (`LOW_RES_RESULTS.md`) | Yes | 15 clips at 320x240, one clip shrunk to four sizes | Your cameras at their real resolution |

**Automatic tests:** 236 pass (about 50 seconds).
Every phase had an independent code review, and the whole project had a final one. The reviews
found real problems (for example: a disk error could freeze the whole pipeline; a put-back could
be read as a theft; a file-serving hole on Windows; the live loop analysing only a quarter of the
frames). All Critical and Important findings were fixed and re-checked.

## 1. How to run it

All commands from the backend folder, with the backend venv.

| What | Command |
|---|---|
| Automatic tests | `python -m pytest` |
| Offline, fast, same result every run | `python scripts/replay_offline.py --config configs/replay.sample.yaml --out data/replay/sample --evidence` |
| Score a run against an event sheet | `python scripts/score_events.py --events data/replay/sample/events.jsonl --truth <truth.csv>` |
| Recorded files as live cameras in the dashboard | `$env:CONFIG_PATH="configs/replay.sample.yaml"; python -m uvicorn services.api.main:app --port 8000` |
| A whole folder of videos, one after the other, with a report | `python scripts/batch_offline.py --media ../test-media --configs configs/samples --out data/batch/run1 --profile configs/profiles/tensorrt.yaml` (run again to continue where it stopped) |
| Public shoplifting clips | configs and hand-made event sheets in `configs/samples/` (see its README) |
| Speed test | `python scripts/benchmark.py --config configs/replay.sample.yaml --cameras 3` |
| Real cameras | put `rtsp://...` URLs in `rtsp_url` in `configs/site.yaml`. A file path there means "replay this recording" |

How recorded footage becomes a live camera: a camera whose `rtsp_url` is a file is read by the
same ingest as a real camera. All file cameras share one clock, so the same moment of footage gets
the same time stamp on every camera. `start_offset_s` per camera lines the files up. Nothing after
the ingest step knows whether a frame came from a file or a camera.

Detection starts by itself when the backend starts (it used to wait for the first page visit);
`CV_AUTOSTART=0` turns that off. `GET /health` tells you what is really running: `state`
(starting / running / failed), which detector is loaded, pose on or off, rounds analysed per
second and errors. The alerts page shows a banner when detection is not running.

What the system writes (all under `data/`, not in git): `ledger.jsonl` (every pick, return,
checkout, exit), `alerts.jsonl`, `evidence/<date>/` (one picture and one clip per alert; oldest
files are deleted above 5 GB). The two `.jsonl` files start a new file at 50 MB.

## 2. Test results

### Accuracy round (2026-11-27): 18 thefts, tuning and held-out clips kept apart

Full details: `ACCURACY_RESULTS.md`. Every alert checked by eye without knowing which run it came from.

| | Before | Now |
|---|---|---|
| Thefts with an alert on the right person, all 18 videos | 8 of 18 | 8 of 18 |
| Wrong alerts, all videos | 31 (22.5 per hour) | 25 (18.2 per hour) |
| Tuning clips: right person / wrong alerts | 5 of 8 / 9 | 5 of 8 / 3 |
| Held-out clips: right person / wrong alerts | 3 of 10 / 22 | 3 of 10 / 22 |

The gain is on the tuning clip 012 only; the held-out clips did not change. Pretrained models
(Qwen3-VL-2B and -4B as a second opinion, a SlowFast action model) were tested and none is kept in the
live path. Round 8 added Qwen3-VL-4B as an offline check you run on finished alerts, and prepared a
behaviour model (data + training code, not trained): see `DATASETS_AND_TRAINING.md`.

### Whole sample folder, first run (2026-11-26; 16 thefts at the time)

Full details, per clip, with pictures: `LOW_RES_RESULTS.md`. Outputs: `data/batch/final/REPORT.md`.

| | Result |
|---|---|
| Thefts with an alert on the right person (every alert picture was looked at) | 7 of 16 |
| Thefts with any alert in their time window (automatic count) | 9 of 16 |
| False alerts | 27 by time, 28 by eye: about 20 per hour of footage (12 per hour without the 37-minute clip) |
| Alerts with a picture and a clip on disk | 41 of 41 |
| Speed | 2.5 times real time with evidence saved (83 minutes of footage in 32 minutes) |
| Failed runs | 0 of 19 |

- Caught: one clearly visible person takes something and walks out through a marked exit.
- Missed: hand-overs, takes hidden behind something, very small items, clips that end before the
  thief leaves, a thief who leaves where no exit is marked.
- Every alert was a "leaving with an item" alert. Hiding never raised one at this picture size.
- Most false alerts come from two long clips (staff, a mannequin and clothes displays near the exit zone).
- The theft lists and the picture checks were made by the AI assistant, once. No person has checked them.

**What 320x240 can and cannot do** (short form): people and their paths: yes. Leaving with a
picked-up item: yes, when feet are visible in a marked exit. A hand into a shelf: partly, with many
false notes. Pickup of an item of 16-24 pixels or more: partly. Hiding an item, small items,
recognising a product: no.

**What was tried for small pictures:** kept one change (a wider cut-out around each person for the
pose model: false alerts 31 down to 27, the same 7 thieves caught). Cutting out the shelf areas,
picture clean-up (contrast, sharpening, denoising, better upscaling), a finer shelf grid and a
larger pose model did not help on these clips.

### First study: public shoplifting clips (5 clips, 5 minutes, 320x240)

This was the first, smaller study, before the full run above.
Zones and the "what really happened" sheets were made by us from watching the clips. Small numbers:
9 real pickups, 6 exits. Read them as a direction, not as accuracy.

| | First run | After fixes from that run |
|---|---|---|
| Clips where the thief got a suspicious-exit alert | 2 of 5 | 2 of 5, plus a third clip (see below) |
| Exits with stolen items found, against our event sheet | 2 of 6 | 2 of 6 |
| Alerts that do not match the event sheet | 2 (a second track of a real thief; a person cut off by the frame edge) | 3 (the second track of the real thief; two in the group-theft clip, see below) |
| Real pickups found at the right time | 6 of 9 | 5 of 9 |
| ... of those, given to the right person at the right shelf | 2 of 9 | not checked again |
| False pickup events | 22 | 13 |
| Reaches found / false | 16 of 20 / 25 | 16 of 20 / 18 |
| Concealments found / false | 1 of 10 / 4 | 1 of 10 / 2 |

The third clip is a group theft in a clothes shop. In the first run every pickup there went to
shop mannequins. After the fixes two alerts name real members of the group (we looked at both
pictures), at 23 and 53 seconds. Our event sheet lists the group leaving at 65 and 67 seconds, so
by the sheet these two count as wrong. Treat it as "better than mannequins", not as proven.

Why things were missed (first run, 24 misses): person not detected at that moment (7), shelf change
not seen (7), pickup given to the wrong person (6, mostly shop mannequins seen as people), wrists
not usable (4). Changing settings did not help: at 320x240 the picture is simply too small.
What we changed because of it: mannequins and posters are ignored, a pickup goes to the person
whose hand was there (the body is only used when no hand is visible), distances scale with the
picture size, an unknown pickup is held for 1.5 seconds and dropped if the shelf looks the same again.

### Development clips (no theft in them)

- Bottle clip: shelf change found every real change; pickups are mostly not given to a person because only an arm is in view.
- Aisle clip, 65 seconds of normal shopping: 29 reaches and 10 "unknown pickup" events, and before the fixes 3 false "item hidden" alerts. Now 1 false alert: a shopper who picked something up and walked to the end of the aisle, which the sample config marks as an exit. This is the false-alarm level to bring down with your footage and with exit zones at real doors.
- Door clip: exits are seen, no alerts.

### Speed on the RTX 3060 Ti (whole pipeline, sample clips, 10 frames per second per camera)

| Setup | 3 cameras | 4 cameras | GPU memory |
|---|---|---|---|
| Before (one frame at a time, no TensorRT) | 116 ms per round = 8.6 fps per camera | 152 ms = 6.6 fps | 0.9 GB |
| Now: RT-DETR r50, batched, TensorRT | 71-79 ms = 13-14 fps (95% of rounds under 89-102 ms) | 90-97 ms = 10-11 fps (95% under 116-123 ms) | 1.0 GB |
| Now: RT-DETR r18 (lighter model), batched, TensorRT | 52-56 ms = 18-19 fps | 64-70 ms = 14-16 fps (95% under 84-97 ms) | 0.8-0.9 GB |

Each "now" figure is from two or more runs of 38 seconds; the range is the spread between runs.
The target was 3-4 cameras at 8-10 fps each and under 5 GB. It is met on the sample clips.
These are offline measurements with full rounds.

Live loop (three recorded clips replayed as live cameras, r50 + TensorRT, Postgres and Redis off):
9.6-9.9 rounds analysed per second, about 90-96 ms per round. The final review caught that an
old frame-skipping guard had been throttling the live loop to about 2-3 rounds per second; it is
removed. Live speed with real cameras is not measured yet. `GET /health` shows the live figure
(`processed_per_s`).
Use r50 for up to 3 cameras and r18 for 4. How well r18 sees your products is not known yet.
TensorRT runs in normal precision (FP32): the faster half precision gave slightly different results
for r50, so it is off. The first start builds the TensorRT model (about 1 minute), later starts take 2 seconds.
After any rebuild (new driver, new TensorRT, new model) run `python scripts/benchmark.py --config <config> --gate`:
it compares TensorRT with the normal GPU path on 20 frames. Today it passes, with a small margin for r50.

## 3. Known limits (plain list)

- An item handed from one person to another is not followed: the second person leaves without an alert.
- The automatic score only checks the time of an alert, not who is in the box. Counts "by eye" are lower.
- Standing in the checkout zone counts as paying for everything. Comparing items needs till data.
- An item put back on a different shelf can look like a second pickup.
- Staff refilling shelves look like customers, unless they stand 3 s in a marked staff area. Once
  marked, a person stays staff for the visit, also after a re-identification link, which can be wrong
  (each such moment is logged as a `staff` event). Draw staff areas to include the strip of counter
  where staff are cut off at the waist.
- A person under 60 pixels tall gets no pickup (at any resolution): far-away people are not judged.
- An item handed from one person to another is not followed (hand-overs are missed).
- "Hand near the body" is a weak sign (looking at an item held at the chest looks the same). It is logged, but by default it does not raise an alert on its own. The alert comes when the person leaves with an open pickup. Setting: `alerts: {min_severity: low}` turns the early alert on.
- One person can get two track numbers for a moment (for example when bending). That gave one double alert in the sample clips.
- Pickups of known products depend on the product model. Today it is the general COCO model (bottles, cups). Product fine-tuning was not done, on purpose.
- The alert list on the page starts empty after a backend restart. Older alerts are in `data/alerts.jsonl` and the evidence folder.
- A restart forgets who is in the shop: person IDs start again at `p_000001` and open pickups are lost. `ledger.jsonl` is a log, it is not read back.
- A person who is out of every camera's view for more than 10 minutes gets a new ID, so an earlier pickup can no longer lead to an exit alert (setting `reid: {gallery_ttl_s: ...}`).
- The clip of an alert shows the alert camera around the alert moment (8 seconds before, 4 after). For an exit alert the pickup itself is usually not in the clip.
- When the evidence folder is over its size limit, the oldest evidence files are deleted (only files the system wrote itself). Copy clips you need to keep.
- Postgres and Redis are optional. When they are not running, the system says so once and keeps working; events, alerts and the ledger still go to files.
- Security (round 8): every API call except `/` and `/health` now needs a key (see "Security" in `README.md`). There is one shared key and no user accounts, no rate limit. The dashboard asks for the key once and keeps it in the browser. Camera passwords are shown as `***`. The old DVR password is still in the git history (commit `89dcd12`): change it on the DVR. Keep the API on the private network or Tailscale.

## 4. Phases

Rules first, extra models only when a rule is measured to be not good enough.

| # | Phase | Status | Next step |
|---|---|---|---|
| 0 | Machine check | Done (section 8) | - |
| 1 | Replay rig | **Built, reviewed, tested** | Draw zones on your cameras |
| 2 | Tracking: ByteTrack + one ID per person | **Built, reviewed, tested** | Tune on your footage; test across cameras |
| 3 | Pose, shelf change, pick / return records, unknown pickup, concealment | **Built, reviewed, tested** | Acted scenes from your shop to measure and tune |
| 4 | Checkout and exit zones, alerts without repeats, video evidence, alerts page | **Built, reviewed, tested** | Till data; look at the page with live data |
| 5 | Batching and TensorRT | **Built, reviewed, measured** | Measure with your cameras |
| 5b | Whole-folder runs, all sample clips with zones, low-resolution study | **Built, reviewed, run** | Run it on your recordings |
| 5c | Accuracy round: staff areas, too-small rule, person check in the scorer, pretrained models tested | **Built, reviewed, evaluated on held-out clips** | Test on your footage; try the "real person?" second opinion there |
| 5d | Round 8: API key, offline second opinion (Qwen3-VL-4B), MEVA behaviour data, behaviour training code (`training/behavior/`) | **Built, reviewed, smoke-tested** (no full training) | Your OK to train; your shop clips for conceal / pay |
| 6 | Product model fine-tuning (`training/`) | Not started (needs your labelled frames and your approval to train) | After footage arrives, only if behaviour rules are not enough |
| 7 | Go-live checklist | Not started | Section 9 |

First targets, to be measured on your acted scenes: 85% of pickups found, 70% of concealments,
80% of walk-outs alerted, at most 2 false alerts per hour of normal shopping. Today's numbers on the
public clips are below this. That is expected at 320x240 and without any tuning on your shop.

## 5. What we need from you: footage

**General rules for all footage**

- Record from the **real shop CCTV cameras** in their fixed positions. No phone videos.
- Export the **original file** from the DVR (main stream, full resolution, 15 fps or more). MP4 if the DVR offers it, otherwise `.dav` is fine.
- **At least 720p, better 1080p.** The system also runs on smaller pictures, but the public 320x240 clips showed the limit clearly: people and walk-outs are seen, hiding and small items are not. If a camera cannot do more, send its footage anyway, at its best setting.
- Do not send through WhatsApp or screen-record it. That destroys the small details.
- **All cameras, same time window.** If a scene is recorded on one camera, export the same minutes from the others too.
- File name: `camera-channel_date_start-time`, for example `ch4_2026-12-01_1530.mp4`.

**Types and duration** (first batch)

| # | Footage | How much | Used for |
|---|---|---|---|
| A | Normal shopping, nothing acted | 3 hours per camera: 1 busy, 1 quiet, 1 evening / low light | Tracking, false-alarm count |
| B | Acted scenes by staff or helpers (list below) | 15 repeats of each scene, 1-2 minutes each, about 3 hours in total. At least 5 different people, different clothes, with and without bags | Pickup, concealment, checkout, exit |
| C | Real past theft clips, if you have any | Any amount, with 2 minutes before and after | Final test |
| D | Empty shop, lights on | 2-5 minutes per camera | Drawing zones, shelf "before" picture |
| E | Each product on your list, on its shelf and in a hand | 20-30 seconds per product, from the shop cameras | Product training (only if needed later) |
| F | 15-20 items that are **not** on your product list, being picked | 1 minute each | Unknown-product test |
| G | Checkout counter with till data for the same time | 1-2 hours | Checkout check |
| H | Staff refilling shelves, cleaning, carrying boxes | 30 minutes | So staff do not trigger alerts |

Later, before go-live: 1-2 full shop days from all cameras, to count false alerts.

**Acted scenes for B** (each one from entering the shop to leaving)

1. Pick an item, pay, leave.
2. Pick an item, put it back, leave.
3. Pick an item, hide it in a pocket, leave without paying.
4. Same, hidden in a bag or backpack.
5. Same, hidden under a jacket or in a waistband.
6. Pick three items, pay for one, hide two.
7. Put items in a basket, then move one from the basket to a pocket.
8. Pick an item and hand it to a second person, who leaves.
9. Pick an item and walk straight out, no hiding.
10. Just look and touch, pick nothing, leave. Also: take out your own phone or wallet at the shelf.

**Camera angles**

| View | What must be visible |
|---|---|
| Shelf / aisle (most important) | Shelf and the customer's hands at the same time, from above or from the side. For small items like pens the shelf must fill most of the picture: about 1.5 m of shelf across a 1080p frame. A wider view only works with a 4K camera |
| Checkout counter | The counter top and the customer's hands, from above or over the cashier's shoulder |
| Entrance / exit | The door and the whole body of the person, feet included |
| Overview | The path from aisles to checkout to exit. Neighbouring cameras should overlap a little |

Also send a simple floor sketch: where each camera is, its channel number, which shelves it sees,
where checkout and exit are, and **where mannequins, posters of people and mirrors are**.

## 6. What we need from you: annotations

**Needed from you (a spreadsheet is enough)**

- **Event sheet**, one row per action in the acted scenes and real thefts:
  file name, camera, time (to about 2 seconds), action (`pick`, `return`, `conceal`, `pay`, `exit`), product name,
  where it was hidden (pocket / bag / jacket), paid yes/no, short person description ("red shirt, black bag").
  The scoring script reads this sheet directly (columns `time_s,type,camera`).
- **Product list:** name, type, which shelf and camera. Mark which ones must be told apart and which can be one group.
- **Zones:** one screenshot per camera with shelves, checkout counter, exit door and staff-only areas drawn on it (staff areas: include the counter strip where staff are cut off at the waist).
- **Staff:** how to recognise them (uniform colour or badge).
- **Till data** for footage G: receipt time, items, quantity, till number (CSV or Excel).

**Box labels** (only needed if we fine-tune a product model later; we can do these, or you can)

- About 2,000 frames, mostly from pickup moments, from every camera. At least 200 boxes per class.
- Classes: `person`, one class per product type, `other_item`, `bag`, `basket`.
- Label every visible item, also in a hand or half hidden. Keep some frames with no items.
- Format: COCO export from CVAT, Label Studio or Roboflow (see `training/README.md`).
- 5-10 short clips (1-2 minutes) with the same person marked across cameras, to test tracking.

**Privacy:** the footage shows real people. It stays on this PC and is not uploaded. Please get consent from everyone who acts.

## 7. Fit for the RTX 3060 Ti (8 GB) and 32 GB RAM

| Area | Setting |
|---|---|
| GPU memory | Live pipeline measured at about 1 GB (budget was 5 GB). Never train and run the backend at the same time |
| Detector | RT-DETR r50 for up to 3 cameras, r18 for 4. One call for all cameras' frames. `runtime.tensorrt: true` in the config; without TensorRT installed it runs on CUDA by itself and says so in the log |
| Pose and person matching | Small ONNX models. Pose only for people at a shelf or just after a pickup. Person matching only for new people and once a second after that |
| Small items | If items are under 8 pixels wide for the model, run the detector on the cut-out shelf zone and not on the whole frame. Tried on the 320x240 clips: no gain there, because the shelves already fill the picture. Not built in; to be tried again on a wide camera view |
| Streams | DVR sub stream for overview cameras, main stream only for shelf and checkout cameras |
| RAM | Small frame queues. The clip buffer keeps JPEG frames, not raw frames, and at most 64 frames wait to be compressed |
| Training (later) | `training/train.py` defaults (r18vd, 960, batch 4, accum 2, about 4.6 GB VRAM). `--workers 4` is safe. Close Chrome and other heavy apps first |
| Disk | Footage on D: or an external drive. Keep 20 GB free on C: for the page file. TensorRT takes 3.2 GB in the venv on D: |

## 8. Machine check (2026-11-26, after the restart at 10:17)

| Check | Result |
|---|---|
| Page file | System-managed, active on C: (5 GB to start). The D: page file is set but **not active** |
| Commit memory limit | 36.9 GB, about 23-25 GB in use by normal apps (Chrome, Cursor, Node) |
| Old failure (image-loading workers) | **Passed.** 4 workers loaded 192 training-size images. Peak 30.2 GB of 36.9 GB |
| Page file grows when needed | **Passed.** Asked for 2 GB more than the limit; limit grew from 36.9 to 39.0 GB |
| Low-memory warnings in Windows log | 8 today before the restart (last one at 09:30), none after |
| GPU | RTX 3060 Ti, 8 GB. CUDA works in PyTorch and ONNX Runtime. TensorRT 10.16 works through ONNX Runtime |
| Tools | ffmpeg 8.1.2 found. Docker Desktop is not running (needed for the local RTSP test server) |

The page file can only grow while C: has free space (about 24 GB now). Keep 20 GB free, or set a fixed 16-32 GB page file on D:.

## 9. Before switching to real cameras

Recorded footage cannot test these. Plan one day with the real DVR:

- **RTSP path end to end.** The RTSP reader was not changed, but the loop behind it is new and was only run with recorded files. The test RTSP server needs Docker (not running), and running the stand-alone server (`mediamtx`, downloaded to `D:\CV-Theft-Detection\tools\mediamtx\` as a zip) needs your OK. Then: `scripts/start_test_cameras.ps1` plays the three sample clips as `rtsp://localhost:8554/cam_1..3`.
- Put the DVR URLs in `configs/site.yaml`, redraw zones if a camera has moved.
- Camera drops and reconnects, H.265 streams, how many streams the DVR allows at once.
- Real delay from action to alert.
- False alerts per hour over a full shop day.
- Open the alerts page in a browser and play a clip.

## 10. Software requirements

| File | What |
|---|---|
| `requirements.txt` | Runtime. One line moved here from the train file: `scipy` (the new tracker and person matching need it). Already installed in this venv |
| `requirements-train.txt` | Model export and training. Otherwise unchanged |
| `requirements-dev.txt` | New: pytest |
| `requirements-trt.txt` | New, optional: TensorRT 10.16 for ONNX Runtime (2.2 GB download) |

Model files (in `models/`, not in git): `python scripts/download_rtdetr.py --dynamic-batch`
(detector for batching and TensorRT; add `--model PekingU/rtdetr_r18vd` for the lighter one),
`python scripts/download_pose.py` (pose), and the OSNet file from `scripts/export_osnet_msmt17.py`.
After a TensorRT, ONNX Runtime or graphics driver update, delete `models/trt_cache`.

Settings live in the config file. Each part has its own optional section with safe defaults:
`tracker`, `reid`, `pose`, `shelf_change`, `behavior`, `alerts`, `evidence`, `replay`
(see `configs/site.sample.yaml`). Zones per camera: `shelves`, `exits`, `checkouts`.
Distances in `behavior` are written for a 720-line picture and scale by themselves.

## 11. Decisions made during the build (tell us if you want them changed)

- **Nothing is committed or pushed.** All work is in the working folders of the backend and the frontend, waiting for your OK.
- **No model was trained.** Only ready-made models were downloaded or converted: the pose model, and the detector in a form that accepts several frames at once.
- **Installed in the backend venv:** pytest (tests), TensorRT 10.16 (3.2 GB, on D:) and bitsandbytes 0.50.2 (round 8, for the offline Qwen3-VL-4B check; `requirements-vlm.txt`).
- **"Hand near the body" does not raise an alert on its own.** It is logged and marks the later exit alert as "item was hidden". Reason: on normal shopping footage it fired for people simply holding an item. Setting: `alerts: {min_severity: low}`.
- **A "person" who has not moved at all for 20 seconds since first seen is ignored** (mannequins, posters) until they move. A real shopper standing perfectly still that long is also ignored until they move. Setting: `behavior: {static_s: ...}`.
- **A pickup goes to the person whose hand was there.** The body position is only used for a person whose hands are not visible.
- **Detection starts with the backend**, not on the first page visit. `CV_AUTOSTART=0` turns that off.
- **TensorRT runs in normal precision** and the heavier detector (r50) is the default for up to 3 cameras.
- **Pictures below 720 lines get a wider cut-out around each person for the pose model**, by itself, per camera. It was measured at 240 lines and does no harm at 360-432 lines; 480 and 576 lines are untested. Setting: `pose: {low_res_h: 0}` turns it off.
- **Run outputs of the sample folder are kept** in `data/batch/` (34 MB, not in git): `final` (the system as it is) and `before` (without the change above).
- **Staff areas and the 60-pixel rule are on by default.** They act only where staff areas are drawn, and on people under 60 pixels. Settings: `behavior: {staff_s: 0}` and `behavior: {min_person_h: 0}` turn them off.
- **Qwen3-VL-4B is an offline check, not part of live alerts** (round 8). `scripts/second_opinion.py` asks it "is this a shop employee?" on a finished run's alerts and writes a CSV. On held-out clips it removed 1 of 22 wrong alerts and lost 0 of 3 right ones: too little proof to let it hide live alerts. Evidence clips now get a `<clip>.boxes.json` file with the person boxes per frame. Model files and a separate test Python are in `D:\CV-Theft-Detection\research\` (21.6 GB). The offline check needs only the Qwen3-VL-4B model there (8.3 GB, with `HF_HOME` set to `D:\CV-Theft-Detection\research\hf_cache`); keep also `torch_home` (the Kinetics weights the behaviour training starts from; if deleted, training downloads them again). The rest (2B model, test venv, other caches) can be deleted.
- **The behaviour model is prepared, not trained** (round 8). Data, licences and time estimates: `DATASETS_AND_TRAINING.md`.
- **`scripts/start_backend.ps1` still listens on all network cards** (`--host 0.0.0.0`), so Tailscale and other machines on your network can reach it. The API key now protects it. Tell us if it should listen on this PC only.
- **Old code that is no longer used was left in place** (`apps/theft_detection/rules.py`, `core/vision/pipeline.py`). It can be deleted when you agree.
- **Left on disk outside the project:** `D:\scratch_uv.log` and `D:\tmp_t10\` (test logs, safe to delete), `D:\CV-Theft-Detection\tools\mediamtx\` (the test RTSP server as a zip, not unpacked or run).
