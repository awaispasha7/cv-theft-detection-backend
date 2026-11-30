# Behaviour model

## Data

Source: MEVA KF1 (Kitware / IARPA), CC BY 4.0 for videos and labels. Credit text: `datasets/behavior/ATTRIBUTION.md`.
Licence: https://creativecommons.org/licenses/by/4.0/ . Only the `drops-123-r13` drop is used (not `drop-4-hadcv22`).

Re-run (all resumable; public files only, no account):

```
./venv/Scripts/python.exe -I training/behavior/meva_fetch.py list      # annotation tree (GitLab project 4078)
./venv/Scripts/python.exe -I training/behavior/meva_fetch.py acts      # *.activities.yml for all clips (<= 4 parallel)
./venv/Scripts/python.exe -I training/behavior/meva_fetch.py choose --gb 24   # clips.csv (budget in GB of raw video)
./venv/Scripts/python.exe -I training/behavior/meva_fetch.py fetch --hours 3  # download + 960x540 H.264 re-encode, raw deleted
./venv/Scripts/python.exe -I training/behavior/build_index.py          # samples.csv, boxes/, splits.json
```

Files go to `D:\CV-Theft-Detection\datasets\meva\` (videos: `video960/<date>/<clip>.mp4`, no audio, original fps) and
the index to `D:\CV-Theft-Detection\datasets\behavior\` (`MEVA_DIR` / `BEHAVIOR_DIR` override the paths).
The S3 endpoint is slow per connection: the downloader uses the regional endpoint and restarts any connection
below 300 KB/s with a Range request.

Labels: `person_picks_up_object` -> pickup, `person_puts_down_object` -> putback, `person_transfers_object` ->
handover, `person_steals_object` -> theft (5 examples in all of MEVA: keep in the index, exclude from training),
`person_purchases` -> pay. `normal` = 2 s windows of tracked persons outside those five activities and
`hand_interacts_with_person`; every n-th window per actor in clip/actor/time order, n chosen so normal is about as
many as all positives (written to `splits.json`). `src_label` keeps MEVA's activity name (`none` for normal).
One sample per person actor per activity (a transfer gives one sample for each person).

Split rule (written once in `splits.json`): by recording date, all cameras of a date together.
train = 2018-03-05, 07, 09, 11; val = 2018-03-12 (+ 03-14, absent); test = 2018-03-13, 03-15. Never by clip.
The same actors recur across days (no cross-day actor id is published), so actor leakage cannot be removed.

`samples.csv` columns: `sample_id,dataset,split,video,fps,t0_s,t1_s,actor_id,label,src_label,box_file,min_h_px,med_h_px`;
times are seconds from file start; `box_file` = `boxes/<sample_id>.json` = `[[t_s,x1,y1,x2,y2],...]` in 960x540 px.
`splits.json` has `"partial": true` while fewer clips are indexed than planned.
Box files cover the span AND the span middle +- 2 s (half the longest tube window) as far as the actor is
tracked; `t0_s`/`t1_s` and `min_h_px`/`med_h_px` stay those of the span. MEVA annotates most pickup / putback
actors only during the activity (actor tracks of ~0.6 s), so for those the box file still ends with the span.
Non-landscape sources are skipped (`splits.json` `skipped_clips`; G639 is 1072x1920 and the 960x540 re-encode
squashed it); positives with fewer than 3 boxes in their span are counted in `dropped_positives_min_boxes`.

## Train

Model input ("person tube", `tubes.py`): 16 frames over a FIXED window around the middle of the sample's span,
2 s (default) or 4 s (`--window-s 4`), the same for every class, normal included. A window whose length follows
the annotated span (round 8 v1 "stretch") leaked the label (pay spans ~11 s, pickups ~0.6 s) and is gone.
Crop: ONE static square for the whole tube, the actor's box at the window middle (= the span middle; linear
between boxes up to 0.5 s apart) with 25 % padding, RGB uint8, for every class. Per-frame boxes froze at both
ends of the pickup / putback tubes only (their tracks are ~0.6 s), a label cue; live, the same rule is the
track's box at the moment of the action, held for the window. Skip rule: a sample with more than 25 % of the
central 2 s slots farther than 0.5 s from any box is skipped (the same samples for both windows). Two picture modes, same code: `full` = crop from the 960x540 file; `lowres` = frame scaled
by 240/540 (people as tall as on a 320x240 camera) + JPEG quality 40, then crop and resize up. Classes: pickup,
putback, handover, pay, normal (`theft` rows are excluded).
Frozen choice of the feasibility check (round 8 fix 1, on VAL, full index): **S3D, 112 px, 4 s window, lowres**;
the other settings were within noise (see `.superpowers/sdd/ROUND8/p-report.md`, Fix round 1).

```
# 1. tube cache (decode once; 1.23 MB per tube at 160 px, 602 KB at 112; decoding tops out at ~14-20 tubes/s).
#    Refuses to start (and stops) past a 12 GB cache or under 15 GiB free on the disk; file names hash the box
#    file, so a rebuilt index never serves old tubes. Delete the cache folder after an index rebuild.
./venv/Scripts/python.exe -I training/behavior/tubes.py D:\CV-Theft-Detection\datasets\behavior_tubes train,val lowres 112 4
# 2. fine-tune (val metrics each epoch, checkpoints last.pt / best.pt in --out)
./venv/Scripts/python.exe -I training/behavior/train.py --model s3d --mode lowres --size 112 --window-s 4 \
    --batch 64 --epochs 15 --cache D:\CV-Theft-Detection\datasets\behavior_tubes --out runs/behavior/run1
#    without --cache: decoded on the fly with full augmentation (flip, +-5 % shift, 0.9-1.1 scale, and with
#    --lowres-jitter a random lowres scale in 0.35-0.6), but limited to ~14 clips/s by decoding
./venv/Scripts/python.exe -I training/behavior/train.py --resume runs/behavior/run1/last.pt   # settings from the checkpoint
# 3. once, at the very end, after every choice is fixed (settings come from the checkpoint; refused a second time):
./venv/Scripts/python.exe -I training/behavior/train.py --test --resume runs/behavior/run1/best.pt
# 4. ONNX + latency (input uint8 B x 16 x S x S x 3 RGB, normalisation inside; output logits B x 5)
./venv/Scripts/python.exe -I training/behavior/export.py --ckpt runs/behavior/run1/best.pt --out models/behavior.onnx
# frozen-feature check (no fine-tune): probe.py extract / fit / freeze / test, see its docstring
```

Loss: cross-entropy weighted by inverse class frequency (normal is about half the samples, pay about 1 %).
Metrics: per-class recall / precision, macro-F1 and the confusion matrix, on all samples and on people >= 60 px in
the 240-line picture (`med_h_px x 240/540`, the pipeline's `behavior.min_person_h`); `best.pt` is chosen on the
latter. AdamW, cosine schedule with a short warm-up, AMP fp16. The frozen-feature check (`probe.py`) needs no
fine-tune: Kinetics features + a linear head, in minutes.

Known issue: cuDNN's BatchNorm3d kernels were 7x slower than PyTorch's own on this machine (torch 2.14 cu126),
so `train.build_model` runs BatchNorm without cuDNN (`NativeBN3d`).

## Settings for the RTX 3060 Ti (8 GB), 32 GB RAM

Measured 27 Nov 2026 (16 frames, AMP fp16, AdamW, `cudnn.benchmark` off, cached tubes, 4 workers; speed does not
depend on the window length or the crop rule):

| model | batch | GPU memory (process peak) | clips/s end to end | use |
|---|---|---|---|---|
| **S3D 112 px (frozen choice)** | 64 | 5.5-5.6 GB | 293.7-298.9 | alone on the GPU |
| **S3D 112 px** | 48 | 4.2 GB | 294.0 | next to the live pipeline (~3 GB) |
| S3D 160 px | 32 | 5.6 GB | 145.0 | alone on the GPU (40 is 6.9 GB GPU-only: too close to 7) |
| S3D 160 px | 24 | 4.3 GB | 142.9 | next to the live pipeline |
| R(2+1)D-18 112 px | 20 | 6.1 GB | 55.6 | alone on the GPU (24 goes over 7 GB) |
| R(2+1)D-18 112 px | 12 | 3.8 GB | 54.0 | next to the live pipeline |

- Use the tube cache: decoding the 960x540 files with a seek per sample tops out at ~14-20 clips/s on the
  6-core CPU, 10-20x slower than training from the cache (a cached DataLoader gives ~1,800 clips/s).
- Cache size: 602,240 bytes per tube at 112 px (1.23 MB at 160). Full index, lowres, 112 px, train + val
  (15,693 + 3,977 tubes): 11.85 GB - just under the 12 GB cap; both modes or 160 px do not fit (the fill
  command refuses). Delete the cache folder after an index rebuild (file names hash the box files anyway).
- `--workers 4` (default): each worker process commits ~1.2 GB (torch import); with 6 train + 6 eval workers
  Windows ran out of commit (32 GB RAM + 5 GB page file, ~10 GB free with the desktop apps open), so
  evaluation runs in the main process. A 4-worker run commits 10.6-12.9 GB in all.
- `cudnn.benchmark` stays off: +13 % speed, but its algorithm search took R(2+1)D batch 16 to 7.0 GB reserved.

## Time estimates

hours = examples x epochs / clips-per-s / 3600, with the measured end-to-end clips/s above (cache; evaluation
and the first epoch's ~30 s worker start not included; the live pipeline sharing the GPU would slow it further,
not measured). Full index train: 15,693 tubes after the skip rule; RetailAction train 17,222 (`rd-report.md`).

| train examples | **S3D 112 b64 (293.7 c/s)** 15 / 30 epochs | **S3D 112 b48 (294.0 c/s)** | S3D 160 b32 (145.0) | S3D 160 b24 (142.9) | R(2+1)D b20 (55.6) | R(2+1)D b12 (54.0) | no cache (14.0) |
|---|---|---|---|---|---|---|---|
| (a) full MEVA index, 15,693 | 0.22 / 0.45 h | 0.22 / 0.44 h | 0.45 / 0.90 h | 0.46 / 0.92 h | 1.18 / 2.35 h | 1.21 / 2.42 h | 4.67 / 9.34 h |
| (b) + RetailAction, 32,915 | 0.47 / 0.93 h | 0.47 / 0.93 h | 0.95 / 1.89 h | 0.96 / 1.92 h | 2.47 / 4.93 h | 2.54 / 5.08 h | 9.80 / 19.59 h |
| (c) + 2,000 owner clips, 34,915 | 0.50 / 0.99 h | 0.49 / 0.99 h | 1.00 / 2.01 h | 1.02 / 2.04 h | 2.62 / 5.23 h | 2.69 / 5.39 h | 10.39 / 20.78 h |

## How it would plug into the pipeline (not built)

1. **Frames, then one crop.** The crop is static, so the tube is cut from whole frames: use the per-camera frame
   ring the evidence writer already keeps (12 s, JPEG) or a small ring of 320x240 frames (230 KB each, ~5 s per
   camera), keyed by `frame.ts_ms`. At the event: take the track's box at the moment of the action, make it
   square with 25 % padding, cut the 16 slot frames with `tubes.crop` and resize to the trained size. Live
   320x240 frames are already the `lowres` picture (no JPEG step). Pick the 16 slots by `ts_ms` (nearest frame
   to each slot), not by frame index, so a varying camera fps gives the same window.
2. **The same window rule as training.** Training centres one fixed window (2 s, or the frozen choice's length)
   on the middle of the annotated span. Live, centre the same window on the moment the action happened: the pick
   record's `pick_ts` (when the item left the shelf; the `pick` event itself may be emitted later, after the
   shelf change is confirmed), the return's close time, or the event's `ts_ms` for the others; run the tube once
   the buffer holds half a window after that moment. This matches training because MEVA pickups / putbacks are
   short (median span 0.60 / 0.67 s): the span middle is within ~0.3 s of the moment of taking or putting, which
   is what `pick_ts` marks. The real offset between `pick_ts` and the hand-object contact on the owner's footage
   is not known: shadow mode must log it (move the centre if it is consistently off).
   Only on events: `pick`, `unknown_product_pick`, `return`, `concealment_suspected`, `exit_risk`, `exit` (a
   few dozen per hour), skipped for people under `behavior.min_person_h` (60 px), like the rules. Batch the tubes
   of one frame; ONNX via `core.vision.ort.create_session` (export.py gives a uint8 graph input). Measured
   ONNX Runtime CUDA: S3D 160 px 7.53 ms per tube at batch 1 / 4.08 ms at batch 8 (1,156 MB); S3D 112 px 6.25 /
   2.15 ms (648 MB); R(2+1)D-18 112 px 15.68 / 13.09 ms (2,192 MB).
3. **Shadow mode first.** Log the class scores into the alert evidence and the ledger only; no alert is
   changed. Compare offline against the rules and the owner's verdicts, then decide whether `normal`/`pay`
   scores may demote or delay an alert. The wording stays "suspicious behaviour", never "theft".
4. **Qwen3-VL-4B** stays the slow offline second opinion (under a second per alert, ~3.4 GB): the tube model is the
   cheap first filter on every event (milliseconds), Qwen3-VL-4B only for reviewing the owner's own footage
   on alerts that survive. Compare both on the same TUNING clips; the 18 sample videos are never training data.

## Fallback: skeleton model (not built this round)

A small temporal-conv or GRU network over RTMPose's 17 keypoints (x, y, score) for 32-48 frames, trained from
scratch (0.1-1 M parameters, minutes per run, no pretrained weights, so no weights licence question and no
clothing/background overfitting). Weaknesses: RTMPose runs only near shelves (`_worth_a_pose`), and at
60-100 px wrists are a few pixels, so keypoints are noisy. Build it if the RGB tube does not beat the rules on
the owner's clips, or if the Kinetics weights licence is not acceptable.

## Licences

| part | licence | mark |
|---|---|---|
| MEVA videos + annotations | CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ ; credit text in `datasets/behavior/ATTRIBUTION.md` (keep it with any model trained on it) | product OK with attribution |
| torchvision code (S3D, R(2+1)D-18) | BSD-3-Clause, https://github.com/pytorch/vision/blob/main/LICENSE | product OK |
| Kinetics-400 pretrained weights (`S3D_Weights.KINETICS400_V1`, `R2Plus1D_18_Weights.KINETICS400_V1`) | none stated; torchvision says weights "may have their own licenses" derived from the dataset (https://docs.pytorch.org/vision/main/models.html); Kinetics videos are YouTube clips | **unclear** for a product: the owner decides (or the skeleton model above, which has no pretrained weights) |
| RetailAction (not downloaded) | Standard.AI Dataset License (2025-09-24), product use up to USD 10k revenue | needs the owner's acceptance |

## Data still missing

- **Conceal** (item into bag / pocket / clothes): not in MEVA at all; the class the owner cares most about.
- **Pay** at a shop counter: MEVA `person_purchases` is 185 examples in all, not shop checkouts.
- **Shop scenes**: MEVA is a campus/bus-stop/school set; no shelves, baskets, staff. Real 320x240 DVR footage
  from the owner (2,000 labelled clips would be a good start) is the only source of the real domain.
- **RetailAction** (take / put at shelves, top view, ~13.8 GB for val + test + part of train) and other gated
  or click-through sets need the owner to accept their terms; nothing was downloaded on the owner's behalf.
- `theft` (5 in all of MEVA) cannot be trained; theft examples must come from the owner's footage.
