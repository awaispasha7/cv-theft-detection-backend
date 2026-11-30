# Datasets and behaviour model (round 8, 2026-11-27)

Goal: better shoplifting detection on 320x240 CCTV. This page says which public video sets we can use, what
their licences allow, which model to train, how long it takes on the RTX 3060 Ti, and what we need from you.
Nothing was trained beyond short speed tests. Nothing is committed.

## In short

- **Downloaded: MEVA only.** It is the only free, public set whose licence allows use in a product (CC BY 4.0,
  credit required). It has pick-up, put-back, hand-over and pay. 157 video clips, 8.2 GB on D:.
- **No public set has a "conceal" label.** Concealment, paying and real theft must come from clips acted and
  recorded in your shop.
- **Model to try: S3D** (small video-action model, 8 million weights) on a 112x112 cut-out around each person,
  16 frames over 4 seconds. **Trained on 30 Nov 2026:** test score 0.62 for people at least 60 px tall
  (0.53 for all), up from 0.35 before training (section 2). Not yet used by the live system.
- **Training time:** measured 22 min for 15 passes, plus 28 min once to cut out the person clips; with
  RetailAction only after the compressed store is built (section 3).
- **Qwen3-VL-4B** stays an offline check you run on finished alerts. It is too slow and too unproven to hide
  live alerts.

## 1. Datasets

"Product use" = may a model trained on it be used in your product.

| Set | What it shows | Licence | Product use | Status |
|---|---|---|---|---|
| [MEVA](https://mevadata.org/) | Fixed cameras on a campus (school, bus stop, hospital); pick up, put down, hand over, pay | CC BY 4.0 ([terms](https://mevadata.org/resources/MEVA-data-license.txt)) | **Yes**, with credit | **Downloaded** (157 clips) |
| [RetailAction](https://huggingface.co/datasets/standard-cognition/RetailAction) | Ceiling cameras in real shops; take / put / touch (97 % take) | Standard.AI licence ([text](https://huggingface.co/datasets/standard-cognition/RetailAction/blob/main/LICENSE)) | Yes until USD 10,000 product revenue; above that you must ask Standard AI for a licence (terms not stated). Also requires credit and de-identified data | **Needs you** to accept the licence (32 GB) |
| PoseLift / RetailS ([PoseLift data](https://drive.google.com/drive/folders/1aEkENZlVE4ZvF_BZXV1VJOwuiXQq6trn)) | Body poses only (no video); theft incl. concealment vs normal | Not stated | Unclear | **Needs you** to e-mail invent@charlotte.edu |
| MNNIT Shoplifting 2022 (Mendeley r3yjf35hzr) | 640x480; normal vs hiding items | CC BY 4.0 on paper | Yes on paper | No files online: the authors must send them |
| [CARR](https://doi.org/10.6084/m9.figshare.29470079) | One shop, still frames with boxes; picking, returning, viewing | CC BY 4.0 claimed, not verified | Unclear (README claims CC BY 4.0, not verified) | Not downloaded (19 GB, licence unchecked) |
| MERL Shopping | Staged overhead shop scenes; reach / retract | Research and teaching only | **No** | Not downloaded |
| UCF-Crime | Our 18 sample videos come from here | Research only | **No** | Test only, never training |
| VIRAT, TinyVIRAT, AVA, Kinetics | Outdoor or YouTube | Agreement / unclear | Unclear | Skipped |

### What MEVA gives us

Training samples made from 156 of the 157 clips (one is filmed upright and was left out):

| Label | Train | Validation | Test |
|---|---|---|---|
| pick up | 3,495 | 881 | 436 |
| put back | 3,323 | 677 | 419 |
| hand over | 1,240 | 374 | 411 |
| pay | 76 | 50 | 60 |
| normal | 7,749 | 2,050 | 1,646 |
| theft | 1 | 0 | 4 (too few: not trained) |
| conceal | 0 | 0 | 0 |

- "Normal" leaves out moments where the same person is labelled doing an action under another track number
  (MEVA gives each action its own short track; 18,414 such candidate windows dropped, index of 30 Nov 2026).
- Split by recording date, so no clip is in two sets: **train** 5, 7, 9 and 11 March 2018, **validation**
  12 March, **test** 13 and 15 March. Our 18 sample videos are not in any of them. The same actors and cameras
  appear in train and test, on different days, so the test score looks a little cleaner than it is.
- People are small: median 69 pixels tall in the 960x540 copy, about 31 pixels in a 320x240 picture. 8 in 10
  are under the 60 pixels the live system acts on.
- Files: `D:\CV-Theft-Detection\datasets\meva\` (videos and labels), `D:\CV-Theft-Detection\datasets\behavior\`
  (the sample list, person boxes, the split and `ATTRIBUTION.md`, the credit line MEVA requires).

## 2. Which models

| Model | Role | Verdict |
|---|---|---|
| **S3D**, 112 px person cut-out, 16 frames over 4 s | Behaviour: pick up / put back / hand over / pay / normal | **Try this first** (after your OK): cheap to train, decide on its test result |
| R(2+1)D-18 | Same job | No better on the check, 5x slower, more memory: not chosen |
| Body-pose sequence model (on our own keypoints) | Same job | Not built. Worth building next: no weights licence question, and body movement may show pick vs put better than a tiny picture |
| Qwen3-VL-4B (4-bit) | Offline second opinion on finished alerts ("shop employee?") | Kept as a tool, not live: removed 1 of 22 wrong alerts on held-out clips, lost 0 of 3 right ones |

**Licence warning:** S3D and R(2+1)D start from weights trained on Kinetics-400 (YouTube clips). The code is
free for products (BSD-3), but **the weights have no stated licence**. You decide: accept that risk, or we
build the pose model, trained from scratch (no such question).

### Fit for 320x240 and the RTX 3060 Ti (8 GB) + 32 GB RAM

Quick check: the Kinetics model kept as it is and only a last layer trained. This is **not** the trained
model, and MEVA is not a shop. Score = macro-F1, 0 to 1, the average over the five labels (guessing scores
about 0.2).

| Picture | Validation (12 March) | Test (13 + 15 March, one run) |
|---|---|---|
| 320x240-like (shrunk + JPEG) | 0.36 | **0.346** |
| Full 960x540 | 0.31 | 0.378 |

For people at least 60 pixels tall in the 240-line picture. Normal walking and standing is recognised best (about half);
pick up, put back, hand over and pay only about 1 in 3. An earlier, higher score (0.51) was wrong: it let
the model see how long each action lasted, which the live camera cannot know. The independent review caught
it and the check was redone.

What this meant: the ready-made model barely told these actions apart in tiny pictures.

**After training (30 Nov 2026):** S3D 112 px, 4 s, 320x240-like picture, 15 passes, best pass chosen on
validation (pass 9), then ONE test run. Model: `runs/behavior/s3d_lowres_4s_r9/best.pt`.

| | Validation (12 March) | Test (13 + 15 March, one run) |
|---|---|---|
| People >= 60 px | 0.49 | **0.62** |
| All people | 0.47 | 0.53 |
| People under 40 px / 40-60 px | | 0.43 / 0.44 |

Test, people >= 60 px, share of each action found: pick up 57 %, put back 59 %, hand over 65 %, pay 59 %,
normal 85 %. Pay is unreliable: only 76 training examples, it found none on validation, and on test only 1 in 4
"pay" answers was right. The test scored higher than validation partly because the test days have more large
people; with this few examples, scores move by several points. MEVA is not a shop, so the score on your cameras
will differ. Your own shop clips matter more than more public data.

| | S3D 112 px |
|---|---|
| Training speed | 294 clips per second at 4.2 GB graphics memory (leaves room for the ~3 GB live system) |
| Live use | 6.25 ms per person clip, 0.65 GB graphics memory |
| RAM | about 4 GB used (Windows reserves up to 13 GB); 4 data workers, because of the Windows memory limit |

## 3. Training time (S3D 112 px, your card, measured speed)

| Data | Training clips | 15 passes | 30 passes |
|---|---|---|---|
| MEVA | 15,825 | 13 min | 27 min |
| + RetailAction | ~32,900 | 28 min | 56 min |
| + 2,000 clips from your shop | ~34,900 | 30 min | 59 min |

Measured on 30 Nov with the computer also running other programs: 15 passes took 22 min (1.2-2.5 min per pass
including the check). This needs the person cut-outs prepared once and kept on disk (MEVA: 12 GB in
`D:\CV-Theft-Detection\datasets\behavior_tubes`, 28 min measured).
Without that, training is 10-20x slower (5-21 hours). With RetailAction the store would be about 20 GB: then
we store the cut-outs compressed (a small change, not built).

## 4. What we need from you

1. **API key:** set `API_TOKEN`, or read `data/api_token.txt` after the first start, and type it once in the
   dashboard.
2. **Your shop clips** (most important): acted conceal (pocket, bag, clothes), hand-over and pay scenes, plus
   normal shopping, from the real cameras. No public set has these.
3. **RetailAction:** accept its licence if you want it (we will then download it, 32 GB).
4. **PoseLift:** e-mail invent@charlotte.edu about product use, if you want pose data with concealment.
5. **Kinetics weights:** accept the unclear licence before the trained model goes into the product, or ask for
   the pose model instead.

Technical details: `training/behavior/README.md`.
