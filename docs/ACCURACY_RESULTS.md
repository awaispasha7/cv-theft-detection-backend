# Accuracy round: results on the sample videos

27 November 2026. All 18 sample videos were run twice through the system: once as it was before this
round ("before") and once as it is now ("now"). Every alert was then checked by eye, without knowing
which run it came from.

## In short

- **Thefts caught on the right person: 8 of 18, before and now** (by eye). Nothing new was caught
  and nothing was lost. (The last report said 7 of 16 for the same alerts: two thefts were added since,
  both missed, and this check called one more 014 alert right; see the end.)
- **Wrong alerts: 31 before, 25 now** (22.5 to 18.2 per hour of footage).
- **All of that gain is on one clip (012), which the changes were tuned on.** On the 8 held-out clips
  the two changes did not change a single alert: **no effect there, neither better nor worse.** The
  long clothes-shop clip 014 still gives 22 wrong alerts in 37 minutes.
- **Two changes were kept:**
  - **Staff areas:** a person who stands 3 s in a marked staff area (behind a counter) raises no
    alerts.
  - **Too small to judge:** nobody gets a "picked up an item" mark when the person is under 60 pixels
    tall, because hands cannot be seen at that size.
- **Pretrained models (AI models made by others) were tested. None is kept.** On the tuning clips
  none removed enough wrong alerts, or what it removed is already removed for free by the "too small"
  rule. Run once on all 18 videos for information, the best one (a small vision-language model asking
  "is this a real person?") removed 4 of the 22 wrong alerts in held-out clip 014 and lost no right
  alert: a first hint, from one clip, worth testing on your own footage. Details below.
- An alert means "suspicious behaviour to check", never "confirmed theft".

## What was run

| | |
|---|---|
| Videos | the same 18 files as in `LOW_RES_RESULTS.md`: 15 public shoplifting clips (320x240) and 3 development clips; 19 runs, 1.38 hours of footage |
| Thefts | **18** (was 16): two were added this round from the public UCF-Crime notes, one in 004 (most likely a pickpocket at the counter) and a second one in 007 (uncertain) |
| Tuning clips (used to design the changes) | 003, 009, 010, 012, 013, 015, 016, 017 and the 3 development clips: 8 thefts, 0.49 hours |
| Held-out clips (not looked at while designing) | 001, 004, 005_a, 006_a, 006_b, 007, 008, 014: 10 thefts, 0.88 hours |
| "Before" | the system without the two changes (`data/batch/acc_base`); it gives exactly the same alerts as the run in `LOW_RES_RESULTS.md` |
| "Now" | the system as it is (`data/batch/acc_final`) |
| Machine, time | RTX 3060 Ti, TensorRT: before 31 min 45 s (2.6 times faster than real time), now 32 min 56 s (2.5 times) |

Each alert was counted two ways:

- **By eye:** a separate checker looked at every alert picture and 6 frames around it, without
  knowing which run it came from. RIGHT = the box is on the thief (or an accomplice) during the
  theft; WRONG = another person during a theft; NO = no theft at that time.
- **Automatic:** the computer checks whether the alert box holds the thief's position, which was
  marked by hand on the clip every 1 to 10 seconds. When no mark is close in time, it cannot check
  ("not checkable").

## Before and now

| | Before, by eye | Now, by eye | Before, automatic | Now, automatic |
|---|---|---|---|---|
| **Tuning clips: thefts on the right person** | **5 of 8** | **5 of 8** | 5 of 8 | 5 of 8 |
| Tuning clips: wrong alerts | 9 (18.3 per hour) | **3 (6.1 per hour)** | 9 (18.3) | 3 (6.1) |
| **Held-out clips: thefts on the right person** | **3 of 10** | **3 of 10** | 1 of 10 (2 not checkable) | 1 of 10 (2 not checkable) |
| Held-out clips: wrong alerts | 22 (24.9 per hour) | 22 (24.9 per hour) | 19 (21.5) | 19 (21.5) |
| **All 18 videos: thefts on the right person** | **8 of 18** | **8 of 18** | 6 of 18 (2 not checkable) | 6 of 18 (2 not checkable) |
| All: wrong alerts | 31 (22.5 per hour) | **25 (18.2 per hour)** | 28 (20.3) | 22 (16.0) |
| Alerts in total | 41 | 35 | 41 | 35 |

- The automatic count misses 3 right and 3 wrong alerts (one in 013, five in 014), which it could
  not check. Where it could check, it agreed with the eye on every alert (35 of 35 before, 29 of 29
  now).
- "Time only" (an alert inside a theft's time, whoever is boxed): 9 of 18 thefts in both runs; 27
  alerts outside every theft before, 21 now.
- Single steps (automatic, within 3 seconds): pick-ups found 11 of 18 in both runs, extra pick-up
  notes 292 before, 268 now; hand-into-shelf 30 of 34 found in both, 2,698 extra notes in both;
  hiding 2 of 21 in both. These notes raise no alert by themselves.

## Per clip (now; by eye)

| clip | set | result now | why, when missed | wrong alerts now (before) |
|---|---|---|---|---|
| 001 | held-out | missed | nobody was seen reaching the exit (steep top-down view) | 0 (0) |
| 003 | tuning | missed | the take is hidden by a fan and a seated customer, so no pick-up was seen | 1 (1): a customer at the bottom exit strip |
| 004 | held-out | missed | the new theft is most likely a pickpocket at the counter: no shelf take to see | 0 (0) |
| 005_a | held-out | missed | the item is taken out of view and handed over; a hand-over is not a pick-up | 0 (0) |
| 006_a | held-out | no theft | - | 0 (0) |
| 006_b | held-out | missed | a hand-over again | 0 (0) |
| 007 | held-out | both thefts missed | theft 1: the clip ends before she leaves; theft 2 (uncertain, new): no alert, not studied further | 0 (0) |
| 008 | held-out | **caught**, right person | - | 0 (0) |
| 009 | tuning | **caught**, right person at the door | - | 2 (2): two customers at the door |
| 010 | tuning | missed | the item is about 6x10 pixels, too small to see go | 0 (0) |
| 012 | tuning | **caught**, right person leaving | - | **0 (6)**: the staff at the far end are now marked staff, and the tiny boxes are too small |
| 013 | tuning | **caught**: two group members | - | 0 (0) |
| 014 | held-out | **2 of 3** (takes 2 and 3) | take 1: the alert is on another person at the back | 22 (22): shoppers and staff at the back, clothes displays, the thief at times when no take was seen |
| 015 | tuning | **caught**, right person | - | 0 (0) |
| 016 | tuning | **caught**, right person (two alerts on her) | - | 0 (0) |
| 017 | tuning | missed | the clip ends 2 seconds after the take | 0 (0) |
| 3 development clips | tuning | no theft | - | 0 (0) |

## Pretrained models researched and tested

**Searched:** no released model detects shoplifting on 320x240 CCTV out of the box. The shoplifting
models found either have no weights to download or were trained on these very public clips. Action
models need training (not allowed this round), skeleton models need clear hands and are
non-commercial, hand-and-object detectors need hands larger than a few pixels, and "anomaly" models do
not say which person. Three were tested: two small vision-language models (they look at the alert
pictures and answer a yes/no question) and one per-person action model.

**How they were tested:** each model was tried as a second opinion on every alert ("veto": drop the
alert when the model says no). The question, wording and cut-off were chosen on the tuning clips
only, then frozen. Here they were run once on all 35 alerts of "now", for information only: **they
are not part of the system.**

| model (licence) | question | tuning clips (chosen there) | all 18 videos, "now" (information) | memory, time | verdict |
|---|---|---|---|---|---|
| Qwen3-VL-2B (Apache-2.0, runs in the product's Python as is) | "Did this person take goods and leave without paying?" | removes 1 of 9 wrong alerts, loses no theft | removes **1 of 25** wrong alerts (009), loses none of the 10 right ones | 4.3 GB, 0.5 s per alert | dropped: too little |
| Qwen3-VL-4B, 4-bit (Apache-2.0; needs a new package, bitsandbytes) | "Is the thing in the red box a real person?" | removes 3 of 9, loses none; but the 3 are exactly the smallest boxes, which the free "too small" rule now removes | removes **4 of 25** wrong alerts, all in held-out 014 (a trousers rack, a garment rack, a white-shirt figure with hanging clothes, and a real woman with a baby), loses none of the 10 right ones | 3.1 GB, 0.7 s per alert | not kept (see below) |
| SlowFast action model (code Apache-2.0, weights: no licence stated) | "pick up", "carry", "give" scores per person | no difference between real and extra pick-ups, or between right and wrong alerts | not run | 0.35 GB | stopped |

What the 4B result means:

- It is the **first sign of a gain on a held-out clip**: 4 of 22 wrong alerts in 014 gone, no right
  alert lost, with a cut-off chosen before 014 was looked at.
- But it rests on **one clip**. 014 is in the training part of the public UCF-Crime collection; the
  model's makers do not list their training videos, so it may have seen it. The held-out clips that
  are in UCF-Crime's test part (001, 004, 005_a, 007) have no alert, so they cannot show anything.
- One of the 4 is a real person (the woman with a baby), so the "not a person" answer was wrong
  there even though the alert was wrong too. On hand-labelled crops of the tuning clips the same model
  called 11 of 13 mannequins, posters and stools "real people".
- It needs the person's box on every frame of the evidence clip (not stored today) and a new package.
- **Worth a proper test on your own footage**, not worth adding now.
- The 2B model's scores are coarse: three right alerts sit just above its cut-off (0.56 against 0.5).

## What was tried and dropped

All on the tuning clips, one change at a time; a change was kept only if it removed wrong alerts
without losing a right one.

| idea | result | decision |
|---|---|---|
| Staff areas (3 s in a marked staff area = staff) | 4 wrong alerts fewer, none lost | **kept** |
| Too small to judge (under 60 pixels tall: no pick-up mark) | 4 wrong alerts fewer, none lost | **kept** |
| Both together | 9 wrong alerts down to 3, none lost | **kept** (this is "now") |
| Ignore areas over mannequins and posters | no wrong alert fewer, one found pick-up lost | dropped, code removed |
| Drop a person box that sits inside a bigger one (double boxes) | lost the 013 theft, added wrong alerts | dropped, code removed |
| Distrust a person whose identity jumped at the exit | would lose the right alerts in 013 | not built |
| Check the pick-up by a hand in the changed shelf area | would lose 013 (no hand visible at that size) | not built |
| An exit only when the person leaves the picture | would remove 1-2 wrong alerts but also one right alert in 013 (013 stays caught by its second alert), and delay every alert | not built (a later step) |

## Is custom training needed?

**Not yet.** Three reasons:

- **Most misses have no evidence in the picture.** At 320x240 the take is hidden, out of view, or the
  item is a few pixels. Training cannot bring back pixels that are not there. A public test on
  low-resolution security video (TinyVIRAT) shows even models trained on thousands of clips reach only
  about 0.3-0.5 F1.
- **No public dataset looks like a small shop's cameras** and can be used in a product. The close ones
  are research-only or have no clear licence.
- **Most wrong alerts come from shop layout** (staff, exit traffic, displays). Zones, staff areas and a
  second-opinion check fix that more cheaply than a new model.

It becomes worth it once your own footage (720p or better) is labelled. Order: (1) a pose model that
learns what normal movement looks like per camera (needs no theft labels, only normal days);
(2) a small person-clip model for "hide in pocket / bag / clothes" and "hand-over" (needs a few hundred
acted examples of each); (3) tuning the second-opinion check on your alerts. Each one only re-ranks or
removes alerts the rules already raise, and is kept only if it helps on actors and days it was not
trained on.

## Datasets

| dataset | what is in it | licence (use in a product?) | link |
|---|---|---|---|
| **Your own footage** | the only data that matches your cameras | yours | see the list in the plan, section 5 |
| MEVA | 328 h of multi-camera security video; labels: picks up, puts down, transfers, steals, purchases | CC BY 4.0 (yes) | https://mevadata.org/ |
| RetailAction | 41 h, 10 US convenience stores, top view; take / put / touch at shelves | own licence: free, also commercial, until product revenue passes USD 10,000 | https://huggingface.co/datasets/standard-cognition/RetailAction |
| PoseLift and RetailS | real store cameras, poses only (same format as ours); theft vs normal | unclear: ask the university first | https://github.com/TeCSAR-UNCC/PoseLift , https://github.com/TeCSAR-UNCC/RetailS |
| UCF-Crime (+ UCA text labels) | the source of our 15 clips; 50 shoplifting videos | research only (no) | https://www.crcv.ucf.edu/projects/real-world/ , https://github.com/Xuange923/UCA-dataset |
| TinyVIRAT-v2 | low-resolution activities (people 10-128 px) | not stated | https://www.crcv.ucf.edu/tiny-actions-challenge-cvpr2021/data/TinyVIRAT-v2.zip |
| AVA | movies; per-person carry, pick up, put down, give, take | labels CC BY 4.0, videos belong to their owners | https://sites.research.google/gr/ava/download/ |
| MERL Shopping | 106 staged overhead videos; reach to / retract from shelf | non-commercial (no) | https://merl.com/research/license/MERL_Shopping_Dataset |
| NTU RGB+D 120 | lab videos; put into bag, reach into pocket, give object | academic only, sign-up (no) | https://rose1.ntu.edu.sg/dataset/actionRecognition/ |

Full list with sizes and notes: `.superpowers/sdd/ACCURACY/r2-datasets.md`.

## Next steps

1. **Send footage from your own cameras:** 2-5 normal trading days per camera, plus acted scenes
   (hide in pocket, bag, jacket; hand-over; pay and leave; put back), at the best resolution, and the
   same minutes from a low-resolution sub-stream of one shelf camera and one door camera.
2. **Draw staff areas per camera,** including the strip of counter where staff are cut off at the waist.
3. **Test the "is it a real person?" check on your footage.** It needs a new package (bitsandbytes) and
   about 3 GB of graphics memory, and the person's box saved on every evidence frame. Add it only if
   it removes wrong alerts there without losing right ones.
4. **Then try two rule changes on your footage:** "an exit counts only when the person leaves the
   picture" (fewer doorway false alerts, slightly later alerts), and following an item that is handed
   to a second person.
5. **Fine-tuning** only after steps 1-3, as described above.

## What these numbers do not prove

- **The amounts are small.** 18 thefts and 83 minutes of footage. One clip moves a row: all of the
  gain is on 012, and 22 of the 25 wrong alerts are in 014.
- **The changes did not help on the held-out clips.** They neither helped nor hurt there. The held-out
  clips with staff areas (004, 006_a, 006_b, 007, 008) had no wrong alerts to remove, and 014 has no
  area where only staff stand and no pick-up on a person under 60 pixels.
- **Staff areas depend on how they are drawn per shop.** In 003 the salesmen are hidden behind the
  counter up to the waist, so they were never marked staff.
- **The truth was made by an AI**, not checked by a person: the theft times, the thief's position
  and both eye checks. Some thefts are uncertain (001, 003, 005_a, 006_b, 007, 012, and the new 004
  and 007 thefts).
- **The held-out clips had been seen once before**, in the previous full run (`LOW_RES_RESULTS.md`).
- **Two eye checks disagree on one alert.** The earlier check called the 014 alert at 1135 s (two
  boxes on one person number) "cannot tell": it judged that the exit was made by a man at the back,
  not the thief. This check called it right (one box on the thief, a thin second box on a rack).
  Without it, 014 has 1 of 3 and all videos 7 of 18.
- **The wrong-alert count also moved between checks:** the last report counted 28 wrong alerts for
  the same 41 alerts, this check 31. Three alerts the earlier check could not judge (the thief in 014
  at times when no take was seen) are counted wrong here.
- **The checker was least sure about 4 alerts:** 013 at 22.8 s (one tall box over two group members:
  called right), 014 at 1135.2 s and 1827.9 s (two boxes, one on the thief and one on a rack or a red
  garment: called right) and the other 014 alert at 1135.2 s (the box touches the thief's head but
  fits the woman behind her: called wrong).
- **These are public clips from other shops.** They say nothing yet about your cameras, and they are
  chosen because a theft happens in them, so they do not show how many false alerts a normal day
  gives.
- **Licence:** the 15 shoplifting clips come from the UCF-Crime research collection: research use
  only. A model trained on UCF-Crime may have seen them; the tested Qwen3-VL models do not list their
  training videos, so this cannot be ruled out.

## Alert pictures

Right person, kept in both runs: the 012 thief leaving at the top.

![012: right person](accuracy_results/012_right_person.jpg)

Removed now: a salesman at the far end of 012, now marked staff.

![012: staff alert removed](accuracy_results/012_staff_removed.jpg)

Still there (held-out clip 014): the box is on a rack of hanging trousers.

![014: display false alert](accuracy_results/014_display_false_alert.jpg)

## How to repeat

From the `cv-theft-detection-backend` folder:

    ./venv/Scripts/python.exe scripts/batch_offline.py --media ../test-media --configs configs/samples --out data/batch/acc_final --profile configs/profiles/tensorrt.yaml

For "before", use a copy of the profile with the line `behavior: {staff_s: 0, min_person_h: 0}` and
`--out data/batch/acc_base`. The scripts and the eye-check files are in `.superpowers/sdd/ACCURACY/e/`.
