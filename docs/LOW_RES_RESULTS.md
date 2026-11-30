# Results on the sample videos (low-resolution CCTV, mostly 320x240)

26 November 2026. Every video in `test-media` was run through the finished system, offline, on the GPU, twice.

**Newer results (27 November): `ACCURACY_RESULTS.md`.** Since this report two thefts were added to the
truth sheets (004, 007; 18 in total), every alert is checked against the thief's position, and two
false-alert filters were added.

## In short

- **The system caught the right person in 7 of the 16 thefts.** These were the thefts where one clearly
  visible person takes something and walks out through a marked door or aisle end.
- **It missed the other 9:**
  - items handed from one person to another;
  - takes hidden behind something or out of view;
  - very small items;
  - clips that end before the thief leaves;
  - a woman who hid clothes below the camera's view and left by the bottom edge.
- **False alerts: about 20 per hour of footage.** Most of them come from two long clips where staff and
  customers walk through the exit area all day.
- **The low-resolution change made today gives fewer false alerts (31 down to 27).** It did not catch
  more thieves (7 before, 7 now). It also adds many more "hand at shelf" notes, which raise no alerts.
- **Speed: 2.5 times faster than real time.** About 83 minutes of footage took 32 minutes. One hour of
  footage takes about 24 minutes on this computer (RTX 3060 Ti).
- **The honest limit:** at 320x240 the system can follow people and tell when someone with a picked-up
  item walks out. It cannot see hands well enough to see hiding, and it cannot see small items.

## What was run

| | |
|---|---|
| Videos | 18 files: 15 public shoplifting clips (all 320x240) and 3 development clips (640x360, 768x432 and 720x404, no theft) |
| Runs | 19 per pass. Two clips are edited compilations: 005 has one usable part, and 006 has two parts (006_a without a theft, 006_b with one) |
| Footage | 1.38 hours (82.6 minutes) per pass |
| Thefts in the footage | 16, in 14 runs. Clip 014 has three. 004, 006_a and the 3 development clips have none |
| Machine | One RTX 3060 Ti (8 GB), offline, no Docker. TensorRT was used for the person detector in every run |
| Time | "Now" pass: 32 min 30 s. "Before" pass: 32 min. Speed x2.5 including saving the evidence |
| Two settings | **Now**: the system as it is. **Before**: the same, with the one low-resolution change switched off (`pose: {low_res_h: 0}`) |

**Where the results are:**

- `data/batch/final/` is the "now" run and `data/batch/before/` is the "before" run.
- Each has a `REPORT.md` with every score and a link to each alert's picture and video clip.
- Each clip has its own folder. In it, `evidence/19700101/` holds one `.jpg` (the alert picture, with
  the person boxed in red) and one `.mp4` (about 12 seconds around the alert) per alert. The odd date
  folder is because offline videos start at time zero.
- Every alert has both files: 41 alerts now and 45 before, with no file missing.
- I checked three clips (008, 014, 015) with ffprobe: H.264, 320x240, 10 frames per second, 10.6-11.9 s
  long. The 008 clip shows the thief reaching over the monitor and taking the phone, 2 seconds before the
  alert.

## Results: before and now

Two ways of counting:

- **Time only (automatic):** an alert counts as "detected" if it falls in the theft's time window. It
  does not matter who is in the box.
- **Checked by eye:** I looked at every alert picture, and at the video around it when the picture was
  not enough. An alert counts only if the box is on the thief.

| | Before | Now |
|---|---|---|
| Thefts with an alert in their time window (time only) | 10 of 16 | 9 of 16 |
| **Thefts with an alert on the right person (by eye)** | **7 of 16** | **7 of 16** |
| Alerts in total | 45 | 41 |
| Alerts on the right person | 8 | 9 (one is a second alert on the same thief) |
| False alerts, time only (outside every theft) | 31 (22.5 per hour) | 27 (19.6 per hour) |
| **Wrong alerts by eye (no theft, or the wrong person)** | **34 (24.7 per hour)** | **28 (20.3 per hour)** |
| Alerts I could not judge | 3 | 4 |
| Runs that failed | 0 | 0 |

- The "before" run looks better by time only (10 against 9) because of one alert in 006_b. That alert
  was on the shopkeeper running to the door, 13 seconds after the thief had left: a wrong-person alert.
  By eye both settings catch the same 7 thefts.
- **Without clip 014, false alerts are 12 per hour now** (9 in 45.5 minutes). Clip 014 alone (37
  minutes) has 18.
- **How fast the alerts come.** Every alert is a "leaving with an item" alert, so it comes when the
  thief reaches the exit. These are the seven right-person alerts now, in seconds from the start of the
  theft:

| clip | 015 | 013 | 008 | 009 | 016 | 012 | 014 (third theft) |
|---|---|---|---|---|---|---|---|
| seconds | 4.9 | 13.8 | 13.9 | 23.1 | 24.1 | 252.8 | 303.9 |

- In 008 and 015 the alert came 1.4 and 1.6 seconds after the item was taken.

**Single steps of a theft (automatic, by time only, within 3 seconds).** "found / in the truth sheet"
is how many of the thief's actions were found; "+ extra" counts the events that match no listed action.

| step | Before | Now |
|---|---|---|
| Hand into a shelf ("reach") | 27/32, + 2178 extra | 29/32, + 2699 extra |
| Item picked up | 9/17, + 293 extra | 10/17, + 293 extra |
| Item hidden ("concealment") | 3/19, + 67 extra | 2/19, + 72 extra |
| Leaving with an item | 5/16, + 46 extra | 5/16, + 44 extra |

- The "extra" reaches and pickups include staff and honest customers handling goods. They are notes for
  the record, not alerts.
- The low-resolution change adds about 520 extra reach notes (+24 %).

## Per clip ("now"; by eye)

| clip | what happens | result now | main reason when missed | false alerts now (before) |
|---|---|---|---|---|
| 001 | A man pushes a flat item under his T-shirt and walks out up the aisle | missed | Nobody was seen reaching the exit: the steep top-down view loses people as they walk away | 0 (0) |
| 003 | A woman tucks something into her waistband | missed | The take is hidden by a fan and a seated girl, so no pickup was seen | 1: a customer at 23 s (2: also a man with a backpack) |
| 004 | A long sale at a counter, no theft | - | - | 0 (0) |
| 005_a | An item is brought in from out of view, handed over and hidden in a jacket | missed | The take is out of view, and a hand-over is not seen as a pickup. The man was seen leaving | 0 (0) |
| 006_a | No theft | - | - | 0 (0) |
| 006_b | A small box is handed to a man, who walks out | missed (before: an alert on the shopkeeper, the wrong person) | A hand-over again: no pickup on him. He was seen leaving | 0 (0) |
| 007 | A woman pushes fabric into her bag | missed | The clip ends before she leaves | 0 (0) |
| 008 | A man takes a phone off a desk and leaves by the door | **detected**, right person | - | 0 (0) |
| 009 | A man lifts a phone box off the counter and walks out | **detected**, right person at the door | - | 2: two customers at the door at 40 s and 65 s (2) |
| 010 | A girl takes a small item into her backpack | missed | The item is about 6x10 pixels, too small to see go. She was seen leaving twice | 0 (0) |
| 012 | A woman may slip a saree into her lap (the sheet says uncertain) | **alert on her** as she leaves | - | 6: staff at the far end (7) |
| 013 | A group sweeps clothes into bags | **detected**: two group members | - | 0 (0) |
| 014 | A woman takes a garment three times in 37 minutes | **1 of 3** (the third theft) | Takes 1 and 2: the alerts in those windows are on other people (a man at the back, a woman with a baby), or on a person number she shares with a man at the back. Her takes were not seen as pickups on her. She left by the bottom edge, where no exit is marked on purpose (she also crouches there) | 18 (19): staff, a mannequin, clothes displays, other customers. 3 of them are on her at times when no take was seen |
| 015 | A man pockets a small item and walks out | **detected**, right person | - | 0 (0) |
| 016 | A woman takes a boxed laptop, hides it and walks out | **detected**, right person, plus a second alert on her (her body was split into two boxes) | - | 0 (0) |
| 017 | A man reaches over a counter | missed | The clip ends 2 seconds after the take | 0 (0) |
| 3 development clips | Normal shopping, no theft | - | - | 0 (1 before: a small figure at the end of the aisle) |

## Alert pictures

Right person: the thief in 008 standing in the door with the phone, 1.4 seconds after taking it.

![008: right person](low_res_results/008_right_person.jpg)

Right person: the thief in 015 walking out with the item in his pocket.

![015: right person](low_res_results/015_right_person.jpg)

Right person: the thief in 016 leaving at the back of the aisle with the laptop under her sari.

![016: right person](low_res_results/016_right_person.jpg)

Wrong person: in 014 the box is on a woman with a baby, who stands next to the thief (the thief is the
woman in the leopard print at the bottom).

![014: wrong person](low_res_results/014_wrong_person.jpg)

No theft: in 014 the "person" is the shirt mannequin over the table.

![014: mannequin](low_res_results/014_mannequin_false_alert.jpg)

## What was tried to improve low-resolution detection

Most of this was tested on five short clips with 9 pickups, and checked on other clips with 5 thefts.
One event decides most rows, so these are small tests.

**What we can say with confidence:**

- **Picture clean-up does not help.** Better upscaling, local contrast (CLAHE), sharpening and denoising
  do not help the person detector or the pose model at 320x240. CLAHE and denoising make detection
  slightly worse.
- **Cropping to the shelf areas cannot magnify on these camera views,** because the shelf zones fill
  most of the picture.
  - Even a crop centred on the thief (160 px, about 1.5-2x larger) added coverage in only 8 of 144
    frames.
  - Finding the person is not the main limit: the thief is tracked at 8 of 9 takes.
- **Some settings made no difference or were worse:**
  - Turning product classes off changes nothing.
  - A smaller minimum size for person matching is worse.
  - A smaller minimum size for pose changes nothing.
- **Kept: the wider pose crop** (automatic below 720 lines). It gives more usable wrists on every tuning
  clip (35 % to 49 %) and fewer false alerts, at no cost in time.
  - Its price is more false "reach" notes.
  - On one development clip it also gives more low-level "hand near body" notes (3 to 6).
  - On the whole folder today: false alerts 31 to 27, the same 7 thieves caught, and 24 % more reach
    notes.
- **Dropped: 16-pixel shelf cells.** They see more shelf changes at true takes, but they put no more
  pickups on the right person. On clips they were not tuned on they brought more false alerts (3 to 7).

**Not shown to help in a small test** (this does not mean they cannot help):

- **A lower score limit for wrists.** On the five tuning clips it did about as well as the wider crop:
  all 20 reaches found and 4 of 9 pickups on the right person. But its wrists were less reliable, and it
  gave more false reach and hand-near-body notes. It was not tested on the other clips, or together with
  the wider crop.
- **Using the elbow when the wrist is not visible.**
- **A larger pose model.** No clear gain, mixed results, and 22 % more pose time.
- **Shelf-area crops for cameras where the shelves are a small part of the picture.** Not tested: we
  have no such footage.
- **Other grid sizes, and other tracker or detector thresholds.** Not tried beyond one earlier test on a
  single clip.
- **The 720-line cut-off itself.** The wider crop was measured at 240 lines and shown to do no harm at
  360-432 lines. Cameras at 480 or 576 lines get it untested.

## What works at 320x240 and what does not

| capability | at 320x240 | evidence | from what picture size |
|---|---|---|---|
| Finding people | Yes, for upright people who stand out from the background. Weak when they bend, are seen from straight above, are dark, or are half hidden | Thief tracked at 8 of 9 takes (earlier study). All 19 runs of each pass finished without an error | Down to about 50 px of person height, size is not the main limit: contrast and posture are |
| Following a person (tracking) | Yes for one clear person. Breaks in crowds and when people bend | 014: one person number was shared by the thief and a man at the back (two alerts). 016: the thief split into two boxes (two alerts) | - |
| One number per person over time | Only for people about 64 px or taller, outside crowds | Earlier study: small people get new numbers | about 64 px person height |
| Hand into a shelf (reach) | Partly: most real reaches are found, but with a great many false ones | 29 of 32 found, with 2,699 extra notes in the 16 runs that have a truth sheet. Wrists usable 49 % with the wider crop | Wrists work from about 64 px person height (earlier study). In the sweep below, people 90 px tall still had 86 % usable wrists at 182 lines |
| Pickup of an unknown item (a shelf change next to a person) | Partly, for items of about 16-24 px or more. The person is often wrong | 10 of 17 found by time; 293 extra | In the sweep, pickups halve between 304 and 238 lines (8 to 4) |
| Pickup of a known product (the detector names the item) | No | Products are 5-20 px. No product was ever followed on these clips | Needs 720p, or items of several tens of pixels |
| Hiding an item | No | 2 of 19 found, 72 extra, and none raised an alert. Hiding needs clear hands on a bending body | Needs 720p and a side view, or a learned action model |
| Checkout (standing at the till) | The rule works, but payment cannot be seen | 38 checkout notes (004 and 017). There is no truth to score them | - |
| Exit alert (leaving with a picked-up item) | Yes, when the feet are visible in a marked exit | All 41 alerts are of this kind. 9 were on the right person | - |
| Small items | No, below about one shelf cell (16-24 px) | 010 (6x10 px item) missed; 015 (a phone) found only because more around it changed | Items of 16-24 px and more |

**Picture-size sweep (one clip, no theft in it).** The 720x404 aisle clip was shrunk to four sizes and
run with the same settings.

| size | picture | people followed per frame | typical person height | usable wrists (score 0.3 or more) | reach notes | unknown pickups | unclaimed shelf changes | false alerts |
|---|---|---|---|---|---|---|---|---|
| 100 % | 720x404 | 3.53 | 201 px | 86 % | 36 | 9 | 4 | 0 |
| 75 % | 540x304 | 3.56 | 150 px | 85 % | 33 | 8 | 2 | 1 |
| 59 % | 424x238 | 3.56 | 118 px | 86 % | 35 | 4 | 0 | 0 |
| 45 % | 324x182 | 3.50 | 90 px | 86 % | 31 | 3 | 0 | 1 |

What this shows:

- **This is one clip, with no theft in it.** Re-saving the full-size video alone changed reach notes from
  31 to 36, so differences of a few notes mean nothing.
- **People and hands survive the shrinking.** In this bright side view people stay 90 px tall or more,
  and their wrists stay usable down to 182 lines.
- **Item pickups are what is lost first.** The pickup count halves between 304 and 238 lines, because
  the cups and plates fall below the shelf-change grid.
- **The camera view matters more than the line count.** On the 320x240 shoplifting clips only 35-49 % of
  wrists are usable. There the limit is the camera (top-down angle, crowds, dark and blurry images) and
  people under about 64 px, not the number of lines alone.
- The false alert at 304 and 182 lines is a small figure at the end of the aisle, the same one as in the
  "before" run of the original clip.

## What the truth is worth

- **Who made it.** The truth sheets ("what really happened", with times) were made by the AI assistant
  that built this system, by watching still-frame sheets of each clip. It was one reading per clip, at
  about 1 second accuracy (1-2 s for 014). No person has checked them. The alert checks by eye were also
  done by the assistant.
- **16 thefts:**
  - **Clear:** 008, 009, 015 and 016. In 010 and 017 the take is clear too.
  - **Uncertain:**
    - 012: the take cannot be seen at all.
    - 007: probably something went into the bag, and she never leaves.
    - 001: where the item came from is not clear.
    - 003: the take is hidden.
    - 005_a: the take is out of view.
    - 006_b: a hand-over; the take is hidden.
    - 014: the three takes are seen, but the hiding happens below the picture edge. There may be a
      fourth theft that was left out.
  - 013 is one row for a whole group.
- **What these numbers do NOT prove:**
  - **They say nothing yet about your shop or your cameras.** These are public clips from other shops.
  - **They are chosen because a theft happens in them.** They do not tell how many false alerts a normal
    day in your shop would give.
  - **The amounts are small.** 16 thefts and 83 minutes give no reliable percentages: one clip changes a
    row.
  - **Results move a little between model builds.** With the faster TensorRT detector, 016 got a second
    alert on its thief, which the earlier test with the standard model did not have.

## What to send next

1. **30-60 minutes from each of your own cameras on a normal day,** at the camera's best resolution.
   This is to count false alerts.
2. **Any recorded theft from your shop, with the time,** so we can check it was caught.
3. **One still picture per camera at full resolution,** to draw the shelf, door and till areas.
4. **If you can, set the cameras to 720p or more.** Point one camera at the valuable shelves, so hands
   and items are larger, and one at the door, so people's feet are visible as they leave.

## How to repeat the run

From the `cv-theft-detection-backend` folder:

    ./venv/Scripts/python.exe scripts/batch_offline.py --media ../test-media --configs configs/samples --out data/batch/final --profile configs/profiles/tensorrt.yaml

- The profile file switches on the fast setup (TensorRT and the batched detector model). It has the
  same content as the profile these runs used.
- For the "before" setting, copy the profile, add the line `pose: {low_res_h: 0}` and use
  `--out data/batch/before`.
- Running the same command again continues where it stopped. New videos need a config with zones in
  `configs/samples/` first (see the README there).
