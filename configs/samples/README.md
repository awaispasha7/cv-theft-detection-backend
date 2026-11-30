# Sample clips: zones and "what really happened" sheets

One config per clip (or per usable part of a clip) for the videos in `../test-media`:
15 public CCTV clips of shoplifting (`Shoplifting0NN_x264.mp4`, all 320x240 at 30 fps, not the
customer's shop) and 3 small development clips. The 15 clips are videos of the UCF-Crime research
dataset (https://www.crcv.ucf.edu/projects/real-world/): fine for testing, not for training a product
model. 18 thefts in total (sheets checked against UCF-Crime's own theft times on 2026-11-27). Zones are drawn in the clip's own pixels. The
model sections are the same in every config, everything else is at defaults.

Per config `<name>.yaml` there can be two sheets, both made by watching the clip (one person's
reading, about 1 second accuracy):

- `<name>.truth.csv`: `time_s,type,camera,note`: the thief's actions (`reach` is timed when the
  hand LEAVES the shelf; `pick` counts against `pick` and `unknown_product_pick`).
- `<name>.incidents.csv`: `start_s,end_s,thief,note`: one row per theft, from the first reach to
  the thief leaving the view. A file with only the header line means "no theft in this clip":
  every alert there is a false alert.
- `<name>.thief.csv`: `time_s,x,y,incident,member,note`: where the thief is (a point on the chest /
  upper body, in the clip's pixels), `incident` = row number (from 1) in the incidents sheet, `member`
  = which participant (`thief`, `accomplice`, or a name for each group member; optional). Every 1 s
  around each take and over the last 10 s before leaving, every 10 s in between, only while the thief
  is visible; a group theft has one row per member at the same time; `unsure` in `note` when unsure.
  The batch report uses it to check the person in each alert's boxes (`person_boxes`, all boxes of
  the alert's person at the alert frame): an alert is `right` when, at its time, a thief point of a
  theft window it falls in lies inside one of its boxes (grown by 10 %), `wrong_person` when a thief
  point is near in time but outside, `unknown` when no thief point is within 1.5 s (or the alert has
  no box), `false` outside every window. Per member, points at most 3 s apart are interpolated. An
  alert on an accomplice counts as right. A theft whose alerts are all `unknown` is "person not
  checked". Re-score finished runs after editing a sheet: add `--rescore`.

All times are seconds from the start of the replayed part (after the camera's `start_offset_s`).

Zones besides `shelves`, `exits` and `checkouts` (same format, under `cameras[].rois`):

- `staff`: where only staff stand (behind a counter, at the till). A person whose foot point stays in
  one for `behavior.staff_s` (3 s) is staff for the rest of the session (a `staff` event is logged
  then, and the flag follows the person id through re-id links): their pickups and exits are still
  logged (with `staff: true`) but raise no alert. The foot point is the bottom of the person
  box: when a counter hides the staff's legs, their box ends on the counter, so the zone must also
  cover that band (003's zones do not, and catch nobody).
- `ignore`: things that look like a person but are not (mannequins, posters, hanging clothes). Drawn
  for later use; the pipeline does not read it (dropping person boxes there gave no gain on the
  tuning clips: `.superpowers/sdd/ACCURACY/i1-report.md`).

## Run everything

    python scripts/batch_offline.py --media ../test-media --configs configs/samples --out data/batch/run1

It runs one clip at a time on the GPU, without Docker or an RTSP server, and writes
`data/batch/run1/REPORT.md` (scores, alerts, links to the evidence pictures and clips). Running
the same command again continues where it stopped. One clip: add `--only "Shoplifting016"`.
Faster (TensorRT, about 2.5 times real time): add `--profile configs/profiles/tensorrt.yaml`.
Results of the full run of 2026-11-26: `docs/LOW_RES_RESULTS.md`.

## The clips

| Config | Part of the file | What happens | How sure the sheet is |
|---|---|---|---|
| Shoplifting001 | all (145 s) | A man pushes a flat item under his T-shirt (61 s) and leaves (77.5 s) | Where the item came from is not clear |
| Shoplifting003 | all (361 s) | A woman tucks something into her waistband (262-266 s) and leaves | The take is hidden by a fan and a seated girl |
| Shoplifting004 | all (222 s) | A sale at a counter; a man in a white shawl presses against the customer (73-166.5 s) | Likely pickpocketing, not a shelf take; the take is not visible. Listed because UCF-Crime marks a theft there |
| Shoplifting005_a | 10.9-60.1 s | An item is handed over and hidden in a jacket; the man leaves (45.6 s) | The take itself is out of view |
| Shoplifting006_a | 0-22.6 s | Nothing is taken | "No theft" |
| Shoplifting006_b | 22.8-75.7 s | A small box is handed to a man who walks out (36 s) | Hand-off; where it was taken from is hidden |
| Shoplifting007 | all (171 s) | A woman handles fabric at her bag (21-34.5 s) and pushes fabric into her bag (about 150 s) | Both uncertain (the first is from UCF-Crime's marks); the clip ends before she leaves |
| Shoplifting008 | all (298 s) | A man takes a phone off a desk (172.5 s) and leaves by the door | Clear |
| Shoplifting009 | all (173 s) | A man lifts a phone box from the counter (146-148.5 s) and leaves (169.5 s) | Clear |
| Shoplifting010 | all (91 s) | A girl takes an item into her backpack (25 s, likely again at 60.5 s) and leaves twice | The second take is from UCF-Crime's marks, not clearly visible |
| Shoplifting012 | all (781 s) | A woman is shown sarees; one may go into her lap (266-283 s) | Uncertain: the take cannot be seen at this size |
| Shoplifting013 | all (67 s) | A group sweeps clothes into bags | Only the clearly visible takes are listed |
| Shoplifting014 | all (37 min) | One woman takes a garment three times (36, 1075, 1524 s) | Hiding happens out of view at the bottom edge |
| Shoplifting015 | all (75 s) | A man takes a small item off a counter (70.8 s), pockets it, leaves | Clear |
| Shoplifting016 | all (49 s) | A woman takes a boxed laptop (21 s), hides it, leaves (35.5 s) | Clear |
| Shoplifting017 | all (15 s) | A man reaches over a counter (13.3 s) | The clip ends before he leaves |
| bottle-detection, store-aisle-detection, people-detection | all | Development clips, no theft | "No theft" |

Unused parts: Shoplifting005 0-10.9 s and 60.2-65.6 s (another camera, too short);
Shoplifting006 75.8-105 s (slow-motion repeats).
