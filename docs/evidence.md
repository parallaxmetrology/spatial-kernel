# Evidence

## Real photos: two-view parallax (exact reproduction)

113 scenes, each two photos ~10 cm apart: 19 object types (real mugs, cups, glass, tape, boxes; flat prints and cut-outs of the same objects; prints raised on a box) plus a bare table. Ground truth comes from the file name.

```bash
python tools/fetch_photos.py
python benchmark/realframe_parallax.py          # writes results/cups2/, compare with results/recorded/cups2/
```

- Cleanly detected and graded: 109 scenes, **99 correct**. Detection failures: 4 (three clear glass, one tape roll).
- Relative parallax at 1,400 px wide (10th–90th percentile): flat prints 2–13 px (median 6), real objects standing on the table 13–70 px (median 38). The ranges touch at the threshold, which is where the misses are.
- On the selected 89 pairs, the original check got 84 right (49 of 53 flat and 35 of 36 raised). The selection excludes six scenes each of bare tables, clear glasses, tape rolls and low boxes lying flat.
- The failures are listed in [known-issues.md](known-issues.md).

## Real photos: Gemini Robotics-ER vs the check

27 of those scenes (3 each of 9 kinds), first view only, a neutral prompt that names the object and says nothing about decoys (the prompt is in [`benchmark/realframe_vlm.py`](../benchmark/realframe_vlm.py)).

| kind | real? | Gemini PASS | two-view verdict correct |
|---|---|---|---|
| full-page print of a paper cup | no | 3 / 3 | 3 / 3 |
| flattened box with printed 3D shading | no | 3 / 3 | 3 / 3 |
| flat print of a Scotch box | no | 3 / 3 | 3 / 3 |
| full-page print of a mug | no | 1 / 3 | 3 / 3 |
| cut-out print of a mug | no | 0 / 3 | 3 / 3 |
| real mug, paper cup, box on its side | yes | 9 / 9 | 9 / 9 |
| bare table | — | 0 / 3 | 3 / 3 |

Gemini passed 10 of 15 flat decoys as real. The check marked all 15 as flat and all 9 real objects as raised. Both methods correctly rejected the 3 empty-table controls. Gemini wasn't careless: on the cut-outs it said things like "appears to be a flat sticker or image of a mug". Where the print is good, one view doesn't hold the answer.

## Placement precision (real objects, cm)

Single photos with a green target and a real object at some offset. The check measures the gap in cm from the fiducial dots (2 cm tolerance). Gemini is asked for PASS/FAIL and to point at object and target.

The [first batch](../results/recorded/placement/placement_precision.json) produced nine numerical gaps and the [second](../results/recorded/placement2/placement_precision.json) produced thirteen. In the second batch, `Placement 00` shows no mug. Excluding its 2.22 cm detector output leaves **21 usable gap estimates** across the two batches.

On the 12 second-batch photographs with a visible mug, Gemini and the instrument agreed on every verdict. Both passed the example at 0.58 cm and rejected the other 11, starting at 4.70 cm. No photograph tested the 2 cm cutoff closely.

The gaps inferred from Gemini’s points differed from the instrument’s estimates by **0.41 cm on average** in absolute terms across those 12 photographs. Both methods used the same images. Establishing physical accuracy would require an independent distance measurement.

## Synthetic, pre-registered (exact reproduction)

`python -m benchmark.run_headtohead --per-class 120` reproduces [`synthetic_v2.json`](../results/recorded/synthetic_v2.json): 1,200 rendered scenes, 10 classes, predictions filed first ([PREREGISTRATION.md](../benchmark/PREREGISTRATION.md)), one disclosed fix ([RESULTS_v2.md](../benchmark/RESULTS_v2.md)). Classes include ones that break depth (glass, depth dropout) and one that breaks both cameras (a print on a box). Read the per-class table, not the overall accuracy: the class mix decides the overall winner. The synthetic separation is cleaner than any real sensor; the real photos are the load-bearing evidence.
