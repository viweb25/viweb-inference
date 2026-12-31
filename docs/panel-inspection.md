# Panel inspection: accuracy, licences and validation

## How a part is checked

1. The photo is matched to a registered area and aligned with its reference at up to 960 px.
2. The change in light is estimated and removed. For each part it is measured on the
   surroundings, never on the part itself, so a missing or darker part is not corrected into
   looking right. See `vi_inference/illumination.py`.
3. Parts under 48 px at that size are compared again at up to 1920 px, limited by the sharper
   of what the photo and the reference really contain.
4. A part passes only if its pattern, brightness and colour all match and no single spot
   differs. Pixels clipped to white count as unknown, not as matching.

The original limits are unchanged: pattern score .80, 12% changed pixels, a 40-level pixel
difference, and .42 with 24% for `FAIL`. The colour, brightness, single-spot and overexposure
checks are additional and can only turn a `PASS` into a `REVIEW`.

Three things are measured differently, with the same limits. Pixel differences and the
"poor alignment or lighting" check use the light-corrected photo. The focus check allows for
the lower contrast of a dim photo. The 14 px minimum applies at the higher resolution, so some
parts that were always "too small" are now checked.

A part needs 14 px on its shorter side in the comparison. An area cropped from the overview
has few pixels, so add a close-up photo for areas with small parts.

## Simulated results

Good parts that passed. The held-out columns use a mirrored panel with other part positions
and sizes, which were not used to tune the limits.

| Parts | Light | Before | After | Before, held out | After, held out |
|---|---|---|---|---|---|
| large parts | same light | 81/81 | 81/81 | 81/81 | 81/81 |
| large parts | tilt 2 deg | 81/81 | 81/81 | 81/81 | 81/81 |
| large parts | 20% brighter | 73/81 | 81/81 | 76/81 | 81/81 |
| large parts | 40% brighter | 4/81 | 46/81 | 4/81 | 44/81 |
| large parts | 25% dimmer | 3/81 | 81/81 | 4/81 | 81/81 |
| large parts | 50% dimmer | 0/81 | 81/81 | 0/81 | 81/81 |
| large parts | gamma 1.5 | 41/81 | 81/81 | 55/81 | 81/81 |
| large parts | soft shadow | 31/81 | 80/81 | 31/81 | 81/81 |
| large parts | hard shadow | 33/81 | 55/81 | 29/81 | 60/81 |
| small parts | same light | 80/81 | 79/81 | 81/81 | 81/81 |
| small parts | tilt 2 deg | 79/81 | 79/81 | 81/81 | 81/81 |
| small parts | 20% brighter | 73/81 | 80/81 | 78/81 | 81/81 |
| small parts | 40% brighter | 10/81 | 60/81 | 5/81 | 46/81 |
| small parts | 25% dimmer | 20/81 | 80/81 | 11/81 | 81/81 |
| small parts | 50% dimmer | 2/81 | 79/81 | 0/81 | 80/81 |
| small parts | gamma 1.5 | 46/81 | 80/81 | 53/81 | 81/81 |
| small parts | soft shadow | 45/81 | 81/81 | 34/81 | 81/81 |
| small parts | hard shadow | 46/81 | 70/81 | 38/81 | 67/81 |
| tiny parts, close-up | same light | 54/54 | 54/54 | 54/54 | 53/54 |
| tiny parts, close-up | tilt 2 deg | 54/54 | 54/54 | 53/54 | 52/54 |
| tiny parts, close-up | 20% brighter | 50/54 | 54/54 | 49/54 | 53/54 |
| tiny parts, close-up | 40% brighter | 5/54 | 39/54 | 1/54 | 33/54 |
| tiny parts, close-up | 25% dimmer | 9/54 | 54/54 | 2/54 | 54/54 |
| tiny parts, close-up | 50% dimmer | 0/54 | 54/54 | 0/54 | 49/54 |
| tiny parts, close-up | gamma 1.5 | 35/54 | 54/54 | 27/54 | 54/54 |
| tiny parts, close-up | soft shadow | 23/54 | 53/54 | 18/54 | 46/54 |
| tiny parts, close-up | hard shadow | 29/54 | 52/54 | 26/54 | 41/54 |
| very tiny, close-up | same light | 0/54 | 48/54 | 0/54 | 51/54 |
| very tiny, close-up | tilt 2 deg | 0/54 | 48/54 | 0/54 | 50/54 |
| very tiny, close-up | 20% brighter | 0/54 | 47/54 | 0/54 | 51/54 |
| very tiny, close-up | 40% brighter | 0/54 | 25/54 | 0/54 | 36/54 |
| very tiny, close-up | 25% dimmer | 0/54 | 48/54 | 0/54 | 51/54 |
| very tiny, close-up | 50% dimmer | 0/54 | 40/54 | 0/54 | 50/54 |
| very tiny, close-up | gamma 1.5 | 0/54 | 48/54 | 0/54 | 50/54 |
| very tiny, close-up | soft shadow | 0/54 | 44/54 | 0/54 | 46/54 |
| very tiny, close-up | hard shadow | 0/54 | 41/54 | 0/54 | 45/54 |

"Very tiny" parts are about 18 px in the photo. The previous engine sent all of them to
`REVIEW`.

Faulty parts that passed, over all sizes and light conditions:

| Fault | Before | After | Before, held out | After, held out |
|---|---|---|---|---|
| Removed | 0 | 0 | 0 | 0 |
| Wrong part | 0 | 0 | 0 | 0 |
| Displaced | 0 | 0 | 0 | 0 |
| Recoloured | 103 | 0 | 73 | 0 |
| Half as bright | 16 | 0 | 4 | 0 |
| 40% of the part gone | 13 | 0 | 14 | 0 |

Median time per photo on a development computer: 96 to 112 ms for nine areas with nine parts
each, and 107 to 233 ms for a close-up with 54 tiny parts. Peak memory of the benchmark
process rose by 2 to 22 MB.

Repeat with `services/inference` on `PYTHONPATH`:

```bash
python services/inference/benchmarks/panel_scan_benchmark.py PANEL_IMAGE [--held-out]
```

About half of the removed and displaced parts get `REVIEW` rather than `FAIL`, as before. An
engineer can resolve a `REVIEW` as passed, so they must look at the evidence photo.

## Known limits

- All results come from one illustration of a panel with simulated light, tilt and faults.
  They show the change between versions. They do not show real accuracy.
- A hard shadow edge across a part, or strong overexposure, still gives `REVIEW`.
- A change that covers a whole area evenly looks like a change in light.
- The comparison sees one view. It cannot check depth, torque, seating, hidden wiring or
  function, and it does not read ratings or part numbers.
- Reflections and shiny covers were not simulated.

## Validation needed before production

Agree the acceptable miss rate with the customer first. Then, for each panel type:

1. Photograph at least 30 correct panels from different units, shifts, operators and phones or
   cameras, in the real lighting of the station.
2. Include every fault that matters, made on real panels: missing, wrong rating, wrong colour,
   displaced, partly seated, damaged and swapped with a neighbour.
3. Have an engineer label every part before seeing the result.
4. Keep the photos used for setup separate from the photos used for measuring.
5. Report, per fault type, faulty parts passed, good parts sent to `REVIEW` and good parts
   failed. With zero misses in 300 independent faulty parts, the true miss rate is below about
   1% at 95% confidence. Fewer samples prove less.
6. Run beside the current manual inspection before relying on the result, and repeat the test
   after a change of camera, lighting, reference photo or software version.

## Model licences

The panel comparison above uses OpenCV and NumPy. It uses no YOLO model. YOLO is used where an
area or project has a trained model, and for suggestions and defect checks.

| Component | Version | Used for | Licence |
|---|---|---|---|
| `ultralytics` package | 8.4.216 | YOLO training and detection, defect features, FastSAM | AGPL-3.0 or Ultralytics Enterprise |
| YOLO11 Nano, `yolo11n.pt` | YOLO11 | Starting weights for training, defect features | AGPL-3.0 or Ultralytics Enterprise |
| `FastSAM-s.pt` | Ultralytics assets v8.3.0 | Part suggestions | Obtained from Ultralytics. Confirm the terms with them |
| RT-DETR R18, `PekingU/rtdetr_r18vd` | pinned revision | Alternative detector | Marked Apache-2.0 |
| OWLv2 base, `google/owlv2-base-patch16-ensemble` | pinned revision | Part naming | Marked Apache-2.0 |

Ultralytics states that commercial, SaaS, internal and embedded use needs either publishing the
whole project under AGPL-3.0 or buying an Enterprise License. It says models trained with its
software are covered too, including models trained from scratch on your own photos. See
<https://www.ultralytics.com/license> and
<https://www.ultralytics.com/blog/yolo-training-data-dataset-license>.

This is the vendor's position and not legal advice. Before selling the product:

- Ask a lawyer whether offering it as a service triggers the AGPL source obligation.
- Request an Enterprise quote that names SaaS use, on-site installation, customer-trained
  weights and FastSAM.
- Decide between buying the licence, publishing the source, or removing the Ultralytics parts.
  Removing them affects YOLO training, existing YOLO models, defect checks and suggestions.

No model or dependency was changed.
