# What a single reference bit buys

These are results of a retrospective CT experiment on **EduceLab-Scrolls** and **Vesuvius Challenge** fiber-skeletons data. See [full attribution](../DATA.md), [the analysis plan](../PLAN.md), [method](METHOD.md) and [aggregate JSON](../results.json).

## Main result

On 5,638 spans in three larger Scroll 5 blocks, a 20% review budget allowed 1,127 simulated answers. Sorting by predicted effect removed **0.596 voxels of mean span error per answer**, compared with 0.342 in expectation for a uniform subset. The difference was positive on all three blocks. In the total over all spans, the difference between these two strategies was **0.051 voxels**. A simpler ranking by candidate separation performed slightly better on the pooled sample.

![Error reduction per simulated answer by block and ranking rule](../figures/budget.svg)

The answers come from a hidden manual trace. The simulation grants one bit of extra information. No people were timed, and the experiment cannot measure the chance that a human can reliably tell which side is correct.

## Samples and units

The official Dataset001 collection supplied eight 256³ blocks and three 512³ blocks. Two small Scroll 5 blocks guided design. Six other small blocks were examined with the algorithm fixed. These results informed the 20% budget before processing the three larger blocks. The plan is a working record without prospective registration. All eleven blocks completed. No network was trained or fitted.

Split the undirected skeleton graph at branches. Ignore isolated nodes and all-degree-two cycles without endpoints. Keep runs of nodes at least six voxels inside the crop. For each start, choose the end giving the closest chord to 96 voxels within 76.8–115.2 voxels and at least four interior vertices. Advance to that endpoint, so adjacent spans can share an anchor but no annotation edge. If no endpoint qualifies, advance the starting index by one. This uses the reference to define the sampling population. Interpolation gets only the anchors and CT.

For each withheld vertex, compute the shortest Euclidean distance to any point on the proposed 3D polyline, including segment interiors. Average over interior vertices, then average equally over spans. Blank stretches between annotated vertices receive no direct penalty. Distances are one-sided. They do not rule out detours. A tree is a block-local annotation ID. Spans from one track, nearby crops and samples in one scroll are correlated. Counts are descriptive, with no independence-based confidence intervals.

### Full review of every span

Each column after Automatic uses one simulated answer. Midpoint optimizes the question orientation and threshold at the central station. Adaptive also chooses the station. Half applies half the adaptive displacement. Lower means are better.

| Set | Spans | Trees | Vertices | Line | Flow | Automatic | Midpoint | Adaptive | Half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 167 | 97 | 1,559 | 5.792 | 2.666 | 2.428 | 2.090 | 2.118 | 2.190 |
| Six small | 958 | 529 | 9,966 | 5.225 | 2.613 | 2.458 | 2.186 | 2.188 | 2.238 |
| s5-06494 | 1,666 | 404 | 11,435 | 5.636 | 2.742 | 2.500 | 2.210 | 2.199 | 2.259 |
| s5-06994 | 2,291 | 562 | 14,047 | 5.343 | 3.217 | 2.935 | 2.578 | 2.564 | 2.664 |
| s5-07994 | 1,681 | 441 | 9,338 | 5.349 | 3.015 | 2.782 | 2.434 | 2.438 | 2.525 |
| Three large | 5,638 | 1,407 | 34,820 | 5.431 | 3.016 | 2.761 | 2.426 | 2.419 | 2.502 |

The automatic proposal reduced the large-block mean by 8.5% relative to the matched flow baseline. Full adaptive answers added a 12.4% reduction relative to automatic. The adaptive and midpoint means differ by only 0.007 voxels. Midpoint did slightly better on the six small blocks. There is little evidence here for a substantial advantage from moving the question away from center.

### Per-block detail

The last three columns show error reduction per simulated answer at the same within-block 20% budget. Higher values in those columns mean more improvement. The small-block summary uses 191 answers in total. A single pooled ranking would spend a different number and change the block mix.

| Block | Spans | Flow | Automatic | Adaptive | Answers | Uniform | Effect | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s1-00497a | 135 | 2.948 | 2.679 | 2.379 | 27 | 0.300 | 0.323 | 0.495 |
| s1-00497b | 182 | 2.418 | 2.243 | 1.989 | 36 | 0.254 | 0.389 | 0.539 |
| s1-00997 | 164 | 2.351 | 2.350 | 2.083 | 33 | 0.267 | 0.560 | 0.431 |
| s1-08997 | 170 | 2.483 | 2.404 | 2.174 | 34 | 0.230 | 0.532 | 0.535 |
| s1-10997 | 125 | 2.287 | 2.134 | 1.886 | 25 | 0.248 | 0.524 | 0.604 |
| s5-14997 | 182 | 3.141 | 2.879 | 2.562 | 36 | 0.317 | 0.473 | 0.587 |
| s5-06494 | 1,666 | 2.742 | 2.500 | 2.199 | 333 | 0.300 | 0.515 | 0.602 |
| s5-06994 | 2,291 | 3.217 | 2.935 | 2.564 | 458 | 0.371 | 0.646 | 0.687 |
| s5-07994 | 1,681 | 3.015 | 2.782 | 2.438 | 336 | 0.344 | 0.609 | 0.578 |

## The 20% budget

Each block receives `round(0.2 * n)` answers, with Python rounding and stable order on ties. Rank spans before revealing the side. Keep the automatic estimate elsewhere. The uniform row is the exact expectation for a subset of the same size in each block. Its fractional counts represent expectations. Flip columns use a 20% independent probability of returning the opposite bit, averaging losses after inference.

| Rank on three large blocks | Gain per answer | Overall mean | Overall mean at 20% flips | Half at 20% flips | Spans over 4 voxels | Worsened |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0.342 | 2.693 | 2.741 | 2.735 | 693.2 | 346.0 |
| Chord length | 0.360 | 2.689 | 2.740 | 2.733 | 689 | 353 |
| Predicted effect | 0.596 | 2.642 | 2.728 | 2.716 | 612 | 350 |
| Mean transverse variance | 0.623 | 2.636 | 2.723 | 2.714 | 614 | 332 |
| A/B separation | 0.629 | 2.635 | 2.724 | 2.716 | 601 | 303 |

Predicted effect was the primary comparison. Omitting each block in turn left advantages of 0.271, 0.240, 0.250 voxels per answer over uniform selection, in ascending block order. A/B separation and transverse variance are useful secondary comparisons. The viewer offers separation as `--rank gap`. That ordering won in two of the three larger blocks. The other block favored predicted effect over separation.

### Sensitivity to review fraction

| Fraction | Answers | Uniform | Effect | Variance | Separation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% | 282 | 0.342 | 1.156 | 1.132 | 1.194 |
| 10% | 564 | 0.342 | 0.821 | 0.845 | 0.834 |
| 20% | 1,127 | 0.342 | 0.596 | 0.623 | 0.629 |
| 50% | 2,819 | 0.342 | 0.438 | 0.439 | 0.440 |
| 100% | 5,638 | 0.342 | 0.342 | 0.342 | 0.342 |

All values show reduction per answer. Spending all questions removes the ranking difference. The changes at small budgets are descriptive and sensitive to the hardest few cases.

## Harm and uncertainty

On the 5,638 larger spans, **768** reference crossings lie within half a voxel of the decision line. The median margin is 1.904 voxels. The median A/B separation is 4.686 voxels. An error can occur even with a side that matches the reference.

| Method | Median | 90th percentile | Equal-tree mean | Improved | Worsened | Worsened by >1 | Mean >4 | Peak >5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flow | 2.729 | 4.731 | 2.993 | 2,085 | 3,553 | 801 | 1,048 | 2,302 |
| Automatic | 2.455 | 4.372 | 2.752 | — | — | — | 771 | 1,917 |
| Adaptive | 2.158 | 3.683 | 2.423 | 3,907 | 1,731 | 56 | 382 | 1,333 |
| Half | 2.236 | 3.910 | 2.501 | 4,477 | 1,161 | 1 | 507 | 1,505 |
| Midpoint | 2.172 | 3.680 | 2.428 | 3,883 | 1,755 | 63 | 406 | 1,362 |

Improvements and harms are relative to automatic. Peak is the largest individual hidden-vertex error in a span. With truthful bits, half strength reduced the count of substantial harms from 56 to 1 but gave up part of the mean improvement.

**Remove nearby scoring points.** The reference side is derived from neighboring hidden vertices. As a sensitivity check, exclude both vertices bracketing each of the adaptive and midpoint crossings, taking the union of the two exclusions. This leaves 20,488 vertices across 5,635 spans. The respective means are 2.704 (flow), 2.499 (automatic), 2.351 (adaptive) and 2.344 (midpoint). Correlation with the remaining reference trace is still expected.

![Expected mean errors for full and half updates at four independent error rates](../figures/noise.svg)

At a 20% answer flip rate the full update scores 2.661 and half 2.631. At 30%, full updates increase mean error over automatic. Real mistakes may concentrate on difficult or ambiguous spans. A global, independent flip rate does not reproduce this behavior.

## Reproduce from a clean checkout

Use the [setup instructions](WORKFLOW.md) and check the [download terms](../DATA.md). Run from the project root. The complete source data occupy roughly 550 MiB. Allow additional disk space for CSV files and local reviews. The larger blocks took approximately 40 minutes total in the reference run on one CPU worker. Time depends on your system.

```sh
python fetch_fibers.py s5-03997 s5-07997 s5-14997 s1-00497a s1-00497b s1-00997 s1-08997 s1-10997 s5-06494 s5-06994 s5-07994
python study.py --blocks s5-03997 s5-07997 --out runs/pilot
python study.py --out runs/small
python study.py --blocks s5-06494 s5-06994 s5-07994 --out runs/large
python aggregate.py --pilot runs/pilot --small runs/small --large runs/large --out regenerated.json
python plot.py --results regenerated.json --out regenerated-plots
```

Use fresh paths. Per-span CSV files include local annotation IDs and should stay private. `results.json` includes SHA-256 checksums of the 22 public inputs and six-decimal summaries. Compare the checksums before comparing scores. Floating-point differences across CPUs and libraries can affect ties. To run only the large blocks, omit the small and pilot commands and flags. `--limit 5` on `study.py` is useful for a smoke test. A limited run cannot reproduce campaign statistics.

### Inspect actual CT examples side by side

Run the following after the corresponding full study. Each local HTML file contains three panels of comparisons from the same block. These deliberately sample mixed outcomes. Within the top 20% ranked by predicted effect, select the nearest indices to 10%, 50% and 90% of the observed gain order, with the lowest gain first. The gallery is descriptive. It uses labels to choose examples after evaluation.

```sh
python compare.py s1-00997 --study runs/small --out scroll1.html
python compare.py s5-06494 --study runs/large --out scroll5-a.html
python compare.py s5-06994 --study runs/large --out scroll5-b.html
python compare.py s5-07994 --study runs/large --out scroll5-c.html
```

The gallery shows the same CT section and two displacement profiles for flow, automatic and the reference bit. It checks that the complete run, fingerprints, selected reference indices and recomputed errors agree. For an unselected set, omit `--study` and use `--first 6`. For your own answers, save the review before running `compare.py --score` as shown in the [quick start](../README.md). A reference-side answer may be worse than your saved geometry.
