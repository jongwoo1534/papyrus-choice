# Evaluation plan

This is a local analysis plan, not a prospective trial registration. The algorithm
and generator in study.py were fixed on two 256³ development blocks (Scroll 5,
Z=3997 and 7997). Six additional 256³ blocks tested the two-anchor mean, a
one-bit simulated review, a mid-plane question and incorrect answers. After
examining these results we chose a fixed 20% review budget for a further
comparison on **all three available 512³ blocks** of Scroll 5 (Z=6494,6994,7994).
The data belong to two scrolls. Crops, tracks and nearby spans are correlated.
This is not validation on a new imaging facility, dataset or new scroll.

## Main comparison for the three larger blocks

Use the same frozen settings and all eligible spans from each block.
The span metric is mean voxel distance from hidden manual vertices to the
nearest point of the output polyline. A span is one unit, each unit weighted
equally. For each block separately, allow exactly round(0.20 × span count)
truthful binary answers. Use Python rounding. Resolve ties by extraction order.
Compare the total decrease in error divided by number of reviews when ranking
spans by predicted reduction vs the exact expectation for a uniform random
subset of the same size within that block. Report the corresponding mean over
**all spans**, reviewing no other cases. Report each block and the pooled result.

Secondary comparisons include selecting by mean transverse variance, using
the midpoint for the same ranked spans, using only half of each proposed
update, and flipping the simulated answer independently with probability
0.20 (exact expectation). Also publish automatic interpolation, full review,
counts of harmful changes, leave-one-crop-out estimates and a guard analysis
removing the reference nodes immediately bracketing either question from the
scoring set. No answer, score or exclusion will be inferred from training
a model on these data. A binary answer depends on the hidden annotation.
A lower loss with an ideal answer says nothing about human reading accuracy,
time saved, neighboring strand identity or ink recovery.

Retain all crops even if the comparisons disagree. Log processing failures
and investigate them rather than silently dropping difficult examples.
