# From two clicks to a binary question

This is an independent implementation for short spans in papyrus CT. The inference code in [model.py](../papyrus_choice/model.py) sees intensity data and two endpoints. It learns no parameters from labels. The study code keeps reference interiors separate until scoring.

## A local coordinate system

Let the endpoints be $a,b$ in array-index units. Form an orthonormal frame with first axis $e=(b-a)/\|b-a\|$. Use the coordinate axis least aligned to $e$ to construct the second basis vector by projection. The third is their cross product. Place $T$ equally spaced stations on the chord, including the endpoints, targeting a step of 2.4 voxels.

At each station, sample a 45 × 45 plane by trilinear interpolation. The latent state $x_t$ is a 2D offset in that plane. Center states at the two endpoints are fixed. Outside-volume pixels receive zero observation weight. Flow uses standardized, clipped intensities. The display uses a separate intensity window. Intensities at the border are extended for interpolation, so traces very close to the crop edge merit extra care.

## A distribution over paths

Between each pair of planes, estimate dense Farnebäck flow in both directions. The default window spans 11 pixels. Let $A$ gather samples from the next plane at forward-displaced locations and $B$ do the reverse. Each sparse row has four bilinear weights. Let $G$ be a symmetric 5 × 5 Gaussian blur with zero boundary conditions and standard deviation 0.66.

Forward transport of a mass column uses $K=(G A^\mathsf{T}+B G)/2$. The reverse pass uses its exact transpose. This construction gives a symmetric accounting of the two flow directions. It need not conserve mass at the boundary. The path weight combines pairwise transport weights with a weak positive contrast preference. The preference uses a clipped core-minus-surround response in the standardized stack and an exponential with strength 0.17.

Sum-product messages from both ends give a marginal for each plane after dividing out the observation included twice. The automatic path is the pointwise posterior mean in 3D. This is a model choice. Averaging can put a trace between two fibers.

## Scoring a yes/no question

A question specifies a station, an orientation and a threshold on the projected transverse offset. Ask whether the intended fiber lies on side A of the line. The complementary side is B. A simple variance at the chosen pixel ignores how far that answer can propagate.

Let $Z$ concatenate the path's coefficients in three low-frequency sine modes, for both transverse axes. Mode $j$ at station $t$ uses $\sqrt{2/(T-1)}\sin(\pi jt/(T-1))$, indexed from $t=0$. For an event $A$ of model probability $p$, let $m_A$ and $m_B$ be the side-conditional means of $Z$. The score is

$$
S(A)=\frac{p(1-p)}{T-1}\lVert m_A-m_B\rVert_2^2.
$$

By total variance this is the expected reduction in squared error of the **projected coefficients** under the model, scaled by the interval count. It is a proxy for useful review. The reported study outcome instead uses actual point-to-polyline distances in voxels. A numerical score of 2 does not predict a two-voxel improvement.

For each message, propagate a mass channel and six weighted first-moment channels. At a station combine forward and backward partial sums, subtract the repeated contribution at that station, then center the results. For an event, the sum of the centered first moments is $p(1-p)(m_A-m_B)$. Bin pixel projections at half-voxel resolution and prefix-sum along each of eight orientations. This evaluates all thresholds without rerunning inference for every split.

Discard events with less than 15.5% model mass on either side. Search between 18% and 82% of chord length. At the winning plane recompute the exact conditional mean path for side A with a masked pass in both directions. Recover side B by the law of total expectation. Only the ranking objective uses the truncated modes. Both candidate paths use all states. If either option lacks support, return a diagnostic.

`--rank impact` orders spans by their best score. `--rank gap` keeps the selected question but sorts spans by separation of its two conditional means at that plane. The half update mixes the chosen candidate and the automatic path equally.

## What the comparisons measure

- **Line** connects the same endpoints directly.
- **Flow** integrates identical flow fields from both endpoints with bilinear sampling, blending the two traces by distance along the chord.
- **Automatic** uses endpoint-conditioned transport and local image evidence.
- **Midpoint** uses the same cut search at station `T // 2`. It also consumes one reference bit.
- **Question** selects the plane and cut together, then consumes one reference bit.

The reference bit uses the first forward crossing of the question plane by the manual polyline. Linear interpolation of that crossing supplies its side. The exact transverse location never enters the solver. An exact tie goes to B. Choosing the first crossing may be misleading for folds with repeated crossings. The hard side decision also makes labels near the boundary fragile. See [results](RESULTS.md) for label margins and a sensitivity analysis excluding nearby reference points.

## Related work

[The Vesuvius Challenge open problem](https://scrollprize.org/2026_open_problems#fibers-as-connectivity-clues) motivates tracing fibers as potential evidence of connectivity. The community's [Two-click Papyrus Fibers](https://github.com/singmereal-hub/two-click-papyrus-fibers) discusses two-anchor tracing and a bidirectional optical-flow comparator. [CT Fiber Trace](https://github.com/SYHDSGwater/ct-fiber-trace) studies endpoint choice, tracing, review and additional clicks. Those projects use different splits and procedures. No claim of superiority over either trained system is made.

The focus here is a small intervention between automatic tracing and asking for a precise extra point. A reviewer may be able to identify a side even when the exact center is unclear. That hypothesis needs a real user study. Neither the ranking nor the geometry is calibrated evidence that two points belong to the same sheet.

## Failure modes

These local paths progress along a chord and stay within a bounded tube. Strong curvature, strand crossings, flat texture, damaged layers, wrong anchors and uneven voxel spacing can all defeat the model. Flow can lock onto a neighboring layer. Posterior means can cut corners. Visual similarity at a single plane cannot rule out a jump elsewhere. A longer-range unwrapping pipeline should leave uncertain spans unresolved until an annotator has checked them in context.
