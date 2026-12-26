# Papyrus Choice

**Two endpoints, one question.** A CPU tool for reviewing short papyrus fiber traces in a CT volume. Compare two plausible continuations, choose a side of one cross-section and save a new 3D proposal. You can keep the automatic estimate or leave a span unresolved.

[Try the synthetic fork in your browser](https://papyrus-choice.wanderinginn16.chatgpt.site/) · [Local workflow](docs/WORKFLOW.md) · [Real-data results](docs/RESULTS.md) · [How it works](docs/METHOD.md)

<table>
<tr>
<td width="34%"><img src="figures/auto-cross.png" alt="A tilted dashed boundary separates two choices in a synthetic transverse section"></td>
<td width="66%"><img src="figures/halfA-u.png" alt="Candidate paths approach a fork from fixed endpoints. The lime curve moves halfway toward A."></td>
</tr>
<tr><td>Which side contains the strand?</td><td>Both ends stay fixed. The lime trace uses a half update toward A.</td></tr>
</table>

The pictures and [downloadable demo](public-demo.html) are synthetic. Press **A** or **B**, compare **Half** with **Full**, then save VC3D JSON or XYZ CSV. Try **X** when neither path looks safe. Open a downloaded copy of the HTML to work offline. It has no remote scripts, analytics or login.

## Why ask this question?

A fiber may help connect nearby regions of a rolled papyrus sheet. A single mean path can run between two plausible ridges. Papyrus Choice scores candidate questions by how much their answers could move the whole trace. It propagates a chosen side back toward both anchors.

- Read local TIFF stacks or Zarr v2 base arrays. Supply an XYZ pair, a CSV of pairs or consecutive VC3D controls.
- Inspect a transverse plane and two longitudinal views. Rank difficult spans first. Resume a batch from a matching decisions file.
- Export individual proposals or join contiguous reviewed spans in control order. Deferred spans break the chain. Original files stay intact.

## Try it with a real scroll

Use Python 3.10 or 3.11 from the repository root in a fresh virtual environment. For Windows activation and optional Zarr support, see the [setup instructions](docs/WORKFLOW.md).

```sh
python -m pip install -r requirements.txt
python -m papyrus_choice --example --out practice.html
```

For noncommercial research, first review the [data terms and credits](DATA.md). The next example downloads a Scroll 1 cube and manual skeleton from the official collection. Only the downloader needs network access after installation.

```sh
python fetch_fibers.py s1-00497a
python inspect_block.py s1-00497a --count 8 --rank gap --out blind.html
```

Open `blind.html` locally. The path solver gets the endpoint pair and the CT. Review a few spans and use **Save decisions**. Save the download as `picks.json`. Now reveal the reference and compare your saved geometry with the automatic proposal and the flow baseline.

```sh
python compare.py s1-00497a --score blind.html picks.json --out after.html
python -m papyrus_choice.extract blind.html picks.json --out proposals
```

To see the first three examples side by side immediately, run `python compare.py s1-00497a --out preview.html`. Keep every real-data HTML local. It embeds CT samples, geometry and, in comparison mode, reference labels.

## What the experiment found

Across three 512³ blocks of Scroll 5, 5,638 spans contained 34,820 withheld interior vertices. Mean distance from these vertices to the proposed polylines was **3.016 voxels** for bidirectional blended flow, **2.761** for the automatic estimate and **2.419** with a reference-derived answer for every span. The last condition supplies extra information. Human accuracy and time savings remain unmeasured.

![Error removed per simulated answer at a 20 percent budget. Uniform selection 0.342 voxels, predicted effect 0.596, separation 0.629.](figures/budget.svg)

With 1,127 reference answers, ranking by predicted effect removed **0.596 voxels per answer**, versus 0.342 for uniform selection within each block. A simple alternative, sorting by the distance between the two candidates at the chosen plane, reached **0.629**. Use `--rank gap` to try that ordering.

A centered question performed almost as well as the adaptive one. Even a reference-consistent full answer worsened 1,731 individual spans. The viewer starts at half strength and lets you defer. These measurements cannot establish strand identity, successful sheet reconstruction or recovered text.

[Reproduce the comparisons](docs/RESULTS.md) · [Local analysis plan](PLAN.md) · [Aggregate statistics](results.json) · [Data attribution](DATA.md)

## Scope and reuse

This independent experiment addresses [fibers as connectivity clues](https://scrollprize.org/2026_open_problems#fibers-as-connectivity-clues) using Vesuvius Challenge data and EduceLab-Scrolls. It builds on ideas in the community's two-anchor tracing work. [Related projects and limitations](docs/METHOD.md#related-work) explain the comparison boundary.

Code and the synthetic example are released under the [MIT license](LICENSE). See [DATA.md](DATA.md) for research results and third-party terms. AI was used throughout development, implementation, testing, analysis and writing. The measurements come from executed code. No human feedback is represented as experimental evidence.
