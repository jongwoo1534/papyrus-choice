# Review a fiber locally

## Install

Use an isolated environment at the root of a clean checkout. The scripts work directly in this directory. All runtime imports for the main review path are pinned in `requirements.txt`. Dependencies for optional Zarr v2 input are in `requirements-zarr.txt`. The optional interoperability check also needs a separate copy of the official format reader.

| Shell | Create environment | Activate |
| --- | --- | --- |
| PowerShell | `py -3.10 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| macOS or Linux | `python3.11 -m venv .venv` | `source .venv/bin/activate` |

If local policy blocks PowerShell activation, call `.\.venv\Scripts\python.exe` directly in place of `python`. There is no need to change your machine's policy.

```sh
python -m pip install -r requirements.txt
python -m unittest discover
python -m papyrus_choice --example --out practice.html
```

To include the Zarr test, first run `python -m pip install -r requirements-zarr.txt`. The reference tests ran on Windows with Python 3.10. The viewer uses browser canvas, typed arrays and local file downloads. Use recent desktop Chrome or Edge for the most room.

## Supply your own data

The CLI expects a scalar numeric ZYX volume at base resolution with nearly isotropic voxels. Supply clicks and file coordinates in **XYZ** order. Units are voxel indices, with no automatic transform, spacing correction or multiscale conversion. Work on trusted files. Avoid mixed time, channel or color axes.

**Two clicks.** Use local coordinates inside this array. Replace the sample names and coordinates below with those for your volume. Choose two points on the same visible strand, 8 to 220 voxels apart. The real-data evaluation targeted a 96-voxel chord. Try shorter spans on tight bends.

```sh
python -m papyrus_choice block.tif --from-xyz 70 70 35 --to-xyz 80 79 131 --out one.html
```

**Many independent spans.** Use a UTF-8 CSV with a header exactly like this one. Give each row a unique alphanumeric ID of 1–40 characters. Hyphens and underscores are allowed. Avoid IDs that differ only in case.

```csv
id,x1,y1,z1,x2,y2,z2
first,70,70,35,80,79,131
second,130,150,40,146,154,134
```

```sh
python -m papyrus_choice block.tif --pairs pairs.csv --origin 1200 400 900 --rank gap --out pairs.html
```

`--origin` adds the global XYZ location of the first voxel at export. Here the first point becomes (1270, 470, 935). Keep batch sizes between 1 and 64. The program checks dimensions, distance and bounds. When the numerical path has too little support, retry a shorter or better centered span.

**A control chain.** Use global control positions in a VC3D fiber JSON (v1, v3 or v4). The tool subtracts the origin when reading controls. It ignores the source dense line. `--first` selects a zero-based control index and `--count` caps the number of following pairs. A pair tagged `gap` stops generation. Choose separate runs on either side.

```sh
python -m papyrus_choice volume.zarr/0 --vc3d original.json --first 0 --count 8 --rank impact --out chain.html
```

Pass the local Zarr v2 **array folder** containing `.zarray`. Select the actual base-resolution array. Remote stores, groups and v3 stores are outside this interface. A base array can be much larger than RAM. Each span loads a small box around its chord. Uncompressed TIFF stacks use memory mapping when possible. TIFFs that cannot be mapped are read fully only below a 256 MiB uncompressed limit. Use a local crop for other formats.

## Read the display

1. Find the shaded A and B sides of the dashed line. The continuous trace options are conditional means. The dots mark where the candidates pass through the selected section.
2. Step with **←** and **→** to follow the surrounding texture. Toggle overlays to see the underlying scan. **Q** returns to the question plane. Check the longitudinal views for changes on both transverse axes.
3. Choose **A** or **B** for the side the intended strand crosses at the question plane. The cross-section can be unclear even if the options are far apart. **C** accepts the automatic mean. **X** defers the span and prevents its export.
4. Compare **Half** with **Full**. Half takes the average of the automatic and chosen paths. Full takes the entire conditional proposal. A half update can still lie across the dividing line from the chosen side.
5. Check the entire curve against the CT and adjacent sheets. Neither option can repair a pair of unrelated anchors. Use a fresh pair if in doubt.

The default `--rank impact` orders questions by model-predicted change in a projection of the whole path. `--rank gap` uses the A/B separation in the question plane. These settings change review order only. Neither score estimates the probability that a path is correct.

## Save, resume, export

Use **Save decisions** before closing the browser. **Load decisions** accepts the matching batch. Decisions are stored by span ID and order with a batch identifier. Reordering the inputs or changing the ranking may require a new session. Preserve the original HTML locally.

| Export | Content |
| --- | --- |
| VC3D JSON | Global XYZ geometry, two controls and one proposed dense line, with separate `papyrus_choice` metadata. |
| XYZ CSV | Subvoxel global points in trace order. |
| NML | Rounded integer nodes and sequential edges in a standalone file with nominal unit scale. No server dataset association. |
| Save decisions | Choices, strengths, IDs and a batch identifier. Combine with the original review file for batch extraction. |

For any review, export one new file per A, B or C span, preserving the original inputs.

```sh
python -m papyrus_choice.extract chain.html picks.json --out pieces
```

For reviews made with `--vc3d`, combine adjacent reviewed spans. The optional command checks the input anchors again and orders the output by control index, even if the viewer sorted by priority. A skipped or deferred span always starts a break. It never fills gaps. The filenames give the first and last control index in each run.

```sh
python -m papyrus_choice.chain original.json chain.html picks.json --out runs
```

**Treat outputs as new proposals.** They contain no native optimizer history, original UUID, tags or project state. Never replace the original fiber. Validate the coordinate frame and the proposed geometry in a separate workspace. The official format reader may supply its own default optimization mode for geometry-only files. That value does not describe how this tool computed the path.

## Check the format

The [official VC3D Python reader](https://github.com/ScrollPrize/villa/blob/9c1afbb1b97a3490156f828704aa706fe3f6cb85/vesuvius/src/vc3d_fiber_format/__init__.py) at commit `9c1afbb` accepted 14 individual and joined example files containing 525 line vertices during development. The checks covered endpoint preservation, ordered interior controls, proposal metadata, generation and optional segment provenance. The native desktop application and server-side NML import remain untested.

With that official `vc3d_fiber_format` module available in the Python environment, run `python interop.py` followed by one or more exported JSON filenames. It reads the user-specified files only. The parser itself is not distributed here.

## Keep research material local

Real-data review HTML includes volume samples and global geometry. Scored comparisons also contain manual traces. Use a private folder. Do not upload real HTML to a static site or attach it to an issue. For a bug report, use the provided synthetic example and describe your Python version, command and observed behavior. See [data permissions](../DATA.md).
