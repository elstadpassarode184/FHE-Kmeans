# FHE-Kmeans

**Centroid State Layout and Cross-Block Execution for Gaussian-Weighted Clustering under CKKS**

This repository contains the reproducibility materials for the paper. It includes the observations used in the formal evaluation, exact plaintext reference results, data underlying the figures and tables, and source code for the five studied application builds. Historical automatic path selection measurements used in the supplement are in [historical/](historical/).

## Reproduce the reported summaries

Run from the repository root with Python 3.10 or later. To verify the delivered files on Linux, run `sha256sum -c SHA256SUMS.txt` from this directory. The first command uses only the standard library.

```sh
python scripts/recompute.py --output reproduced_totals.json
python -m pip install reportlab==4.4.9 pdfplumber==0.11.9 pypdf==6.21.4
python plots/schematics/draw_figures.py
python plots/draw_backend.py
python plots/draw_normalization.py
python scripts/export_layouts.py figures --class-file /path/to/manuscript/elsarticle.cls
```

The expected totals are 83 encrypted runs, 47 comparisons and 72 plaintext references. In 80 runs all assignments agreed with the exact reference. The total was 70,219 of 70,222 sample–run assignments. The verifier checks individual metric files, assignment vectors within each pair, maximum centroid differences, configuration means and sample standard deviations, Table 17, both timing figures, and the four break-even counts in Table S4. Figure 5 uses ratios of mean times. In Figure 6 the points use individual pairs and the bars use ratios of group means.

Figures 1 and 2 are written beside their drawing script. Figures 5 and 6 are written under `figures/`. Figures 3 and 4 require XeLaTeX with the packages listed at the top of their TeX files. The scripts export the vector figures from the figure and table sources in this repository.

## Records and denominators

| Location | Contents |
| --- | --- |
| `data/formal_runs.csv`, `data/runs/<run_id>/` | Individual observations and launch settings for 18, 48 and 17 accepted runs in the three phases. The index contains sample, feature, cluster and slot counts, initial rows, application and library fingerprints, accuracy, call counts, timing and resource measurements. |
| `data/pairs.csv`, `data/pair_summary.csv` | The 47 matched comparisons and their group summaries. A run can occur in more than one comparison. Table 11 uses centroid coordinates recorded at about six significant digits. |
| `data/plaintext_references.csv`, `data/plaintext/` | One record per reference for Table 17. Each of the 12 dataset/initialization combinations has one original-order input and five permutations. The per-reference files extract the plaintext fields from archived metric files. The source metric SHA-256 in the index identifies the original mixed record. |
| `data/table_cells.csv`, `tables/` | 334 checked cells including unrounded values for Tables 4–18 and S1–S4. Group and column descriptions in the cell sheet retain the audit language. The TeX files give the corresponding English headings and published precision for every table, including the three method tables. |
| `plots/data/`, `data/*statistics.csv`, `data/*trajectory*.csv`, `data/polynomial_grid.csv` | Data for Figures 5–6, plaintext statistics, trajectory observations and the polynomial check. `data/twodiamonds_external_summary.json` records the separate COPPk-means instance and independent label-match counts. |
| `historical/` | Iris and Wine only. Includes 30 training processes across the five execution modes, six automatic decisions, calibration operation timings and profile identities, pair comparisons, and the full-precision inputs to the amortization calculation. |
| [`application/`](application/), [`dependencies/`](dependencies/) | Five application variants, the FIDESlib affine correction, and identities of archived dependency libraries and application executables. |

In the formal index, `train` is five-iteration training time, `app` is application time, and `wall` is parent-process elapsed time in seconds. RSS and VRAM in the index are GiB. Source metric fields retain their recorded units. Empty fields represent quantities unavailable or inapplicable to that run. `clusters.csv` contains the sample index, assigned cluster and that cluster’s centroid coordinates. The index points to an exact reference assignment vector for every run. It records whether the vector came from an application output, the matched first-phase reference, or nearest-centroid evaluation on the verified input and archived exact centroids. Local paths have been removed from launch settings and metric exports. Receipt and metric fingerprints in the index refer to the internal originals. The release checksum file covers the delivered bytes.

The supplement reports an earlier FIDESlib build. Its profile `binary` field recorded the checksum utility’s own hash. The application ELF for each historical calibration process lacks an independent identity record. The training process records and archived profiles have their own evidence. Historical calibration, training and the 72 plaintext references are counted separately from the 83 formal encrypted runs.

## Obtain and prepare inputs

Download the source files locally and retain their original row order. The converters check the exact bytes against the input hashes in the formal run index before writing a result. Third-party input files are distributed by their source repositories.

| Dataset | Source file and transformation |
| --- | --- |
| Iris | Use `iris.data` from the UCI archive. Retain feature text and map setosa, versicolor and virginica to 0, 1 and 2. [UCI Iris](https://archive.ics.uci.edu/dataset/53/iris) |
| Wine | Use `wine.data`. Move the first column to the end and subtract one from the class number. [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine) |
| Breast Cancer Wisconsin (Diagnostic) | Use `wdbc.data`. Drop the identifier and encode M as 0 and B as 1. [UCI WDBC](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) |
| TwoDiamonds | Use `data/dataset/TwoDiamonds.csv` in the cited COPPk-means revision. Preserve row order and divide both coordinates by the archived bounding-box diagonal, 4.552812317677942. [Pinned COPPk-means input](https://github.com/JohnJimAir/COPPk-means_new/blob/75cbbe845eff9ddb254a87fbaceaf6b1a119a876/data/dataset/TwoDiamonds.csv) |

```sh
python scripts/prepare_inputs.py iris /path/to/iris.data data
python scripts/prepare_inputs.py wine /path/to/wine.data data
python scripts/prepare_inputs.py breast_cancer /path/to/wdbc.data data
python scripts/prepare_inputs.py twodiamonds /path/to/TwoDiamonds.csv data
python scripts/generate_scaling_data.py
```

The application standardizes each feature using population variance, sets features with standard deviation below 1e-12 to zero, and clips values to [−4, 4]. TwoDiamonds uses the pre-scaled coordinates and the same clipping bounds. The synthetic generator uses seed 20261014 to draw one eight-dimensional Gaussian mixture and writes prefixes of 1,000, 5,000 and 10,000 samples. Each prefix is standardized separately. The generator creates fresh files in `data/`. The full-size inputs and all 60 shuffled plaintext-input fingerprints were checked during packaging. The individual launch records identify initialization, seed, device and execution mode. Build details and the boundary of a clean rebuild are in [dependency and build instructions](dependencies/BUILD.md).
