# FLIM Playground

<p align="center">
  <img src="logo.png" alt="FLIM Playground logo" width="360">
</p>

<p align="center">
  <a href="https://github.com/skalalab/flim_playground/releases/latest"><img src="https://img.shields.io/github/v/release/skalalab/flim_playground?label=latest%20release" alt="Latest release"></a>
  <a href="#install-windows"><img src="https://img.shields.io/badge/Windows-supported-0078D6?logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0wIDBoMTEuNHYxMS40SDB6TTEyLjYgMEgyNHYxMS40SDEyLjZ6TTAgMTIuNmgxMS40VjI0SDB6TTEyLjYgMTIuNkgyNFYyNEgxMi42eiIvPjwvc3ZnPg==" alt="Windows supported"></a>
  <a href="#install-macos"><img src="https://img.shields.io/badge/macOS-supported-000000?logo=apple&logoColor=white" alt="macOS supported"></a>
  <a href="#install-linux"><img src="https://img.shields.io/badge/Linux-supported-FCC624?logo=linux&logoColor=black" alt="Linux supported"></a>
  <a href="https://flim-playground.skala-lab-vault.org/"><img src="https://img.shields.io/badge/try-live%20demo-2ea44f" alt="Try the live demo"></a>
  <a href="https://skalalab.github.io/flim_playground_doc/"><img src="https://img.shields.io/badge/docs-online-0969da" alt="Online documentation"></a>
  <a href="https://doi.org/10.5281/zenodo.19744706"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.19744706.svg" alt="DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/skalalab/flim_playground" alt="MIT license"></a>
</p>

FLIM Playground is a **FLIM-focused framework for multimodal single-cell imaging**. It extracts measurements from fluorescence lifetime imaging microscopy (FLIM) data, supports quantitative phase imaging (QPI) as an additional modality, and analyzes your own tabular datasets through interactive visual-analytic modules. Its shared configuration, feature schema, and export workflow are designed to expand to additional imaging modalities.

**[Try Data Analysis in your browser](https://flim-playground.skala-lab-vault.org/)** ([backup](https://flim-playground.streamlit.app/)) · **[Download the desktop app](https://github.com/skalalab/flim_playground/releases)** · **[Read the documentation](https://skalalab.github.io/flim_playground_doc/)** · **[Browse example data](./example_data/)**

## What FLIM Playground does

### FLIM data extraction

Use the desktop application to configure channels, calibrate measurements, fit fluorescence lifetimes, and extract single-cell features from FLIM image data. Extracted features can be carried directly into Data Analysis.

### Analyze any tabular dataset

Data Analysis accepts CSV, TSV/TXT, Excel, and OpenDocument tables from any source, including a [flower dataset](./example_data/Data_Analysis/iris.csv). Columns are automatically parsed into row IDs, categorical metadata, measurements, and feature groups. Unless the table matches a saved profile, a column editor shows those guesses before the first plot, flags likely mistakes, and lets you adjust them. Explore the data with:

- feature histograms and comparisons;
- two-dimensional distributions, phasor plots, and dimensional reduction;
- filtering, grouping, new categories built from existing columns, classification, clustering, and model tuning; and
- publication-ready exports, including a standalone Python script that lets you reproduce the analysis.

The included examples work even when a table was not produced by FLIM Playground.

### Designed for additional modalities

FLIM is the primary workflow today, with quantitative phase image (QPI) and generic two dimensional imaging modalities (e.g.  widefield, dark/brightfield, etc.) already integrated. Shared configuration profiles, feature roles, derived features, and analysis modules provide a common path for future imaging modalities without changing how users explore single-cell measurements.

## Try it in 60 seconds

1. Open the [browser demo](https://flim-playground.skala-lab-vault.org/).
2. Go to **Data Analysis** and upload the included [inhibitors.csv](./example_data/Data_Analysis/inhibitors.csv) dataset.
3. Review the detected column roles and feature groups.
4. Open a histogram, feature comparison, or dimensional-reduction module.
5. Export the result or download the Python script that reproduces the analysis.

The hosted demo runs on a Skala Lab server and does not store uploaded datasets. It is intended for example or non-sensitive data; use the desktop app for local processing and for FLIM Data Extraction.

## See it in action

- [Watch the Data Extraction demo](https://github.com/user-attachments/assets/413bb07d-adad-48b2-b6c3-5fedacca1ccc)
- [Watch the Data Analysis demo](https://github.com/user-attachments/assets/f422d364-dff8-4422-afdb-48601bd7e0dd)

## Example datasets

- [Inhibitor treatments](./example_data/Data_Analysis/inhibitors.csv) — single-cell features from MCF7 and PANC-1 experiments.
- [Iris](./example_data/Data_Analysis/iris.csv) — a compact table for trying feature selection and visualization.
- [Wine quality](./example_data/Data_Analysis/wine_quality.csv) — a larger general-purpose tabular analysis example.
- [FLIM extraction examples](./example_data/Data_Extraction/README.md) — six complete input sets, from summed 2D decays and `.sdt` images to multi-detector files, FLIM with QPI, and intensity-only stacks, each with the settings to enter.

<a id="install"></a>
## Installation

### Browser demo

Use the [live Data Analysis demo](https://flim-playground.skala-lab-vault.org/) without installing anything. It runs on a Skala Lab server and does not store uploaded datasets: they stay in the server's memory only while you use them (and at most 30 minutes in its cache), and nothing is kept on disk. If it is down, the same app runs on [Streamlit Community Cloud](https://flim-playground.streamlit.app/), hosted by Streamlit. It demonstrates table-based analysis; FLIM Data Extraction requires the desktop application.

### Option 1: Download from Releases

The desktop application includes Data Extraction and Data Analysis and keeps your input data on your computer. Builds for macOS, Windows 11, and Ubuntu 24.04 LTS are published under [Releases](https://github.com/skalalab/flim_playground/releases). When it starts, the app asks GitHub for the latest release number so it can offer updates; nothing else is sent unless you opt in to the leaderboard (off by default), which sends a nickname, a random ID and four totals each time you open the progress page.

<a id="install-macos"></a>
<details>
<summary><strong>macOS</strong></summary>

Install with one paste into **Terminal** (find it with Spotlight: ⌘-Space, type "Terminal"): it downloads the build and unpacks **Flim-Playground.app** into your Downloads folder, ready to double-click. Any previous copy is replaced; a download that fails leaves it untouched. Use the block for your Mac (unsure which? **Apple menu → About This Mac**).

**Apple Silicon** (M1 and later):

```bash
curl -fL -o ~/Downloads/Flim-Playground-mac.tar.gz \
  https://github.com/skalalab/flim_playground/releases/latest/download/Flim-Playground-mac.tar.gz &&
  rm -rf ~/Downloads/Flim-Playground.app &&
  tar -xzf ~/Downloads/Flim-Playground-mac.tar.gz -C ~/Downloads
```

**Intel Macs:**

```bash
curl -fL -o ~/Downloads/Flim-Playground-mac-intel.tar.gz \
  https://github.com/skalalab/flim_playground/releases/latest/download/Flim-Playground-mac-intel.tar.gz &&
  rm -rf ~/Downloads/Flim-Playground.app &&
  tar -xzf ~/Downloads/Flim-Playground-mac-intel.tar.gz -C ~/Downloads
```

</details>

<a id="install-windows"></a>
<details>
<summary><strong>Windows</strong></summary>

Download `Flim-Playground-Setup.exe`, run the installer, then launch from the **Start Menu** shortcut it creates.

#### First launch: getting past the security warning

This applies to **Windows** only — the macOS `curl` install above never triggers a warning. FLIM Playground is distributed **without a paid code-signing certificate**, so Microsoft Defender SmartScreen flags the installer because it "isn't commonly downloaded" yet. This is expected for open-source apps shipped outside the Microsoft Store — nothing is wrong with the download, and you can always [build from source](#option-2-build-from-source) if you'd rather verify it yourself. You only need to clear the warning **once per download**.

- **In your browser:** if the download is flagged, click **⋯ → Keep**, then **Keep anyway** when it double-checks.

<img src="assets/security-win-1-keep.png" width="380" alt="Browser download menu: Keep"> <img src="assets/security-win-2-smartscreen.png" width="300" alt="SmartScreen: Keep anyway">

- **When you run it:** double-click `Flim-Playground-Setup.exe`; if a blue *"Windows protected your PC"* box appears, click **More info → Run anyway**, then proceed through the installer.

</details>

<a id="install-linux"></a>
<details>
<summary><strong>Linux (Ubuntu 24.04+)</strong></summary>

Download `Flim-Playground-linux.tar.gz` and **double-click it to extract** (or right-click → *Extract* in your file manager). You get a single **`Flim-Playground-linux`** folder — open it and run `./install.sh` once to add **FLIM Playground** to your application menu, then click it to launch. (Or run the `Flim-Playground` binary directly.) *Prefer the terminal? Extract with `tar --one-top-level -xzf Flim-Playground-linux.tar.gz` so the files land in their own folder instead of the current directory.*

</details>

#### Upgrading

When a newer release is out, **Update to v…** appears at the right of the app's top bar. Click it, then **Update now**. Versions 1.14.4 and earlier don't have the button: install the latest release once with the steps above.

#### Uninstalling

Each platform's steps remove the app, your settings, and the `numba` compile cache that Data Analysis leaves in your user folder (safe to delete; it is rebuilt if needed).

<details>
<summary><strong>macOS</strong></summary>

Paste into **Terminal**. If you moved the app out of Downloads, use that folder in the first two lines — your settings sit beside the app.

```bash
rm -rf ~/Downloads/Flim-Playground.app
rm -f ~/Downloads/config.toml ~/Downloads/analysis_config.toml
rm -f ~/Downloads/Flim-Playground-mac.tar.gz ~/Downloads/Flim-Playground-mac-intel.tar.gz
rm -rf ~/Library/Caches/numba
```

</details>

<details>
<summary><strong>Windows</strong></summary>

Open **Settings → Apps → Installed apps**, click **⋯** next to **Flim-Playground** and choose **Uninstall**. It removes the app, its shortcuts and your settings; to keep the settings, first copy `config.toml` and `analysis_config.toml` out of `%LOCALAPPDATA%\Programs\Flim-Playground`. Then type `%LOCALAPPDATA%` into File Explorer's address bar and delete the **numba** folder, and delete `Flim-Playground-Setup.exe` from your Downloads.

</details>

<details>
<summary><strong>Linux</strong></summary>

The first line removes the menu entry; the others delete the app folder, the download, your settings and the cache. If you extracted it somewhere other than Downloads, use that path.

```bash
~/Downloads/Flim-Playground-linux/uninstall.sh
rm -rf ~/Downloads/Flim-Playground-linux ~/Downloads/Flim-Playground-linux.tar.gz
rm -rf ~/.config/flim-playground ~/.cache/numba
```

</details>

### Option 2: Build from source

Requirements: Python 3.11, 3.12, or 3.13 (3.14 is not yet supported) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/skalalab/flim_playground.git
cd flim_playground
uv sync
uv run streamlit run main.py --server.address localhost
```

To build the desktop bundle:

```bash
uv run pyinstaller Flim-Playground.spec --clean
```

## Documentation and support

- [User documentation](https://skalalab.github.io/flim_playground_doc/)
- [Release notes and downloads](https://github.com/skalalab/flim_playground/releases)
- [Report an issue or request a feature](https://github.com/skalalab/flim_playground/issues)
- [Project history](./HISTORY.md)
- For collaborations, questions about applying FLIM Playground to your data, and other inquiries, email Wenxuan Zhao at wzhao [at] morgridge [dot] org

## Citation

If FLIM Playground contributed to your research, cite both the software version and the companion publication.

**Publication:**

> Zhao, W., Samimi, K., Skala, M.C., and Datta, R. (2026). FLIM Playground: An interactive, end-to-end graphical user interface for analyzing single cells with fluorescence lifetime imaging microscopy. *Cell Reports Methods*. https://doi.org/10.1016/j.crmeth.2026.101484

**Software:**

> Zhao W., Samimi K., Skala M.C., Datta R. *FLIM Playground* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.19744706

**Example and validation data:**

> Zhao, W., Samimi K., Skala, M. C., & Datta, R. (2026). *Example and validation datasets for FLIM Playground* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.19774943

## Development

```bash
uv run pytest
uv run streamlit run main.py --server.address localhost
```

## License

FLIM Playground is released under the [MIT License](LICENSE).

## 🎡 Playground Construction News

- 🌳 **Hierarchical Clustering** — Unsupervised: groups cells or conditions by how alike they are across many features, with no labels needed, and draws the result as a clustered heatmap.
- 🏷️ **New features from the ones you have** — Sometimes a question needs groups the table doesn't have. **➕ Categorical feature** cuts a number into bands (e.g. drug dose into low / high), merges labels (inhibitors into the pathways they block), or combines them (treatment × day), for use in filters, visual widgets, and classification. **Derived features** compute new measurements from existing ones, across channels too (e.g. redox ratio).
- ⚡ **Speed & scale** — A new lifetime fitter is about 60× faster than the old Local mode (500× faster than Hybrid) on 8 cores and as accurate, with no Fitting Mode to choose. Point plots switch to WebGL above 5,000 points, and the online demo opens tables of up to 5,000,000 cells; a table too big for free memory is refused with a reason instead of crashing the app.
- 🔬 **QPI, a new imaging modality** — A channel can now be quantitative phase imaging (QPI): give it an OPD image and a cell mask, plus an optional foreground mask so cells the segmentation skipped don't count as background. FLIM Playground covers configuration (dry mass conversion from the effective magnification), calibration (background correction), and extraction.
- 🧭 **Separate by, in every module** — Split any plot by a categorical column: stacked rows in *Feature Histogram*, one full-size switchable view in *2D Feature Distribution* and *Phasor Plot*, and an overview beside a highlight grid in *Dimension Reduction*. Statistics, GMM fits, and counts follow the selected category, and the Python export reproduces the whole composition.
- 🧑‍⚕️ **Replicates, not just cells** — *Collapse by* averages the cells of each replicate (e.g. patient_id) into one dot, so *Feature Comparison* and *2D Feature Distribution* compare replicate means and *Phasor Plot* draws them over the cells. *Classification* can hold out whole replicates, so the model is tested on patients it has never seen.
- 🧾 **Bring your own table** — Upload CSV, TSV/TXT, Excel, or OpenDocument. Columns and groups are inferred automatically, or recalled from an exact saved profile. A new table opens the column editor first, which flags likely mistakes with one-click fixes; reopen it with **✏️ Column roles** to apply changes for this upload or save a reusable profile.
- 📜 **Export Data Analysis as a Python script** — Download a standalone, editable Python script that reproduces everything you see, and saves publication-ready SVG. Run it with uv and it installs its own packages.
