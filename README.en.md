[Português](README.md) · [English](README.en.md)

# astro-triage

Classifies **Gaia DR3** sources as **star, galaxy or quasar** using **SDSS** spectroscopic
labels, with a static dashboard that presents the results.

> **Status: local dashboard for portfolio; hosting later.** The site runs on your machine from
> a static export. There is no published version.

> **Every number in this project is PROVISIONAL.** The reasons:
> 1. several cells fall below the reporting floor (too few objects for a reliable rate) and
>    are shown as n/a;
> 2. [ADR 0006](docs/adr/0006-deep-learning-tabular-comparison.md), the protocol for the
>    deep-learning comparison, is still Proposed: the validation freeze exists and the test set
>    was opened once to decide and, after a data loss, once more to reproduce the same computation
>    ([ADR 0007](docs/adr/0007-deterministic-reexecution-of-dl-test-evaluation.md)), but
>    acceptance is still open.
>
> That is why this README contains no metrics. The values live in the dashboard, always marked
> with the PROVISÓRIO (PROVISIONAL) badge.

The dashboard interface is in Portuguese. Page names and UI labels are quoted as they appear,
with an English translation in parentheses on first mention.

## Video (30 s)

| English | Português |
|---|---|
| [![Watch the video in English: opening with star, galaxy and quasar](docs/video/capa-en.jpg)](docs/video/astro-triage-en.mp4) | [![Assistir ao vídeo em português: abertura com estrela, galáxia e quasar](docs/video/capa-pt.jpg)](docs/video/astro-triage-pt.mp4) |
| [▶ Watch](docs/video/astro-triage-en.mp4) (screens in Portuguese) | [▶ Assistir](docs/video/astro-triage-pt.mp4) |

![The dashboard's Visão geral (Overview) page in modo simples (simple mode): the central question, the answer, the accuracy and quasar-purity cards and a thumbnail of the sky map](docs/img/01-visao-geral.png)

## The question

A classifier with high overall accuracy can still be poor on exactly the rare class. Quasars are
scarce among Gaia sources, so a model can get almost everything right while almost nothing it
labels as a quasar actually is one. The project addresses two questions:

1. **How reliable is the star/galaxy/quasar classification** when judged by per-class purity and
   completeness, by sky region and by quasar prior, rather than by overall accuracy alone?
2. **Do neural networks beat LightGBM** on this tabular task, given the same input signal and a
   pre-registered protocol?

## Data

- **Gaia DR3**: photometry and astrometry of the sources (the model input).
- **SDSS**: spectroscopic classes used as labels, obtained by positional cross-match with Gaia
  ([ADR 0002](docs/adr/0002-labels-and-circularity.md),
  [ADR 0004](docs/adr/0004-no-login-data-path.md)).
- The population has no magnitude cut (amendment to
  [ADR 0001](docs/adr/0001-storage.md)).
- The train/validation/test split is by sky region
  ([ADR 0003](docs/adr/0003-split-and-priors.md)), so that neighbors on the sky do not leak
  across sets.

**No raw data is in the repository.** It holds only code, tests and documentation; the data terms
of use are in [`manifests/README.md`](manifests/README.md). The SDSS labels carry the selection
bias of the cross-match, and part of Gaia DSC was trained on SDSS objects, which makes the
comparison against it partly circular (ADR 0002).

## Method

- **Main model**: LightGBM with probability calibration, evaluated under two decision rules,
  "como entregue" (as delivered) and "ajustada ao prior" (prior-adjusted), and under three quasar
  priors.
- **Baseline**: Gaia's own classifier, **Gaia DSC**.
- **Deep-learning comparison**: an **MLP** and an **FT-Transformer** trained on the same tabular
  signal over several seeds, compared with LightGBM through bootstrap confidence intervals and a
  pre-registered verdict rule ([ADR 0006](docs/adr/0006-deep-learning-tabular-comparison.md),
  [ADR 0007](docs/adr/0007-deterministic-reexecution-of-dl-test-evaluation.md)). When the
  interval does not exclude zero, the verdict is "sem diferença detectável" (no detectable
  difference): a lack of statistical power, not evidence of equality.
- **Layer 2** (a language model through the NVIDIA API): closed after the validation pilot only,
  with no test-set evaluation ([ADR 0005](docs/adr/0005-layer2-nemotron-nvidia-api.md)).

![The Comparação com DL (DL comparison) page in modo técnico (technical mode): the LightGBM, MLP and FT-Transformer cards and the per-class verdict table with confidence intervals](docs/img/03-comparacao-dl-tecnico.png)

## The dashboard

A static Next.js site (`web/`), fed by JSON and SVG figures (matplotlib) that the Python exporter
`astro_triage.web_export` generates from the local data. The site shows aggregates only, never
per-object data ([ADR 0008](docs/adr/0008-web-frontend-nextjs-static-json.md)).

Pages: **Visão geral** (Overview), **Mapa do céu** (Sky map), **Galáxias** (Galaxies),
**Comparação com DL** (DL comparison), **Gráficos** (Charts), **Método** (Method) and
**Glossário** (Glossary). Every page has two modes:

- **modo simples** (default): plain language, no jargon;
- **modo técnico**: confidence intervals, tables and method notes. Turn it on with the
  "Modo técnico" (Technical mode) checkbox at the top, or append `?tecnico=1` to the URL.

![The Mapa do céu (Sky map) page in modo simples: a Mollweide map of the test regions, with the error rate in grayscale and empty rings on the regions below the floor](docs/img/02-mapa-do-ceu.png)

## Running the dashboard locally

The commands below were run on Windows, in PowerShell, from the repository root.

Requirements: Python 3.12 (the versions in `requirements.txt` were pinned on CPython 3.12.5) and
Node.js 20.9 or newer (`engines` in `web/package.json`). To export the numbers you need the local
data folder with the `full_v0` release (`<data root>\interim\full_v0\`), which does not ship with
the repository.

**1. Python environment**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Export the site data**

The data root is the `data\` folder at the repository root. If your data lives elsewhere, point
`ASTRO_DATA_ROOT` at it (the export only reads that folder). The package lives in `src\`, so set
`PYTHONPATH`:

```powershell
$env:ASTRO_DATA_ROOT = "D:\path\to\data"   # only if the data is not in .\data
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m astro_triage.web_export --release full_v0 --out web\data
```

The output goes to `web\data\full_v0\` (JSON and `figures\`). That folder is ignored by git.

**3. Install and build the static site**

```powershell
cd web
npm ci
$env:ASTRO_RELEASE = "full_v0"; $env:ASTRO_WEB_DATA = "$PWD\data"
npm run build
```

`ASTRO_RELEASE` names the exported release and `ASTRO_WEB_DATA` points at the folder that
contains it. The site is written to `web\out\`.

**4. Serve and open**

```powershell
cd ..
.venv\Scripts\python.exe -m http.server 3100 --bind 127.0.0.1 --directory web\out
```

Open `http://127.0.0.1:3100/` (modo simples) or `http://127.0.0.1:3100/?tecnico=1` (modo
técnico). Press `Ctrl+C` to stop the server.

## Tests and lint

Python, from the root (the tests do not need the data folder; those that depend on it are
skipped):

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
```

Some of the deep-learning comparison tests depend on `torch`, which is not in
`requirements.txt`: without it, they fail. CI installs `requirements-dl.txt` (which includes the
CPU build of `torch`); see `.github/workflows/ci.yml`.

Site, in `web\`. The tests read the build made from the synthetic fixture, so produce that build
first:

```powershell
cd web
npm run lint
npm run typecheck
$env:ASTRO_RELEASE = "fixture_v0"; $env:ASTRO_WEB_DATA = "test/fixtures"
npm run build
npm test
```

This build overwrites `web\out` with the synthetic data. To see the dashboard with the real data
again, redo the build from step 3 before serving.

Do not run pytest and the site build at the same time.

## Repository layout

| Folder | Contents |
|---|---|
| `src/astro_triage/` | Python package: ingestion, labels, dataset, sky split, models, evaluation, dashboard and `web_export` |
| `scripts/` | pipeline command-line entry points (build the dataset, train, evaluate, cross-match catalogs) |
| `queries/` | ADQL queries used to fetch the data |
| `manifests/` | data manifests and terms of use |
| `tests/` | Python tests (pytest) |
| `web/` | static Next.js site; tests in `web/test/` (vitest) |
| `docs/adr/` | architecture decision records (ADR 0001 to 0008) |
| `docs/specs/`, `docs/results/`, `docs/research/` | specifications, results manifest and supporting research |
| `kaggle/` | code for the deep-learning training runs on Kaggle (no data) |

The project decisions are in [`docs/adr/`](docs/adr/):
[0001 storage](docs/adr/0001-storage.md) ·
[0002 labels and circularity](docs/adr/0002-labels-and-circularity.md) ·
[0003 sky split and priors](docs/adr/0003-split-and-priors.md) ·
[0004 no-login data path](docs/adr/0004-no-login-data-path.md) ·
[0005 Layer 2](docs/adr/0005-layer2-nemotron-nvidia-api.md) ·
[0006 deep-learning comparison](docs/adr/0006-deep-learning-tabular-comparison.md) ·
[0007 deterministic re-execution](docs/adr/0007-deterministic-reexecution-of-dl-test-evaluation.md) ·
[0008 static front end](docs/adr/0008-web-frontend-nextjs-static-json.md).

## License

Code under the MIT license ([LICENSE](LICENSE)). Gaia data follows the CC BY-NC 3.0 IGO license
and is not redistributed here; terms and citations (some still pending verification) are in
[`manifests/README.md`](manifests/README.md).
