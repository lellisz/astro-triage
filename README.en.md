[Português](README.md) · [English](README.en.md)

# astro-triage

Classifies **Gaia DR3** sources as **star, galaxy or quasar** using **SDSS** spectroscopic
labels, with a website that presents the results.

## Website: [astro-triage.vercel.app](https://astro-triage.vercel.app)

A portfolio project, with no commercial use.

> **Every number in this project is PROVISIONAL.** The reasons:
> 1. several cells fall below the reporting floor (too few objects for a reliable rate) and
>    are shown as n/a;
> 2. [ADR 0006](docs/adr/0006-deep-learning-tabular-comparison.md), the protocol for the
>    deep-learning comparison, is still Proposed: the validation freeze exists and the test set
>    was opened once to decide and, after a data loss, once more to reproduce the same computation
>    ([ADR 0007](docs/adr/0007-deterministic-reexecution-of-dl-test-evaluation.md)), but
>    acceptance is still open.
>
> That is why this README contains no metrics. The values live on the [website](https://astro-triage.vercel.app), always marked
> with the PROVISÓRIO (PROVISIONAL) badge.

The website opens in Portuguese; the **EN** button at the top, or
[`?lang=en`](https://astro-triage.vercel.app/?lang=en), switches it to English. The video and the
screenshots below show the Portuguese interface, so page names and UI labels are quoted as they
appear there, with an English translation in parentheses on first mention.

## Video (30 s)

### English (screens in Portuguese)

https://github.com/user-attachments/assets/2db96eae-e5f7-4593-ab32-6834e5512015

### Português

https://github.com/user-attachments/assets/c621f188-64a0-43b5-86c8-bd0de4462ceb

![The website's Visão geral (Overview) page in modo simples (simple mode): the central question, the answer, the accuracy and quasar-purity cards and a thumbnail of the sky map](docs/img/01-visao-geral.png)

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

## The website

A static Next.js site (`web/`), fed by JSON and SVG figures (matplotlib) that the Python exporter
`astro_triage.web_export` generates from the local data, in Portuguese and, under `en/`, in
English. The site shows aggregates only, never per-object data ([ADR 0008](docs/adr/0008-web-frontend-nextjs-static-json.md)).

Address: https://astro-triage.vercel.app

Pages: **Visão geral** (Overview), **Mapa do céu** (Sky map), **Galáxias** (Galaxies),
**Comparação com DL** (DL comparison), **Gráficos** (Charts), **Método** (Method) and
**Glossário** (Glossary). Every page has two modes:

- **modo simples** (default): plain language, no jargon;
- **modo técnico**: confidence intervals, tables and method notes. Turn it on with the
  "Modo técnico" (Technical mode) checkbox at the top, or append `?tecnico=1` to the URL.

![The Mapa do céu (Sky map) page in modo simples: a Mollweide map of the test regions, with the error rate in grayscale and empty rings on the regions below the floor](docs/img/02-mapa-do-ceu.png)

## Tests and lint

Requirements: Python 3.12 (the versions in `requirements.txt` were pinned on CPython 3.12.5) and
Node.js 20.9 or newer (`engines` in `web/package.json`).

Python, from the root (the tests do not need the data folder; those that depend on it are
skipped):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements-dl.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
```

The second install brings `torch`, which is not in `requirements.txt`: without it, some of the
deep-learning comparison tests fail. On Linux, CI uses the CPU build of `torch`; see
`.github/workflows/ci.yml`.

Site, in `web\`. The tests read the build made from the synthetic fixture, so produce that build
first:

```powershell
cd web
npm ci
npm run lint
npm run typecheck
$env:ASTRO_RELEASE = "fixture_v0"; $env:ASTRO_WEB_DATA = "test/fixtures"
npm run build
npm test
```

To open that build in a browser (synthetic data, not the project's results), still in `web\`,
then visit http://127.0.0.1:8000:

```powershell
..\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1 --directory out
```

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
