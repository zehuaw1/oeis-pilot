# Looking Bayesian Is Not Being Bayesian: Prior-Free Tests of Generalization in the Number Game

9.66 final project (Zehua Wang). Does a learner whose number-game generalizations look like people's have to be
Bayesian underneath? Phase 1 builds a Bayesian number-game learner on hypotheses taken from the OEIS and finds the
fit to people gets worse, not better. Phase 2 derives tests that every Bayesian learner must pass whatever its prior
or hypothesis space, and runs them on Claude Haiku as model participants and on human data
(Bigelow & Piantadosi, 2016). Haiku generalizes like people but fails the tests: the example shown changes which
hypotheses are considered. An instruction that examples were drawn at random does not remove the effect.

The write-up is `paper/main.tex`, in CogSci proceedings format (pdflatex + bibtex; `cogsci.sty`, `references.bib`, `fig1.pdf` and `fig2.pdf` sit next to it).

## Layout

| Path | Contents |
|---|---|
| `paper/` | Write-up and its figures |
| `src/oeispilot/` | Package: OEIS environment, Bayesian model, networks, human-data loading, metrics |
| `scripts/step*.py` | Phase 1: build the OEIS environment, Bayesian fits, network training and evaluation |
| `scripts/e0_*`–`e6_*` | Phase 2 experiments on the OEIS learner (see `docs/REPORT_PHASE2.md`) |
| `scripts/e7_llm/` | First LLM pilot (subagent participants) |
| `scripts/e8_rigor/` | Derivation checks and power analyses for the prior-free tests |
| `scripts/e9_api/` | Haiku API experiments and analyses: exchange-rate test (`exch*.py`), rule-level test (`rules.py`), size principle (`size*.py`), sampling-instruction manipulation (`exp_sampling.py`, `e10_analyze.py`), paper figure data (`export_fig_data.py`; figures drawn by `paper/figures/make_figs.py`) |
| `data/e9_api/`, `data/e10_sampling/` | Raw Haiku responses, one JSON line per call (append-only logs) |
| `data/` (other) | Built OEIS environment and cached predictions |
| `results/` | JSON and markdown outputs of each analysis |
| `runs/` | Network training runs (configs, metrics, predictions; no checkpoints) |
| `figs/` | Report figures |
| `docs/` | Reports for each phase (`REPORT*.md`), the sampling-manipulation pre-registration (`PREREG_SAMPLING.md`) and the briefs that set up each phase (`briefs/`) |
| `logs/` | Run logs |

## Data not in the repo

`raw/` holds third-party downloads and is not committed. To recreate it:

```bash
mkdir -p raw/bigelow
(cd raw && curl -sSLO https://oeis.org/stripped.gz && curl -sSLO https://oeis.org/names.gz)
(cd raw && git clone --depth 1 --no-checkout https://github.com/oeis/oeisdata.git && cd oeisdata && git checkout HEAD -- seq)
curl -sSL -o raw/bigelow/numbergame_data.tab "https://dataverse.harvard.edu/api/access/datafile/2696204?format=original"
```

The human data are Bigelow & Piantadosi (2016), Harvard Dataverse doi:10.7910/DVN/A8ZWLF. `data/names.json` is
rebuilt by `scripts/step1_build_env.py`.

## Running

Phase 1 and 2 (OEIS learner): `uv sync`, then the steps in `docs/REPORT.md` §8 and `docs/REPORT_PHASE2.md`.

Haiku analyses need only numpy and pandas (plus `anthropic` to collect new data, with `ANTHROPIC_API_KEY` set):

```bash
uv run --no-project --with numpy --with pandas python scripts/e9_api/exch_run.py     # exchange-rate test
uv run --no-project --with numpy --with pandas python scripts/e9_api/rules.py        # rule-level test
uv run --no-project --with numpy --with pandas python scripts/e9_api/e10_analyze.py 200 200
uv run --no-project --with numpy --with pandas --with matplotlib python scripts/e9_api/paper_figs.py
```

Collecting the existing data cost about $12 in API calls (`exp_main.py`, `exp_sampling.py`); the scripts skip
calls already in the output file.
