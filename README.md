# eval-framework-benchmark

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Last run](https://img.shields.io/badge/last%20run-2026--06--26-emerald)](results/RESULTS.md)
[![multivon-eval (tagged run)](https://img.shields.io/badge/multivon--eval%20(tagged%20run)-0.15.1-emerald)](https://github.com/multivon-ai/multivon-eval)
[![current release](https://img.shields.io/badge/current%20release-0.16.0-blue)](https://github.com/multivon-ai/multivon-eval/releases)

**[Live results page](https://multivon.ai/benchmark)** · [RESULTS.md](results/RESULTS.md) · [multivon-eval (engine)](https://github.com/multivon-ai/multivon-eval)

Reproducible head-to-head benchmark of open-source LLM evaluation frameworks
on hallucination detection.

> **Correction (2026-12-15).** This section used to say the three frameworks
> "barely agree with each other" and that the low κ "holds no matter whose
> scoring you believe". Both claims went further than the numbers allow. The
> κ of 0.038 is the largest κ possible given how many cases each tool flags
> (34 and 1 of 100), so it measures where each tool's default threshold
> sits; with one flag each from DeepEval and RAGAS it says little about how the tools rank the
> other cases. The 33 flipped
> verdicts are the 33 cases multivon-eval flags and DeepEval does not; the
> same holds for RAGAS, with the caveat on its 4 errored cases below. The
> result files under `results/` are unchanged; only the reading of them is
> corrected. Found by the project's own audit of its published numbers.

## Headline result: default thresholds decide which cases get flagged (ragtruth-sum n=100, judge: gpt-4o-mini)

Given the **same items, same judge (gpt-4o-mini, temp 0), same seed**, the
three frameworks return different binary hallucinated/faithful verdicts on
a third of the cases:

| Pair | Cases flipped | Cohen's κ | Max κ possible for these flag counts |
|---|---|---|---|
| multivon-eval ↔ DeepEval | 33/100 (33%) | 0.038 | 0.038 |
| multivon-eval ↔ RAGAS | 33/100 (33%) | 0.038 | 0.038 |
| DeepEval ↔ RAGAS | 2/100 (2%) | -0.010 | 1.000 |

Read the κ column next to the last one. At their defaults multivon-eval
(threshold 0.90) flags 34 of the 100 cases, DeepEval and RAGAS (threshold
0.50) flag 1 each, and each of those cases is also in multivon-eval's 34. With
flag counts of 34 and 1, at least 33 verdicts must differ and κ cannot go
above 0.038 (agreement 0.67, chance agreement 0.657). At these defaults
multivon-eval does not disagree with either of the other two about the
cases they flag: DeepEval and RAGAS at 0.5 each flag one case that
multivon-eval also flags at 0.90. Those two single flags are different
cases, so DeepEval and RAGAS do disagree with each other (third row). One
flag per tool is too few to say how they would rank the rest. The flips
come from where each default threshold sits.

RAGAS errored on 4 of the 100 cases. `analyze_task()` in `analyze.py` counts a
case with no verdict as "not flagged", and the agreement table covers all
100 ids, so 3 of the 33 multivon-eval ↔ RAGAS flips are cases where RAGAS
gave no verdict. On the 96 cases RAGAS completed, multivon-eval flags 31
and RAGAS 1, they differ on 30, and κ equals its maximum of 0.043. The
reading above holds on either denominator. DeepEval had no errors, so the multivon-eval ↔ DeepEval row needs no such caveat; DeepEval ↔ RAGAS differ on 2 cases on either denominator.

The practical lesson is narrower than "frameworks disagree", and more
useful: a pass/fail verdict from any of these tools is mostly a statement
about its threshold. Check the threshold against labelled cases from your
own data before you trust the verdict, and when you switch tools or
versions, count how many verdicts flip. For multivon-eval and DeepEval,
33 of 100 flipped, Wilson 95% CI 25% to 43%. For multivon-eval and RAGAS,
on the 96 cases RAGAS completed, 30 of 96 flipped, Wilson 95% CI 23% to
41%. Both intervals treat the cases as independent, and they are not:
the 100 cases come from 54 source documents, with up to 5 summaries of
one document. With a cluster-robust standard error over the 54 documents
(normal approximation), the intervals are 23% to 43% for 33/100 and 21%
to 41% for 30/96. A bootstrap that resamples documents gives the same to
within a point. This run cannot tell you whether the tools would agree at
matched flag rates; that analysis has not been published.

Every figure in this section and in the correction note above (flag
counts, the RAGAS errored cases, κ and its maximum, the 96-case counts,
the document count and all three kinds of interval) is recomputed by
`python3 checks/kappa_correction.py`. It reads the run0 result files and
the pilot dataset, writes nothing and calls no model.

Full agreement tables, including the HaluEval Sum run, are in
[`results/RESULTS.md`](results/RESULTS.md).

### And when you *do* score against human labels, calibrated defaults matter

Only after the agreement question do the accuracy numbers become useful — and
here the story is about **default thresholds**, not about any framework
"winning." multivon-eval is one of the frameworks under test (we maintain it),
so read this table as "calibrated defaults beat uncalibrated ones," not as an
endorsement:

| Framework | Threshold | F1 | Precision | Recall | Errors |
|---|---|---|---|---|---|
| **multivon-eval** 0.15.1 | 0.90 | **0.729** | 0.912 | 0.608 | 0 |
| DeepEval 4.0.2 | 0.50 (default) | 0.038 | 1.000 | 0.020 | 0 |
| RAGAS 0.4.3 | 0.50 (default) | 0.038 | 1.000 | 0.020 | 4 |

All 100 cases; an errored case counts as not flagged.

At the best threshold in the sweep (0.95 for all three), multivon-eval F1 reaches **0.837** vs DeepEval **0.609** vs RAGAS **0.812**, so the gap at defaults is mostly a calibration gap, not a fundamental accuracy gap. Those best-threshold F1 values were picked on the same 100 cases they are reported on (96 for RAGAS, whose sweep skips errored cases), from a 7-point grid that stops at 0.95 while all three are still rising; treat them as optimistic. At their default 0.5 threshold both DeepEval and RAGAS flag almost nothing (recall 0.02): F1 0.04, not a literal zero, but effectively no signal until you tune the threshold. multivon-eval ships a default (0.90) calibrated on HaluEval Sum, not on this data. `analyze.py` produces the accuracy numbers and the κ and flip counts in `results/RESULTS.md`; the κ maxima, the 96-case counts and the flip intervals in the headline section come from `checks/kappa_correction.py`. n=100, single run. No confidence interval on F1 is published: an earlier version of this README quoted a "Wilson 95% CI on F1", which is not a valid method because F1 is not a binomial proportion. A bootstrap that resamples source documents, not cases, would be the right tool; it has not been run.

Snapshot: multivon-eval 0.15.1 / DeepEval 4.0.2 / RAGAS 0.4.3, run 2026-06-26 (git tag `results-0.15.1-2026-06-26`). RAGAS errored on every case in the prior 0.9.8 harness; with ragas 0.4.3 it now completes (4/100 cases still error, and it runs ~15x slower than the others).

**Why this exists:** every framework (DeepEval, RAGAS, multivon-eval included) claims accuracy on faithfulness/hallucination detection, and none publishes a side-by-side comparison with the same judge, same dataset, same seed. This repo is that comparison.

**Measures (published today):**
- F1 vs human labels at each framework's default threshold *and* at swept thresholds (so you see best-case for each framework)
- Inter-framework disagreement (cases flipped, Cohen's κ; read κ beside its maximum for the flag counts)
- Median per-case latency

**Designed but not yet in the published results** (the harness supports them via `--runs`; the 0.15.1 snapshot is single-run, and cost tracking is not implemented yet):
- Run-to-run variance over 5 repeated runs (same input, same seed)
- Cost per 100 cases

**Run it yourself:** all you need is an OpenAI key and either the Colab notebook or a `pip install`.

**Fastest reproduction of just our number** (skips DeepEval + RAGAS install, ~30s + ~$0.01 for 10 cases):

```bash
pip install -r requirements.txt   # or just: pip install multivon-eval datasets pandas scikit-learn
export OPENAI_API_KEY=sk-...
python run.py --task ragtruth-sum --n 10 --only multivon-eval --judge gpt-4o-mini --out /tmp/repro
python analyze.py --results-dir /tmp/repro --task ragtruth-sum --n 10
```

For the full head-to-head you need DeepEval + RAGAS too (heavier installs with their own dependency trees); drop `--only multivon-eval` from the command above.

> Maintained by [Multivon](https://multivon.ai). multivon-eval is one of
> the frameworks tested. We tried to make the comparison fair; see
> [methodology](#methodology) for the calls we made. Where multivon-eval
> loses, it's documented in [`results/COMMENTARY.md`](results/COMMENTARY.md).

---

## Frameworks compared

| Framework | Metric used | Default threshold | Version |
|---|---|---|---|
| [multivon-eval](https://github.com/multivon-ai/multivon-eval) | `Faithfulness` (QAG) | 0.90 (gpt-4o-mini, calibrated) | 0.15.1 |
| [DeepEval](https://github.com/confident-ai/deepeval) | `FaithfulnessMetric` | 0.5 (default) | 4.0.2 |
| [RAGAS](https://github.com/explodinggradients/ragas) | `faithfulness` | 0.5 (default — pass at >=0.5) | 0.4.3 |

Judge: `gpt-4o-mini`, temperature=0, max_tokens=1024.

---

## Datasets

- **RAGTruth Summarization** (headline dataset) — 100-case sample
  (51 hallucinated, 49 faithful) from the Summary-task test split of
  [RAGTruth](https://github.com/ParticleMedia/RAGTruth) (Niu et al.,
  ACL 2024; Apache 2.0). Each case: a source document, a model-generated
  summary, and human span-level hallucination annotations collapsed to a
  binary label (`hallucinated` = any annotated span, `faithful` = none).
  Drawn deterministically with seed=42 by `data/ragtruth_loader.py`; the
  exact sample is committed as `data/ragtruth_sum_pilot_100.json`.
  RAGTruth is the **cross-dataset test**: multivon-eval's 0.90 threshold
  was calibrated on HaluEval Sum, never on RAGTruth, which removes the
  v1 calibration-circularity caveat.

- **HaluEval QA** — 100-case stratified sample (50 hallucinated, 50 faithful)
  from [HaluEval](https://github.com/RUCAIBox/HaluEval). Each case: a
  Wikipedia knowledge snippet, a question, a candidate answer, and a
  binary human label (`hallucinated` / `right`).

- **HaluEval Summarization** — 100-case stratified sample. Each case: a
  source document, a candidate summary, and a binary human label.

Subsets are deterministic (seed=42). Cached locally; first run downloads
the full dataset to `data/`.

---

## What we report

For each (framework × dataset):

| Metric | Definition | In 0.15.1 results? |
|---|---|---|
| **F1** | F1 of "framework says hallucinated" vs human label, at the framework's default threshold | Yes |
| **Precision / Recall** | At the same threshold | Yes |
| **Median latency (ms)** | Per case | Yes |
| **Std of score across repeated runs** | Same input, same seed, same temperature; quantifies judge stochasticity | No — snapshot is single-run; the v1 pilot (`results/COMMENTARY.md`) has 3-run variance |
| **Flaky case rate** | Fraction of cases where the binary verdict (pass/fail) changed across runs | No — single-run |
| **Cost ($)** | Total OpenAI spend per benchmark run | No — not yet instrumented (token counts are not captured) |

We also report **pairwise agreement** between frameworks (Cohen's κ) so
readers can see whether different scores actually disagree on which cases
are hallucinated, or just call them by different names.

---

## Methodology

The fair-comparison calls we made:

1. **Same judge for all three frameworks.** All wrap `gpt-4o-mini` with
   `temperature=0`. We do *not* let each framework use its own default
   judge (Anthropic for one, GPT-4o for another, …) because that
   conflates framework accuracy with judge accuracy.
2. **Same prompt formatting where possible.** Each framework's
   evaluator builds its own internal prompt. We don't override these —
   that *is* the framework's contribution. We document what each one
   sends to the judge in `frameworks/`.
3. Repeated runs where budget allows. Hosted-API judges have
   measurable variance even at temperature=0 (Atil et al., ACL 2025).
   The harness defaults to 5 runs per case (`--runs 5`); the published
   0.15.1 snapshot is 1 run per case to keep cost down, and the v1
   pilot used 3 runs.
4. **Default thresholds.** Each framework is scored at its own default.
   We also publish a threshold sweep so readers can see what F1 looks
   like at the optimum for each framework. multivon-eval ships with
   calibrated thresholds per judge (`0.90` for gpt-4o-mini on
   HaluEval Sum); the other two do not. That threshold was calibrated
   on HaluEval and the headline is measured on RAGTruth — a
   cross-dataset test, not an in-distribution one.
5. Same dataset split: all three frameworks see the same 100 cases
   in the same order, drawn deterministically with seed=42.
6. Cost, once instrumented, will include all retries (none of
   these frameworks expose retry costs separately). Cost tracking is
   not yet implemented — see [What we report](#what-we-report).

### Caveats and what this benchmark does NOT measure

- This is not a benchmark of judge model accuracy. We're comparing the
  *evaluator's prompt + parsing + scoring logic*, holding the judge
  constant. Some frameworks may perform better with their default
  judge; that's a different study.
- Nor is it a survey of every metric each framework offers. DeepEval has
  40+ evaluators and we're testing one (faithfulness); RAGAS has more
  than faithfulness too. This is the most directly comparable triple.
- 100 cases is pilot scale, one run, one judge, mid-2026 versions. Useful
  for direction, not for small differences. No interval on F1 is
  published (F1 is not a binomial proportion, so a Wilson interval does
  not apply), and none on κ. A 1,000-case run is on the roadmap.
- Cohen's κ between two tools is bounded by how many cases each one
  flags. Report the maximum κ for the flag counts beside κ, or the
  number reads as disagreement when it is a threshold difference.
- Agent, multi-turn, and structured-output evaluation are out of scope.

### Reproducibility

Every cell in `colab.ipynb` produces a deterministic intermediate
artifact. Raw judge responses are saved to `results/raw/`. The raw
files behind the headline ragtruth-sum result are committed in this
repo (`results/raw/{gpt-4o-mini,claude-haiku-4-5}/*_ragtruth-sum_run0.jsonl`,
~240 KB total); the run snapshot itself is marked by the git tag
`results-0.15.1-2026-06-26`. Other raw outputs from local re-runs are
gitignored to keep the repo small.

If you re-run and get different numbers, please open an issue with your
versions of openai, deepeval, ragas, multivon-eval, your OS, and the
exact diff against `results/`.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python run.py --smoke                                  # fast sanity check: 4 cases × 1 run
python run.py --task ragtruth-sum --n 100 --runs 1     # the headline configuration
python analyze.py --task ragtruth-sum --n 100
```

Or open `colab.ipynb` in Colab and run all cells.

---

## Results (pilot, n=100)

See [`results/RESULTS.md`](results/RESULTS.md). Updated whenever a
fresh run is committed.

## The Multivon ecosystem

This benchmark is one piece of a broader open-source AI evaluation stack:

| Repo | What it is |
|---|---|
| [multivon-eval](https://github.com/multivon-ai/multivon-eval) | The framework being benchmarked here. 44 evaluators + `bootstrap` CLI + `multivon_eval.auto`. |
| [pdfhell](https://github.com/multivon-ai/pdfhell) | Sibling adversarial benchmark — for PDFs, not text |
| [multivon-mcp](https://github.com/multivon-ai/multivon-mcp) | MCP server — call multivon-eval from inside Claude / Cursor |
| [eval-action](https://github.com/multivon-ai/eval-action) | GitHub Action — run multivon-eval on every PR |
| **eval-framework-benchmark** (you are here) | Head-to-head vs DeepEval + RAGAS |
| multivon-guard *(early access)* | Local proxy that catches LLM coding agents leaking secrets / PII |

## License

Apache 2.0.
