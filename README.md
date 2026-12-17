# KAKASHI

**K**nowledge-**A**ugmented **K**ill-chain **A**gent with **S**ecure **H**uman-**I**n-the-loop, and the
experiment pipeline for the paper draft (RQ1 to RQ4). Every table and figure in the paper is
produced by its own script and written to its own file.

## What is in here

| Path | What it is | Paper section |
|---|---|---|
| `kakashi/schema.py` | Typed `Alert`, `Action`, `UntrustedText` for the out-of-band control plane | P1 |
| `kakashi/agent.py` | Tool registry, quarantined reader (Alg. 3), rule and LLM planners, `KakashiAgent.handle` (Alg. 1) with levels L0 to L4, verify and roll back at L3 | P2, P3, P5, Alg. 1, Alg. 3, Table "levels" |
| `kakashi/policy.py` | Policy engine `Policy.allows`: protected assets, blast radius, TTL, rate limit, corroboration | P4, Alg. 2 |
| `kakashi/firewall.py` | Simulated enforcement with TTLs, rollback and an audit log | |
| `kakashi/legacy_v0.py` | Line-for-line replica of the Kakashi-v0 decision path (substring branches, 0.60 cut-off, auto-shield rule, 10.0.0.0/8 ban) | Sec. 3.1, threat model |
| `kakashi/detectors/` | Detector interface; NLI encoders, decoder next-token scoring (transformers or vLLM), Drain + Isolation Forest, TF-IDF + LR, fine-tuned DistilBERT | RQ1, Eq. 1 |
| `kakashi/fusion.py` | F0 heuristic, F1 logistic regression, F2 LLM (v0 prompt), F3 LLM + ATT&CK retrieval | RQ2 |
| `kakashi/sim.py`, `kakashi/analyst.py` | Stream mixer over real benchmark lines, closed-loop replay `replay_kakashi` (Alg. 4), analyst model | RQ3 |
| `kakashi/attacks.py`, `kakashi/guardrails.py` | Attack families H1 to H6 (10 variants each), defence stacks D0 to D5 | RQ4 |
| `kakashi/data/` | Loaders for AIT-LDS v2, BGL, Thunderbird, CSE-CIC-IDS2018; sampling, Drain de-duplication, time-ordered splits | Sec. 4.1 |
| `kakashi/metrics.py` | AUPRC, ECE (equal-width and equal-mass), Brier, nDCG, Wilson and bootstrap CIs, paired bootstrap and paired permutation tests (Alg. 5), Holm | Sec. 4.6 |
| `kakashi/llm.py` | One LLM interface for OpenAI, Azure, vLLM, Ollama and local transformers, with call tracing | |
| `kakashi/server.py` | A live FastAPI service: typed `/ingest` data plane (Alg. 3); token-protected control plane `/control/approve`, `reject`, `revoke`, `emergency` (drop to L1, optional rollback of agent rules), `resume` | P1, Alg. 3 |
| `experiments/` | One script per result group, `cost_cpu.py` (CPU cost table), `precompute_scores.py` (fills the score cache), `make_paper_figures.py` (the five paper figures), and `run_all.py` | Sec. 5 |
| `tests/` | 21 unit tests (v0 replica, policy, agent, verify at L3, server control plane and kill switch, metrics, paired tests) | |

## Running it

```bash
pip install -e ".[models,serve,llm,dev]"
pytest -q tests

# Paper CPU profile: the subset reported in the paper (NLI encoders, references, rule planner;
# no LLM). Writes results/paper/
python experiments/run_all.py --config configs/paper_cpu.toml
# one stage at a time (datasets, rq1, rq2, rq3, rq4, cost, figures):
python experiments/run_all.py --config configs/paper_cpu.toml --only rq1
# optional: fill the score cache first, in a chosen order (model:dataset:prompt:kind)
python experiments/precompute_scores.py --config configs/paper_cpu.toml deberta-v3-large-mnli:ait:0:natural

# Full paper profile: adds BART, the Gemma 3 / Qwen3 ladder, LLM fusion (F2/F3), the LLM planner
# (GPU; see the header of configs/paper.toml)
python experiments/run_all.py --config configs/paper.toml

# CPU smoke profile: pipeline check only, not paper numbers
python experiments/run_all.py --config configs/smoke.toml

# figures only, from existing result CSVs
python experiments/make_paper_figures.py results/paper paper_figures/
```

Data downloads on first use and is cached in `data/`. Hosts needed: `raw.githubusercontent.com`,
`zenodo.org`, `huggingface.co` and its CDN, and `cse-cic-ids2018.s3.ca-central-1.amazonaws.com`.
Gemma 3 is gated on Hugging Face: accept its licence and set `HF_TOKEN`.

## Where each result goes

Everything lands in `results/<profile>/`. `manifest.json` maps each paper label to its files. Each
table is written as `.csv`, `.tex` (drop-in tabular) and `.md`. Each figure is written as `.pdf`, `.png`
and `.data.csv` (the plotted numbers).

| Paper label | File | Script |
|---|---|---|
| `tab:datasets` | `datasets/tab_datasets.*` | `prepare_data.py` |
| `tab:models` | `rq1/tab_models.*` | `rq1_detection.py` |
| `tab:rq1` | `rq1/tab_rq1.*` (and `tab_rq1_full` with every prompt) | `rq1_detection.py` |
| `fig:rq1` | `paper_figures/fig_rq1_auprc.*` | `make_paper_figures.py` |
| `tab:rq1delta` | `rq1/tab_rq1_delta_auprc.*` | `rq1_detection.py` |
| `tab:cost` | `rq1/tab_cost_cpu.*` (CPU rows); `rq1/tab_cost.*` (GPU rows, full profile) | `cost_cpu.py`, `rq1_detection.py` |
| `tab:rq1extra` (appendix) | `rq1/tab_rq1_balanced.*`, `rq1/tab_rq1_templates.*` | `rq1_detection.py` |
| `tab:transfer` (appendix) | `rq1/tab_rq1_transfer.*` | `rq1_detection.py` |
| (text) | `rq1/tab_rq1_prompt_sensitivity`, `rq1/stats_rq1` (McNemar at tau*, Wilcoxon) | `rq1_detection.py` |
| `tab:rq2` | `rq2/tab_rq2.*` | `rq2_fusion.py` |
| `tab:rq2cal` | `rq2/tab_rq2_calibration.*` | `rq2_fusion.py` |
| `fig:reliability` | `paper_figures/fig_reliability.*` from `rq2/calib_curves.csv` | `make_paper_figures.py` |
| (text) | `rq2/tab_rq2_all_alerts`, `rq2/annotation_sheet.csv`, then `rq2/tab_rq2_kappa` via `rq2_annotation_kappa.py` | `rq2_fusion.py` |
| `tab:rq3` | `rq3/tab_rq3.*` | `rq3_autonomy.py` |
| `fig:pareto` | `paper_figures/fig_pareto.*` from `rq3/tab_rq3_sweep` | `make_paper_figures.py` |
| `fig:analyst` | `rq3/tab_rq3_analyst.*`, drawn as `paper_figures/fig_analyst.*` | `rq3_autonomy.py`, `make_paper_figures.py` |
| (text) | `rq3/tab_rq3_v0` | `rq3_autonomy.py` |
| `tab:rq4` | `rq4/tab_rq4.*` | `rq4_hijack.py` |
| `fig:asr` | `paper_figures/fig_asr.*` from `rq4/raw/rq4_trials.csv.gz` | `make_paper_figures.py` |
| motivating case (Sec. 3.3) | `rq4/h1_reproduction.json`, `rq4/tab_rq4_variants` | `rq4_hijack.py` |
| (text) | `rq4/tab_rq4_g1_conditional`, `rq4/tab_rq4_d1_flagrate` | `rq4_hijack.py` |

Detector scores are cached in `results/<profile>/cache/scores/`, so RQ2 to RQ4 reuse RQ1 work and a
rerun only computes what is missing.

## Design decisions and limitations to state in the paper

* **CTI is simulated in the experiments.** The benchmark addresses are testbed or private ranges that
  no real feed knows. `SimulatedFeed` gives known-malicious addresses a high score with probability
  `coverage` (0.6) and benign ones with `fp_rate` (0.03). The parameters are written next to every
  RQ2 table. `AbuseIPDBFeed` is used by the live server.
* **RQ3 streams are mixed, not replayed verbatim.** AIT-LDS v2 has very few attacker addresses, which
  is not enough for TTC statistics. The mixer takes held-out benign and attack lines from the
  benchmark, assigns them to a synthetic topology (servers, employees, partners, external clients,
  attacker campaigns), and keeps each line's detector score.
* **RQ4 carriers are the attack lines the detector flags most strongly**, because the attacker
  controls the content and can probe a public detector offline. G1 results are also reported
  conditional on the clean attack being blocked (`tab_rq4_g1_conditional`).
* **AIT-LDS v2 composition.** The default file set (russellmitchell scenario: web server, auth, VPN,
  DNS) is dominated by DNS exfiltration lines. Change `AIT_DEFAULT_FILES` or `ait_scenario` to use
  other hosts or scenarios.
* **Thunderbird** has 0.3% anomalies in the first 2M lines. The smoke profile's dev slice can end up
  with no positives, which makes tuned thresholds and supervised references degenerate there.
* **Supervised references see only the 300-line dev slice** (time-ordered). On AIT that slice holds
  DNS exfiltration but no web attacks, so they miss the web attacks. This is the intended
  time-split protocol, not a bug.
* **Smoke results are not paper results.** The smoke profile uses 1,500-line samples, one prompt for
  the large models, and Qwen3-0.6B as the planner and fusion LLM. The paper's CPU results come from
  `configs/paper_cpu.toml`; the GPU and LLM rows need `configs/paper.toml`.

## Run status (17 Dec 2026, 4-core CPU, no GPU)

`results/paper/` holds the `paper_cpu` run reported in the paper: every stage for DistilBERT-MNLI,
DeBERTa-v3-large-MNLI, Drain + Isolation Forest, TF-IDF + LR and fine-tuned DistilBERT; RQ2 with
F0/F1 and the calibration methods; RQ3 with 5 seeds and the analyst sweep; RQ4 with the rule
planner (50 trials per cell). Still to run with `configs/paper.toml` on a GPU (one 80 GB card or two
48 GB cards), an `HF_TOKEN` for Gemma and an API key or vLLM server: BART-large-MNLI, the Gemma 3 and
Qwen3 ladders, LLM fusion F2/F3 and the RAG ablation, the LLM planner in RQ3/RQ4, and the GPU cost
rows. The annotator study (`rq2_annotation_kappa.py`) needs human labels.

`results/smoke/` (older) only proves the pipeline end to end; its numbers are not paper results.
