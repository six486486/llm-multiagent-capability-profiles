# Capability Profiles and Failure Fingerprints of LLM Agents in Multi-Agent Games

Code and result data for the paper *"Beyond Which Model Wins: Capability Profiles
and Failure Fingerprints of LLM Agents in Multi-Agent Games."*

We benchmark five mid-tier 2026 LLMs (Claude Haiku 4.5, GPT-5-mini, Gemini 2.5
Flash, DeepSeek Chat v3.1, Qwen3-Next 80B-a3b) as **inference-only** agents in
four canonical multi-agent games — Public Goods, Werewolf, Hanabi-Lite, and
Sequential Negotiation — across six structural difficulty axes (2,623 episodes),
and derive an eight-mode, κ-validated failure-mode taxonomy. No training,
fine-tuning, or reinforcement learning is involved; agents are frozen,
instruction-tuned LLMs queried zero-shot.

## Repository layout

```
src/
  core/         agent / runner / task abstractions + shared types
  llms/         OpenRouter client + multiplexer (frozen, zero-shot inference)
  tasks/        the four games: public_goods, werewolf, hanabi_lite,
                sequential_negotiation
  experiments/  pilot.py, main_run.py (the benchmark driver)
scripts/        analysis + paper artifacts:
                  auto_classify.py            rule-based failure-mode classifier
                  cohen_kappa_compute.py      inter-rater reliability (κ)
                  statistical_analysis.py     bootstrap CIs, effect sizes
                  revision_stats.py           FDR, orthogonality, Wilson CIs, ...
                  make_figures.py             figures 1–4
                  run_rr09_prompt_sensitivity.py, run_rr12_heterogeneous.py
                                              the two ablations
data/
  coding/       failure-mode classifier outputs + κ validation labels/results
  revision/     statistical-analysis outputs (rr02–rr19): effect sizes,
                multiple-comparison correction, orthogonality test, ...
  *.txt         aggregate stats and per-axis summaries
requirements.txt
.env.example    copy to .env and add your OpenRouter key (only needed to re-run)
```

## Reproducing the results

```bash
pip install -r requirements.txt
```

The data under `data/coding/` and `data/revision/` contains the classifier
outputs and computed statistics behind **every number, table, and effect size
reported in the paper**. The scripts in `scripts/` are what produced them
(e.g. `python scripts/revision_stats.py`, `python scripts/statistical_analysis.py`).

To **re-run the experiments from scratch** (or to regenerate the figures, which
read per-episode agent counts), you need the raw per-episode logs and/or live
API access:

```bash
cp .env.example .env          # then paste your OpenRouter key into .env
python -m src.experiments.main_run
```

Seeds derive deterministically from `(replicate, task, cell, LLM)`, so a re-run
reproduces the same episode set (≈ $200 in OpenRouter spend, ≈ $0.07/episode).

## Data availability

This repository ships the **code** and the **processed result data** needed to
inspect and reproduce the paper's findings. The full set of **raw per-episode
logs (~2.5 GB)** is omitted here for size reasons; it is regenerable from this
code with the fixed seeds, and is available from the authors on request.

## Citation

```bibtex
@inproceedings{llm-multiagent-capability-profiles,
  title     = {Beyond Which Model Wins: Capability Profiles and Failure
               Fingerprints of LLM Agents in Multi-Agent Games},
  author    = {Anonymous},
  booktitle = {International Conference on Neural Information Processing (ICONIP)},
  year      = {2026}
}
```

## License

[MIT](LICENSE).
