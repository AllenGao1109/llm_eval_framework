# LLM Evaluation Framework

A modular, production-oriented framework for evaluating language models. No dependency on lm-eval-harness — every component hand-written for full transparency.

## Architecture

```
TaskSuite (built-in datasets)
    │
    ├── instruction_following (24 samples)
    │     ├── format_json (5)
    │     ├── format_bullets (5)
    │     ├── length_constraint (5)
    │     ├── content_constraint (5)
    │     └── case_constraint (4)
    │
    ├── hallucination (10 samples)
    │     └── grounded_qa (5 answerable + 5 unanswerable)
    │
    └── reasoning (15 samples)
          ├── arithmetic (10)
          └── logic (5)

EvalRunner
    │
    ├── HFModelProvider (auto device: MPS > CUDA > CPU)
    │     └── Tracks: latency, TTFT, tokens/sec, memory
    │
    ├── Scorers (per-subcategory)
    │     ├── ExactMatchScorer
    │     ├── FormatComplianceScorer (JSON, bullets, case)
    │     ├── LengthComplianceScorer
    │     ├── ContentComplianceScorer
    │     ├── GroundednessScorer (hallucination)
    │     └── SimilarityScorer (semantic, optional)
    │
    └── Statistical Analysis
          ├── Bootstrap CI (95%)
          └── Paired Bootstrap Test (significance)

Report Generator
    ├── Overall scores with CI
    ├── Category breakdown (grouped bar)
    ├── Subcategory heatmap
    ├── Latency vs accuracy scatter
    ├── Significance matrix
    └── Error analysis (worst samples)
```

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook demo_eval.ipynb
```

## Recommended Models for M3 Max

| Model | Params | VRAM | Notes |
|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | 0.5B | ~1 GB | Fast baseline |
| Qwen/Qwen2.5-1.5B-Instruct | 1.5B | ~3 GB | Good balance |
| microsoft/Phi-3-mini-4k-instruct | 3.8B | ~8 GB | Strong reasoning |
| meta-llama/Llama-3.2-1B-Instruct | 1B | ~2 GB | Meta's compact model |

## Design Philosophy

1. **Transparency over convenience** — No hidden abstractions. Every scorer is a simple class with a `score()` method.
2. **Statistical rigor** — Bootstrap CI on every metric. Paired significance tests for model comparison. No "Model A beats Model B" without p-values.
3. **Modularity** — Swap any component independently. Add custom tasks, scorers, or model providers.
