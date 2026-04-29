"""
Evaluation Runner
=================
Orchestrates: load model -> run inference -> score -> aggregate results.
Supports multiple models for comparison.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from eval_framework.models import HFModelProvider, GenerationResult
from eval_framework.tasks import TaskSuite, EvalSample
from eval_framework.metrics import get_scorers_for_sample


@dataclass
class SampleResult:
    """Result for a single sample on a single model."""
    task_id: str
    category: str
    subcategory: str
    prompt: str
    reference: str
    prediction: str
    score: float            # Average across all applicable scorers
    scorer_scores: dict     # Individual scorer -> score
    generation: GenerationResult  # Latency, tokens, etc.


@dataclass
class ModelResults:
    """All results for a single model."""
    model_name: str
    sample_results: list[SampleResult] = field(default_factory=list)
    total_time_s: float = 0.0

    @property
    def mean_score(self) -> float:
        if not self.sample_results:
            return 0.0
        return sum(r.score for r in self.sample_results) / len(self.sample_results)

    @property
    def mean_latency(self) -> float:
        if not self.sample_results:
            return 0.0
        return sum(r.generation.latency_s for r in self.sample_results) / len(self.sample_results)

    @property
    def mean_tps(self) -> float:
        if not self.sample_results:
            return 0.0
        return sum(r.generation.tokens_per_second for r in self.sample_results) / len(self.sample_results)

    def scores_by_category(self) -> dict[str, float]:
        """Average score per category."""
        cats = {}
        for r in self.sample_results:
            if r.category not in cats:
                cats[r.category] = []
            cats[r.category].append(r.score)
        return {k: sum(v) / len(v) for k, v in cats.items()}

    def scores_by_subcategory(self) -> dict[str, float]:
        """Average score per subcategory."""
        subs = {}
        for r in self.sample_results:
            if r.subcategory not in subs:
                subs[r.subcategory] = []
            subs[r.subcategory].append(r.score)
        return {k: sum(v) / len(v) for k, v in subs.items()}

    def get_scores_array(self) -> list[float]:
        """Raw score array for statistical analysis."""
        return [r.score for r in self.sample_results]


class EvalRunner:
    """
    Main evaluation orchestrator.

    Usage:
        runner = EvalRunner(suite)
        results_a = runner.evaluate(model_a)
        results_b = runner.evaluate(model_b)
        # Compare results_a vs results_b
    """

    def __init__(self, suite: TaskSuite, max_new_tokens: int = 256, temperature: float = 0.1):
        self.suite = suite
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def evaluate(
        self,
        provider: HFModelProvider,
        categories: Optional[list[str]] = None,
        verbose: bool = True,
    ) -> ModelResults:
        """
        Run full evaluation of a model on the task suite.

        Args:
            provider: Model to evaluate
            categories: If set, only evaluate these categories
            verbose: Print progress
        """
        model_results = ModelResults(model_name=provider.model_name)
        samples = self.suite.samples
        if categories:
            samples = [s for s in samples if s.category in categories]

        t0 = time.time()

        for i, sample in enumerate(samples):
            if verbose:
                print(f"  [{i+1}/{len(samples)}] {sample.task_id}...", end=" ", flush=True)

            # Generate
            gen_result = provider.generate(
                prompt=sample.prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                system_prompt=sample.system_prompt,
            )

            # Score
            scorers = get_scorers_for_sample(sample)
            scorer_scores = {}
            for scorer in scorers:
                name = scorer.__class__.__name__
                scorer_scores[name] = scorer.score(gen_result.text, sample)

            avg_score = sum(scorer_scores.values()) / max(len(scorer_scores), 1)

            result = SampleResult(
                task_id=sample.task_id,
                category=sample.category,
                subcategory=sample.subcategory,
                prompt=sample.prompt,
                reference=sample.reference,
                prediction=gen_result.text,
                score=avg_score,
                scorer_scores=scorer_scores,
                generation=gen_result,
            )
            model_results.sample_results.append(result)

            if verbose:
                status = "✓" if avg_score >= 0.7 else "✗"
                print(f"{status} score={avg_score:.2f} | {gen_result.tokens_per_second:.0f} tok/s")

        model_results.total_time_s = time.time() - t0

        if verbose:
            print(f"\n{'='*60}")
            print(f"Model: {provider.model_name}")
            print(f"Overall: {model_results.mean_score:.3f} | "
                  f"Latency: {model_results.mean_latency:.2f}s | "
                  f"Throughput: {model_results.mean_tps:.0f} tok/s")
            for cat, score in model_results.scores_by_category().items():
                print(f"  {cat}: {score:.3f}")
            print(f"Total time: {model_results.total_time_s:.1f}s")
            print(f"{'='*60}")

        return model_results
