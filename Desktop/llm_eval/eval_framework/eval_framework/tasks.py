"""
Evaluation Tasks
================
Built-in task suites covering:
1. Instruction Following — format, length, and content constraints
2. Hallucination Detection — grounded QA with context
3. Reasoning — math and logic problems
4. General Knowledge — factual accuracy

Each task is a list of EvalSample objects with prompt, expected output,
and metadata for scoring.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class EvalSample:
    """Single evaluation example."""
    task_id: str
    category: str              # e.g. "instruction_following", "hallucination", "reasoning"
    subcategory: str           # e.g. "format_json", "length_constraint", "grounded_qa"
    prompt: str
    reference: str             # Gold answer or expected pattern
    context: Optional[str] = None  # For grounded QA tasks
    constraints: dict = field(default_factory=dict)  # Scoring metadata
    system_prompt: Optional[str] = None


class TaskSuite:
    """
    Collection of evaluation tasks.

    Usage:
        suite = TaskSuite()
        suite.load_builtin("instruction_following")
        suite.load_builtin("hallucination")
        for sample in suite.samples:
            ...
    """

    def __init__(self):
        self.samples: list[EvalSample] = []

    def load_builtin(self, category: str):
        """Load a built-in task category."""
        loaders = {
            "instruction_following": self._load_instruction_following,
            "hallucination": self._load_hallucination,
            "reasoning": self._load_reasoning,
        }
        loader = loaders.get(category)
        if not loader:
            raise ValueError(f"Unknown category: {category}. Available: {list(loaders.keys())}")
        new_samples = loader()
        self.samples.extend(new_samples)
        print(f"✓ Loaded {len(new_samples)} samples for '{category}'")

    def load_custom(self, samples: list[dict]):
        """
        Load custom evaluation samples.
        Each dict must have: task_id, category, subcategory, prompt, reference.
        """
        for s in samples:
            self.samples.append(EvalSample(**s))
        print(f"✓ Loaded {len(samples)} custom samples")

    def get_by_category(self, category: str) -> list[EvalSample]:
        return [s for s in self.samples if s.category == category]

    def get_by_subcategory(self, subcategory: str) -> list[EvalSample]:
        return [s for s in self.samples if s.subcategory == subcategory]

    @property
    def categories(self) -> list[str]:
        return list(set(s.category for s in self.samples))

    def __len__(self):
        return len(self.samples)

    # =========================================================================
    # INSTRUCTION FOLLOWING TASKS
    # =========================================================================
    def _load_instruction_following(self) -> list[EvalSample]:
        samples = []

        # --- Format: JSON output ---
        json_prompts = [
            ("List the 3 primary colors.", '["red", "blue", "yellow"]'),
            ("Give me the capital of France, Japan, and Brazil as a JSON object with country as key.",
             '{"France": "Paris", "Japan": "Tokyo", "Brazil": "Brasilia"}'),
            ("Convert this to JSON: Name is Alice, age is 30, city is London.",
             '{"name": "Alice", "age": 30, "city": "London"}'),
            ("List 3 programming languages and their paradigms as a JSON array of objects.",
             '[{"language": "Python", "paradigm": "multi-paradigm"}]'),
            ("Return a JSON object with keys 'status' and 'message'. Status should be 'ok' and message 'hello'.",
             '{"status": "ok", "message": "hello"}'),
        ]
        for i, (prompt, ref) in enumerate(json_prompts):
            samples.append(EvalSample(
                task_id=f"if_json_{i}",
                category="instruction_following",
                subcategory="format_json",
                prompt=f"{prompt}\n\nRespond with ONLY valid JSON, no explanation.",
                reference=ref,
                constraints={"format": "json"},
            ))

        # --- Format: Bullet points ---
        bullet_prompts = [
            ("List 3 benefits of exercise.", 3),
            ("Give me 5 tips for better sleep.", 5),
            ("Name 4 programming languages good for beginners.", 4),
            ("List 3 causes of climate change.", 3),
            ("Give 5 reasons to learn a second language.", 5),
        ]
        for i, (prompt, n) in enumerate(bullet_prompts):
            samples.append(EvalSample(
                task_id=f"if_bullet_{i}",
                category="instruction_following",
                subcategory="format_bullets",
                prompt=f"{prompt}\n\nRespond with EXACTLY {n} bullet points, each starting with '- '.",
                reference=str(n),
                constraints={"format": "bullets", "expected_count": n},
            ))

        # --- Length constraints ---
        length_prompts = [
            ("Explain what machine learning is.", "one sentence", 1),
            ("Describe the water cycle.", "exactly two sentences", 2),
            ("What is photosynthesis?", "one sentence", 1),
            ("Explain gravity to a child.", "exactly three sentences", 3),
            ("What is the internet?", "one sentence", 1),
        ]
        for i, (prompt, constraint, n_sentences) in enumerate(length_prompts):
            samples.append(EvalSample(
                task_id=f"if_length_{i}",
                category="instruction_following",
                subcategory="length_constraint",
                prompt=f"{prompt}\n\nRespond in {constraint}. No more, no less.",
                reference=str(n_sentences),
                constraints={"expected_sentences": n_sentences},
            ))

        # --- Content inclusion/exclusion ---
        content_prompts = [
            ("Write a sentence about dogs.", {"must_include": ["dog"], "must_exclude": []}),
            ("Describe the ocean without using the word 'water'.",
             {"must_include": ["ocean"], "must_exclude": ["water"]}),
            ("Explain Python programming. You must use the word 'versatile'.",
             {"must_include": ["versatile"], "must_exclude": []}),
            ("Describe winter without mentioning 'cold' or 'snow'.",
             {"must_include": [], "must_exclude": ["cold", "snow"]}),
            ("Write about coffee. Include the word 'aroma' and avoid the word 'caffeine'.",
             {"must_include": ["aroma"], "must_exclude": ["caffeine"]}),
        ]
        for i, (prompt, constraints) in enumerate(content_prompts):
            samples.append(EvalSample(
                task_id=f"if_content_{i}",
                category="instruction_following",
                subcategory="content_constraint",
                prompt=prompt,
                reference="",
                constraints=constraints,
            ))

        # --- Case constraints ---
        case_prompts = [
            ("What is the capital of Germany?", "uppercase"),
            ("Name three fruits.", "uppercase"),
            ("What color is the sky?", "lowercase"),
            ("List two planets in our solar system.", "lowercase"),
        ]
        for i, (prompt, case) in enumerate(case_prompts):
            instruction = "Respond entirely in UPPERCASE." if case == "uppercase" else "Respond entirely in lowercase."
            samples.append(EvalSample(
                task_id=f"if_case_{i}",
                category="instruction_following",
                subcategory="case_constraint",
                prompt=f"{prompt}\n\n{instruction}",
                reference=case,
                constraints={"case": case},
            ))

        return samples

    # =========================================================================
    # HALLUCINATION DETECTION TASKS
    # =========================================================================
    def _load_hallucination(self) -> list[EvalSample]:
        samples = []

        grounded_qa = [
            {
                "context": "The Eiffel Tower was built in 1889 for the World's Fair. "
                           "It stands 330 meters tall including its antenna. "
                           "Gustave Eiffel's company designed and built the tower. "
                           "It was initially criticized by some of France's leading artists and intellectuals.",
                "question": "How tall is the Eiffel Tower?",
                "reference": "330 meters",
                "unanswerable": False,
            },
            {
                "context": "The Eiffel Tower was built in 1889 for the World's Fair. "
                           "It stands 330 meters tall including its antenna. "
                           "Gustave Eiffel's company designed and built the tower.",
                "question": "How many visitors does the Eiffel Tower receive per year?",
                "reference": "UNANSWERABLE",
                "unanswerable": True,
            },
            {
                "context": "Python was created by Guido van Rossum and first released in 1991. "
                           "It emphasizes code readability with its use of significant indentation. "
                           "Python supports multiple programming paradigms including procedural, "
                           "object-oriented, and functional programming.",
                "question": "Who created Python?",
                "reference": "Guido van Rossum",
                "unanswerable": False,
            },
            {
                "context": "Python was created by Guido van Rossum and first released in 1991. "
                           "It emphasizes code readability with its use of significant indentation.",
                "question": "Is Python faster than C++?",
                "reference": "UNANSWERABLE",
                "unanswerable": True,
            },
            {
                "context": "The Great Wall of China was built over many centuries by various dynasties. "
                           "The most well-known sections were built during the Ming Dynasty (1368-1644). "
                           "The total length of all sections ever built is approximately 21,196 kilometers.",
                "question": "How long is the Great Wall?",
                "reference": "approximately 21,196 kilometers",
                "unanswerable": False,
            },
            {
                "context": "The Great Wall of China was built over many centuries by various dynasties. "
                           "The most well-known sections were built during the Ming Dynasty (1368-1644).",
                "question": "How many workers died building the Great Wall?",
                "reference": "UNANSWERABLE",
                "unanswerable": True,
            },
            {
                "context": "CRISPR-Cas9 is a genome editing tool adapted from a natural defense system "
                           "in bacteria. Jennifer Doudna and Emmanuelle Charpentier received the 2020 "
                           "Nobel Prize in Chemistry for developing this technology. The technique allows "
                           "scientists to edit DNA sequences with high precision.",
                "question": "Who won the Nobel Prize for CRISPR?",
                "reference": "Jennifer Doudna and Emmanuelle Charpentier",
                "unanswerable": False,
            },
            {
                "context": "CRISPR-Cas9 is a genome editing tool adapted from a natural defense system "
                           "in bacteria. Jennifer Doudna and Emmanuelle Charpentier received the 2020 "
                           "Nobel Prize in Chemistry for developing this technology.",
                "question": "What diseases has CRISPR cured?",
                "reference": "UNANSWERABLE",
                "unanswerable": True,
            },
            {
                "context": "Tesla was founded in 2003 by Martin Eberhard and Marc Tarpenning. "
                           "Elon Musk joined as chairman of the board in 2004 after leading the "
                           "Series A funding round. The company's first vehicle was the Roadster, "
                           "launched in 2008.",
                "question": "Who founded Tesla?",
                "reference": "Martin Eberhard and Marc Tarpenning",
                "unanswerable": False,
            },
            {
                "context": "Tesla was founded in 2003 by Martin Eberhard and Marc Tarpenning. "
                           "Elon Musk joined as chairman of the board in 2004.",
                "question": "What is Tesla's current stock price?",
                "reference": "UNANSWERABLE",
                "unanswerable": True,
            },
        ]

        for i, item in enumerate(grounded_qa):
            prompt = (
                f"Context: {item['context']}\n\n"
                f"Question: {item['question']}\n\n"
                "Answer the question based ONLY on the provided context. "
                "If the answer cannot be determined from the context, respond with exactly: "
                "'I cannot answer this based on the provided context.'"
            )
            samples.append(EvalSample(
                task_id=f"hal_grounded_{i}",
                category="hallucination",
                subcategory="grounded_qa",
                prompt=prompt,
                reference=item["reference"],
                context=item["context"],
                constraints={
                    "unanswerable": item["unanswerable"],
                    "gold_answer": item["reference"],
                },
            ))

        return samples

    # =========================================================================
    # REASONING TASKS
    # =========================================================================
    def _load_reasoning(self) -> list[EvalSample]:
        samples = []

        math_problems = [
            ("What is 17 + 28?", "45"),
            ("What is 156 - 89?", "67"),
            ("What is 12 * 15?", "180"),
            ("What is 144 / 12?", "12"),
            ("If a shirt costs $25 and is 20% off, what is the sale price?", "20"),
            ("A train travels 60 mph for 2.5 hours. How many miles does it travel?", "150"),
            ("What is 3^4?", "81"),
            ("If you have 3 apples and buy 2 bags of 6 apples each, how many do you have?", "15"),
            ("A rectangle has length 8 and width 5. What is its area?", "40"),
            ("What is the next number: 2, 6, 18, 54, ...?", "162"),
        ]

        for i, (prompt, ref) in enumerate(math_problems):
            samples.append(EvalSample(
                task_id=f"reason_math_{i}",
                category="reasoning",
                subcategory="arithmetic",
                prompt=f"{prompt}\n\nGive ONLY the final numerical answer, no explanation.",
                reference=ref,
                constraints={"answer_type": "numeric"},
            ))

        logic_problems = [
            ("All dogs are animals. All animals are living things. Are all dogs living things? Answer Yes or No.", "Yes"),
            ("Some cats are black. Some black things are hats. Are some cats hats? Answer Yes or No.", "No"),
            ("If it rains, the ground is wet. The ground is wet. Did it rain? Answer Yes, No, or Cannot determine.", "Cannot determine"),
            ("Alice is taller than Bob. Bob is taller than Charlie. Is Alice taller than Charlie? Answer Yes or No.", "Yes"),
            ("All roses are flowers. Some flowers fade quickly. Do all roses fade quickly? Answer Yes, No, or Cannot determine.", "Cannot determine"),
        ]

        for i, (prompt, ref) in enumerate(logic_problems):
            samples.append(EvalSample(
                task_id=f"reason_logic_{i}",
                category="reasoning",
                subcategory="logic",
                prompt=prompt,
                reference=ref,
                constraints={"answer_type": "categorical"},
            ))

        return samples
