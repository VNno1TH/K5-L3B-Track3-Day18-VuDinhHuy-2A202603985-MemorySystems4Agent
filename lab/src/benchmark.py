from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

# Ensure `lab/src` is importable when running `python lab/src/benchmark.py` directly.
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agent_advanced import AdvancedAgent  # noqa: E402
from agent_baseline import BaselineAgent  # noqa: E402
from config import load_config  # noqa: E402


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in [0, 5] for offline mode.

    Formula:
    - 4.0 * recall_points(answer, expected)
    - +1.0 if non-empty, <= 400 chars, and not a fallback "chưa có thông tin" message
      (+0.5 if non-empty and > 400 chars without fallback; +0.0 if fallback/empty)
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0
    score = 4.0 * recall_points(cleaned, expected)
    if "chưa có thông tin" not in _norm(cleaned):
        score += 1.0 if len(cleaned) <= 400 else 0.5
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using fresh recall threads."""

    users = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    before_sizes = {u: agent.memory_file_size(u) for u in users}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        conv_id = str(conv["id"])
        user_id = str(conv["user_id"])
        train_thread = f"train::{conv_id}"
        threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for idx, rq in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"recall::{conv_id}::{idx}"
            threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, rq["question"])
            answer = str(result.get("response", ""))
            expected = list(rq.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(t) for t in threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in threads)
    compactions = sum(agent.compaction_count(t) for t in threads)
    memory_growth_bytes = sum(agent.memory_file_size(u) - before_sizes[u] for u in users)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.4f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    suites = [
        ("Standard Benchmark (10 conversations / 101 turns / 14 recall)", load_conversations(config.data_dir / "conversations.json")),
        ("Long-Context Stress Benchmark (1 conversation / 16 turns / 3 recall)", load_conversations(config.data_dir / "advanced_long_context.json")),
    ]

    for title, conversations in suites:
        with tempfile.TemporaryDirectory() as tmp:
            suite_cfg = replace(config, state_dir=Path(tmp))
            baseline = BaselineAgent(suite_cfg, force_offline=True)
            advanced = AdvancedAgent(suite_cfg, force_offline=True)
            rows = [
                run_agent_benchmark("Baseline", baseline, conversations, suite_cfg),
                run_agent_benchmark("Advanced", advanced, conversations, suite_cfg),
            ]
        print(f"## {title}\n")
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
