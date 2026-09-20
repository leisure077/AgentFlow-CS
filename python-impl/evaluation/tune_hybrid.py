"""在开发测试集上比较语义分数与 BM25 分数的融合权重。"""
from __future__ import annotations

import json
import os
from pathlib import Path

from memory.long_term import LongTermMemory


def main() -> None:
    here = Path(__file__).resolve().parent
    cases = [json.loads(line) for line in (here / "questions.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    cases = [case for case in cases if case["answerable"]]
    memory = LongTermMemory(os.environ.get("FAISS_INDEX_PATH", "./vector_store/bge_small_zh_v1_5.index"))
    cached = []
    for case in cases:
        semantic_docs = memory.search(case["question"], top_k=len(memory._documents), mode="semantic")
        semantic = {doc["source"]: doc["semantic_score"] for doc in semantic_docs}
        lexical_values = memory._lexical_scores(case["question"])
        maximum = max(lexical_values) or 1.0
        lexical = {doc["source"]: lexical_values[index] / maximum
                   for index, doc in enumerate(memory._documents)}
        cached.append((case, semantic, lexical))

    for weight in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        recalls = []
        failures = []
        for case, semantic, lexical in cached:
            ranked = sorted(semantic, key=lambda source: semantic[source] + weight * lexical[source], reverse=True)[:3]
            expected = set(case["expected_sources"])
            recall = len(expected.intersection(ranked)) / len(expected)
            recalls.append(recall)
            if recall < 1:
                failures.append(case["id"])
        print(f"weight={weight:.2f} mean_recall@3={sum(recalls)/len(recalls):.2%} "
              f"all_sources@3={sum(value == 1 for value in recalls)/len(recalls):.2%} failures={failures}")


if __name__ == "__main__":
    main()
