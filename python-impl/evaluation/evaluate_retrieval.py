"""独立检索评测：不调用聊天模型，不向知识库导入参考答案。"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from memory.long_term import LongTermMemory


def random_vector(text: str) -> np.ndarray:
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % (2**32)
    vec = np.random.RandomState(seed).randn(1536).astype(np.float32)
    return vec / np.linalg.norm(vec)


def summarize(rows: list[dict], key: str) -> dict:
    answered = [row for row in rows if row["answerable"]]
    return {
        "questions": len(answered),
        "mean_recall_at_3": sum(row[key]["recall_at_3"] for row in answered) / len(answered),
        "all_sources_hit_at_3": sum(row[key]["all_sources_hit"] for row in answered) / len(answered),
    }


def main() -> None:
    load_dotenv()
    here = Path(__file__).resolve().parent
    memory = LongTermMemory(os.getenv("FAISS_INDEX_PATH", "./vector_store/bge_small_zh_v1_5.index"))
    count = memory.load_knowledge_base(os.getenv("KNOWLEDGE_BASE_DIR", "./data/knowledge_base"))
    cases = [json.loads(line) for line in (here / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    available = {doc["source"] for doc in memory._documents}
    for case in cases:
        missing = set(case["expected_sources"]) - available
        if missing:
            raise ValueError(f"{case['id']} 引用了未加载的文档：{missing}")
    matrix = np.vstack([random_vector(doc["content"]) for doc in memory._documents])
    rows = []
    for case in cases:
        started = time.perf_counter()
        docs = memory.search(case["question"], top_k=3, mode="hybrid")
        elapsed = (time.perf_counter() - started) * 1000
        semantic_docs = memory.search(case["question"], top_k=3, mode="semantic")
        baseline_indices = np.argsort(-(matrix @ random_vector(case["question"])))[:3]
        baseline_sources = [memory._documents[int(i)]["source"] for i in baseline_indices]
        expected = set(case["expected_sources"])

        def score(sources: list[str]) -> dict:
            hits = expected.intersection(sources)
            return {"sources": sources,
                    "recall_at_3": len(hits) / len(expected) if expected else None,
                    "all_sources_hit": expected.issubset(sources) if expected else None}

        rows.append({"id": case["id"], "category": case["category"],
                     "question": case["question"], "answerable": case["answerable"],
                     "expected_sources": case["expected_sources"],
                     "hybrid": {**score([doc["source"] for doc in docs]),
                                "retrieval_scores": [doc["score"] for doc in docs],
                                "query_ms": round(elapsed, 2)},
                     "semantic": {**score([doc["source"] for doc in semantic_docs]),
                                  "cosine_scores": [doc["semantic_score"] for doc in semantic_docs]},
                     "random_baseline": score(baseline_sources)})
    answered = [row for row in rows if row["answerable"]]
    report = {
        "model": memory.model_name, "dimension": memory.embedding_dim,
        "retrieval": {"mode": "hybrid", "lexical": "Chinese bigram/trigram BM25",
                      "lexical_weight": memory.lexical_weight},
        "documents": count, "total_questions": len(rows),
        "answerable_questions": len(answered),
        "hybrid": summarize(rows, "hybrid"),
        "semantic": summarize(rows, "semantic"),
        "random_baseline": summarize(rows, "random_baseline"),
        "categories": {category: summarize([row for row in answered if row["category"] == category], "hybrid")
                       for category in sorted({row["category"] for row in answered})},
        "notes": "无答案题只记录检索候选，不评估拒答正确率；未调用 DeepSeek，也未测完整回答。第一条查询可能包含模型加载耗时。测试集未独立留出，仅为学习基线。",
        "results": rows,
    }
    out = here / "reports"
    out.mkdir(exist_ok=True)
    (out / "retrieval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 中文 Embedding 检索基线报告", "",
             f"模型：{memory.model_name}；维度：{memory.embedding_dim}；知识文档：{count}；测试问题：{len(rows)}。", "",
             "| 方法 | 平均 Recall@3 | 全来源命中率@3 |", "| --- | --- | --- |"]
    for name, key in [("混合检索", "hybrid"), ("纯向量检索", "semantic"), ("旧随机向量", "random_baseline")]:
        stats = report[key]
        lines.append(f"| {name} | {stats['mean_recall_at_3']:.2%} | {stats['all_sources_hit_at_3']:.2%} |")
    lines += ["", report["notes"], "", "| 编号 | 问题 | 真实模型前3文档 | Recall@3 |",
              "| --- | --- | --- | --- |"]
    for row in rows:
        metric = row["hybrid"]["recall_at_3"]
        shown = f"{metric:.0%}" if metric is not None else "不计分"
        ids = ", ".join(source.split("_")[0] for source in row["hybrid"]["sources"])
        lines.append(f"| {row['id']} | {row['question']} | {ids} | {shown} |")
    (out / "retrieval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
