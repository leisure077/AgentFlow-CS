"""
长期记忆 — 基于向量数据库的持久化记忆
存储用户画像、历史工单、知识库文档等需要持久化的信息。
支持语义相似度检索，用于RAG知识检索Agent。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None


class LongTermMemory:
    """
    长期记忆：基于FAISS的向量检索。

    特点：
    - 向量化存储，支持语义相似度检索
    - 持久化到磁盘，跨会话保持
    - 支持增量更新和批量导入
    - 生产环境可切换为Milvus/Pinecone

    文档分块策略：
    - 固定长度分块 (512 tokens) + 重叠窗口 (128 tokens)
    - 按段落自然分割优先
    """

    def __init__(
        self,
        index_path: str = "./vector_store/bge_small_zh_v1_5.index",
        embedding_dim: int | None = None,
    ):
        self.index_path = Path(index_path)
        from fastembed import TextEmbedding

        self.model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
        models = {item["model"]: item for item in TextEmbedding.list_supported_models()}
        if self.model_name not in models:
            raise ValueError(f"FastEmbed 不支持模型：{self.model_name}")
        self.embedding_dim = int(models[self.model_name]["dim"])
        if embedding_dim is not None and embedding_dim != self.embedding_dim:
            raise ValueError("索引维度必须与 Embedding 模型一致")
        self.cache_dir = os.getenv("EMBEDDING_CACHE_DIR", "./model_cache")
        self.query_prefix = os.getenv("EMBEDDING_QUERY_PREFIX", "为这个句子生成表示以用于检索相关文章：")
        self.retrieval_mode = os.getenv("RETRIEVAL_MODE", "hybrid")
        self.lexical_weight = float(os.getenv("HYBRID_LEXICAL_WEIGHT", "0.15"))
        if self.lexical_weight < 0:
            raise ValueError("HYBRID_LEXICAL_WEIGHT 不能为负数")
        self._model = None
        self._model_lock = threading.Lock()
        self._kb_fingerprint = None
        self._documents: list[dict[str, Any]] = []
        self._index = None
        self._init_index()

    def _init_index(self):
        """初始化FAISS索引"""
        if faiss is None:
            raise RuntimeError("真实向量检索需要安装 faiss-cpu")
        self._index = faiss.IndexFlatIP(self.embedding_dim)
        metadata_path = self.index_path.with_suffix(".meta.json")
        if self.index_path.exists() and metadata_path.exists():
            try:
                with metadata_path.open(encoding="utf-8") as f:
                    metadata = json.load(f)
                if not isinstance(metadata, dict) or metadata.get("embedding") != self._embedding_signature():
                    raise ValueError("旧索引使用了不同模型或随机向量，需要重建")
                index = faiss.read_index(str(self.index_path))
                documents = metadata["documents"]
                if index.d != self.embedding_dim or index.ntotal != len(documents):
                    raise ValueError("索引维度或文档数量与元数据不一致")
                self._index = index
                self._documents = documents
                self._kb_fingerprint = metadata.get("kb_fingerprint")
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                logging.getLogger(__name__).warning("重建知识索引：%s", exc)

    def _embedding_signature(self) -> dict:
        return {"provider": "fastembed", "model": self.model_name,
                "dimension": self.embedding_dim, "query_prefix": self.query_prefix,
                "normalization": "l2", "version": 1}

    def _encode(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        from fastembed import TextEmbedding

        with self._model_lock:
            if self._model is None:
                self._model = TextEmbedding(
                    model_name=self.model_name, cache_dir=self.cache_dir,
                    threads=int(os.getenv("EMBEDDING_THREADS", "2")),
                    providers=["CPUExecutionProvider"],
                    **({"specific_model_path": os.environ["EMBEDDING_MODEL_PATH"]}
                       if os.getenv("EMBEDDING_MODEL_PATH") else {}),
                )
            inputs = [self.query_prefix + text for text in texts] if query else texts
            vectors = np.asarray(list(self._model.embed(inputs, batch_size=32)), dtype=np.float32)
        if vectors.shape != (len(texts), self.embedding_dim) or not np.isfinite(vectors).all():
            raise ValueError("Embedding 输出维度错误或包含非有限值")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Embedding 输出了零向量")
        return np.ascontiguousarray(vectors / norms, dtype=np.float32)

    def add_document(self, content: str, source: str = "", metadata: dict | None = None) -> str:
        """添加文档到向量库"""
        doc_id = hashlib.md5(content.encode()).hexdigest()[:12]

        doc = {
            "id": doc_id,
            "content": content,
            "source": source,
            "metadata": metadata or {},
        }
        embedding = self._encode([content])
        self._index.add(embedding)
        self._documents.append(doc)
        self._kb_fingerprint = None

        return doc_id

    def add_documents_batch(self, documents: list[dict]) -> list[str]:
        """批量添加文档"""
        doc_ids = []
        for doc in documents:
            doc_id = self.add_document(
                content=doc.get("content", ""),
                source=doc.get("source", ""),
                metadata=doc.get("metadata", {}),
            )
            doc_ids.append(doc_id)
        return doc_ids

    @staticmethod
    def _lexical_tokens(text: str) -> list[str]:
        """提取英文词和中文二/三元组，避免为小型知识库增加分词依赖。"""
        text = text.lower()
        tokens = re.findall(r"[a-z0-9]+", text)
        for sequence in re.findall(r"[\u4e00-\u9fff]+", text):
            if len(sequence) == 1:
                tokens.append(sequence)
            else:
                tokens.extend(sequence[i:i + 2] for i in range(len(sequence) - 1))
                tokens.extend(sequence[i:i + 3] for i in range(len(sequence) - 2))
        return tokens

    def _lexical_scores(self, query: str) -> list[float]:
        """在当前文档上计算轻量 BM25 分数。"""
        corpus = [self._lexical_tokens(doc["content"]) for doc in self._documents]
        query_terms = Counter(self._lexical_tokens(query))
        document_frequency = Counter(term for tokens in corpus for term in set(tokens))
        avg_length = sum(map(len, corpus)) / len(corpus)
        scores = []
        for tokens in corpus:
            frequencies = Counter(tokens)
            length_norm = 1 - 0.75 + 0.75 * len(tokens) / avg_length
            score = 0.0
            for term, query_frequency in query_terms.items():
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                inverse_frequency = math.log(1 + (len(corpus) - document_frequency[term] + 0.5) /
                                             (document_frequency[term] + 0.5))
                score += query_frequency * inverse_frequency * frequency * 2.2 / (frequency + 1.2 * length_norm)
            scores.append(score)
        return scores

    def search(self, query: str, top_k: int = 5, mode: str | None = None) -> list[dict]:
        """执行语义检索，或融合余弦相似度与归一化中文 BM25 分数。"""
        if not self._documents or top_k <= 0:
            return []

        query_vec = self._encode([query], query=True)
        semantic_scores, indices = self._index.search(query_vec, len(self._documents))
        semantic_by_index = {int(index): float(score) for score, index in zip(semantic_scores[0], indices[0])}
        selected_mode = mode or self.retrieval_mode
        if selected_mode not in {"semantic", "hybrid"}:
            raise ValueError(f"不支持的检索模式：{selected_mode}")

        lexical_scores = self._lexical_scores(query)
        lexical_maximum = max(lexical_scores) or 1.0
        if selected_mode == "semantic":
            ranked_indices = [int(index) for index in indices[0]]
        else:
            ranked_indices = sorted(
                range(len(self._documents)),
                key=lambda index: semantic_by_index[index] +
                self.lexical_weight * lexical_scores[index] / lexical_maximum,
                reverse=True,
            )

        results = []
        for idx in ranked_indices[:min(top_k, len(self._documents))]:
            doc = self._documents[idx].copy()
            doc["score"] = (semantic_by_index[idx] if selected_mode == "semantic" else
                            semantic_by_index[idx] +
                            self.lexical_weight * lexical_scores[idx] / lexical_maximum)
            doc["semantic_score"] = semantic_by_index[idx]
            doc["lexical_score"] = lexical_scores[idx]
            results.append(doc)

        return results

    def save(self):
        """持久化索引到磁盘"""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        if self._index is not None:
            faiss.write_index(self._index, str(self.index_path))

        metadata_path = self.index_path.with_suffix(".meta.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump({"embedding": self._embedding_signature(),
                       "kb_fingerprint": self._kb_fingerprint,
                       "documents": self._documents}, f, ensure_ascii=False, indent=2)

    def load_knowledge_base(self, kb_dir: str) -> int:
        """从目录批量加载知识库文档"""
        kb_path = Path(kb_dir)
        if not kb_path.is_dir():
            raise FileNotFoundError(f"知识库目录不存在：{kb_path}")

        documents = []
        for file_path in sorted(kb_path.glob("**/*.txt")):
            content = file_path.read_text(encoding="utf-8")
            if not content.strip():
                continue
            chunks = self._chunk_text(content)
            for chunk in chunks:
                documents.append({"id": hashlib.sha256((file_path.name + chunk).encode()).hexdigest()[:16],
                                  "content": chunk, "source": file_path.name,
                                  "metadata": {"file": file_path.relative_to(kb_path).as_posix()}})
        if not documents:
            raise ValueError("知识库没有可用的非空 txt 文档")
        fingerprint = hashlib.sha256(json.dumps(documents, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if fingerprint == self._kb_fingerprint:
            return len(self._documents)
        vectors = self._encode([doc["content"] for doc in documents])
        new_index = faiss.IndexFlatIP(self.embedding_dim)
        new_index.add(vectors)
        self._index = new_index
        self._documents = documents
        self._kb_fingerprint = fingerprint
        self.save()
        return len(documents)

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 128) -> list[str]:
        """
        文本分块：固定长度 + 重叠窗口。
        优先按段落分割，段落过长则按句子分割。
        """
        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) <= chunk_size:
                current_chunk += para + "\n\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                    current_chunk = overlap_text + para + "\n\n"
                else:
                    sentences = para.replace("。", "。\n").replace(".", ".\n").split("\n")
                    for sentence in sentences:
                        sentence = sentence.strip()
                        if not sentence:
                            continue
                        if len(current_chunk) + len(sentence) <= chunk_size:
                            current_chunk += sentence
                        else:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sentence

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks if chunks else [text[:chunk_size]]
