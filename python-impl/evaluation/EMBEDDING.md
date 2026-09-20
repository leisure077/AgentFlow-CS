# 免费中文 Embedding 配置

模型为 `BAAI/bge-small-zh-v1.5`，使用 FastEmbed + ONNX Runtime CPU 推理，512 维，模型文件约 90 MB，无需 Embedding API 密钥或 GPU。首次启动会从模型发布源下载，以后读取 `model_cache` 缓存。DeepSeek 仍负责路由、查询改写、重排序、回答与合规检查，相关调用按原服务计费。

参考：<https://huggingface.co/BAAI/bge-small-zh-v1.5>、<https://github.com/qdrant/fastembed/blob/main/fastembed/text/onnx_embedding.py>。

## Docker 运行

在项目根目录执行：

```powershell
docker compose --env-file python-impl/.env up -d --build redis jaeger python-agent
```

Compose 已配置模型名称、CPU 线程数、新索引路径、知识目录，以及以下本地挂载：

- `python-impl/model_cache`：模型缓存，不能删除后再要求离线运行。
- `python-impl/vector_store`：FAISS 索引及模型签名、知识指纹元数据。
- `python-impl/data/knowledge_base`：25 条知识，只读挂载。
- `python-impl/evaluation`：测试脚本、测试数据及报告输出。

旧的三条演示知识已从启动入口移除，不与新政策混用。模型或知识变化时会重建索引；重启且知识未变化时读取已有索引，不重复插入。`.env` 和模型缓存不进入新 Docker 构建上下文。

首次下载期间接口尚未就绪，可查看日志：

```powershell
docker compose --env-file python-impl/.env logs -f python-agent
```

下载失败会明确报错，不会悄悄退回随机向量。若当前网络访问发布源失败，可下载完整 ONNX 模型目录（含模型、配置和 tokenizer），通过 `EMBEDDING_MODEL_PATH` 指定已挂载的目录；不要把原始 PyTorch 模型文件当成 ONNX 文件。`HF_ENDPOINT` 仅在明确需要并信任对应下载源时设置。

运行健康检查：<http://localhost:8000/health>，应显示模型名、512 维和 25 条知识。

## 免费检索评测

```powershell
docker compose --env-file python-impl/.env exec python-agent python -m evaluation.evaluate_retrieval
```

报告保存在 `python-impl/evaluation/reports/retrieval_report.md` 与 `.json`。42 条可回答问题评估平均 Recall@3 和全部来源命中率，并对比旧随机向量；8 条无答案题仅记录候选文档。这不调用聊天模型，不产生模型 API 费用，也不能证明完整回答正确或拒答正确。

首次纯向量检索实测：平均 Recall@3 为 94.05%，全来源命中率@3 为 90.48%。加入中文二/三元组 BM25，并用 0.15 权重与余弦相似度融合后，两项指标在当前42条可回答问题上均为100%；旧随机向量分别为19.05%和14.29%。0.15权重是使用同一开发测试集调出的结果，不能当作独立测试或生产效果，下一步应使用未参与调参的新问题复测。

如需完整问答，在 API 文档 <http://localhost:8000/docs> 测试 `/api/chat`；这会调用 DeepSeek。

## 本地 Python 运行

除原依赖外，还需安装：

```powershell
python -m pip install -r requirements-embedding.txt
```

`.env.example` 已提供本地路径配置；从 `python-impl` 目录启动即可。中文查询会加检索提示前缀，文档不加前缀，两个方向使用同一模型并 L2 归一化，以 FAISS 内积实现余弦检索。
