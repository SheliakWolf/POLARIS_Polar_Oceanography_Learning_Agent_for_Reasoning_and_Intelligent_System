# 凌泽（POLARIS）

POLARIS - Polar Oceanology Learning Agent for Reasoning & Intelligent System
「凌泽」，面向极地海洋学的科研智能体。

本项目由中国海洋大学极地海洋过程与全球海洋变化重点实验室构建，旨在提供一个面向极地海洋学的可拓展的“一站式”的半自动科研助理平台框架。

## 文献检索

以“罗斯海 CTD 盐度”为例，M5 会区分“文中同时提到 CTD 和盐度”和“有证据支持用 CTD 观测盐度”。检索页把证据和待核线索分开显示。打开原文时，程序会检查转写文件指纹和引文行号，避免在转写更新后引用错行。

| 入口 | 核心代码 | 工作方式 |
| --- | --- | --- |
| M5 本地检索 | [查询解析与排序](app/m5_engine.js) | 识别方法、研究对象、海区、判据和关系类型 |
| 联合检索 | [候选合并与证据核对](app/literature.py) · [检索页](app/pages/search.py) | 保留 RAG 重排顺序，标出共同命中，最多补充 10 篇带证据的 M5 候选 |
| 问文献 | [材料组织](app/qa_sources.py) | 为回答附上可核对的原文片段，M5 不可用时沿用 RAG |
| Agent API | [FastAPI 接口](agent_api.py) | 先用 `/tools/search_m5` 检索，再用 `/tools/paper/{paper_id}/context` 回查上下文 |

## 无需论文库的测试

安装 Node.js 后，在仓库根目录运行以下命令。测试在内存中构造示例，可查看 M5 输入结构和排序规则，无需密钥或云服务。

```sh
node --test scripts/test_m5_core.js
```

## 运行完整应用

1. 用 Python 3.11 或 3.12 运行 `python -m pip install -r requirements.txt`。M5 还需在 PATH 中找到 `node`。
2. 将 `keys.json.example` 复制为 `keys.json`，按需配置云服务。身份配置 `users.json` 的格式见 [identity.py](identity.py)。云检索、重排和问答可能产生费用。
3. 准备下列本地数据后，用 `streamlit run app/app.py` 启动页面，或用 `python agent_api.py` 启动本机接口。交互文档位于 `http://127.0.0.1:8732/docs`。接口未内置鉴权，请仅在可信环境下运行。
4. **（重要）由于上游数据政策限制，我们无法在GitHub上提供所有具体数据，部分缺失的依赖文件（如catalog.json等）需要您自行构建。如有需求完整项目，欢迎联系项目作者。**

### 需要自行准备的数据

- 书目与转写使用 `data/catalog.json` 和 `data/database/`，向量和书目记录使用 `data/index/faiss.index`、`data/index/records.json`。
- M5 使用 `data/m5/library.json`。此处提供检索引擎和示例结构，完整语料加工流程与生成的快照不随仓库分发。
- 术语查询使用 `data/terms/name.json`。检索页另可读取 `data/m5/term_names.json` 展示中文名、全称、别名与缩写。[展示词表脚本](scripts/build_search_terms.py) 依赖自行准备的审核词表和快照。

## 许可

本版采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)。第 2 条列明对 Anthropic、关联方及相关用途的限制和独立用户的适用范围。此前按 [Apache License 2.0](https://github.com/SheliakWolf/POLARIS_Polar_Oceanography_Learning_Agent_for_Reasoning_and_Intelligent_System/blob/1c8669770422a2057eaf1d1265b998ab61ccd17a/LICENSE) 发布的版本保留原许可。

---

> 本项目的构建过程中使用了 AI 辅助（DeepSeek-v4-Pro-0813、DeepSeek-v4.1-flash-1017、GPT-6.2 Astra、GPT-6.3 Astra）。
