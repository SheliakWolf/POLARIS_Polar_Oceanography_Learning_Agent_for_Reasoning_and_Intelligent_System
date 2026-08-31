# 凌泽（POLARIS）

POLARIS - Polar Oceanology Learning Agent for Reasoning & Intelligent System
「凌泽」，面向极地海洋学的科研智能体。

本项目由中国海洋大学极地海洋过程与全球海洋变化重点实验室构建，旨在提供一个面向极地海洋学的可拓展的“一站式”的半自动科研助理平台框架。

## 快速开始

1. 复制 `keys.json.example` 为 `keys.json`，填入你自己的 API Key（DeepSeek / 阿里云百炼 / 腾讯云 / MinerU 等）。
2. 安装依赖后运行：`streamlit run app/app.py`。
3. 数据（论文库 / 总结库 / 索引）不随本仓库分发，需自行构建或通过 rsync 从部署侧同步。
4. **（重要）由于上游数据政策限制，我们无法在GitHub上提供所有具体数据，部分缺失的依赖文件（如catalog.json等）需要您自行构建。我们强烈建议您使用AI对照docs/HANDOFF.md确认需要重建的文件。**

## 目录

- `app/`：Streamlit 多页入口
- `scripts/`：本机加工脚本（周更、入库、建索引等）
- `docs/`：设计与交接文档
- `data/`（不入库）：catalog / pdf / database / index 等

## 许可

Apache License 2.0，见 [LICENSE](LICENSE)。

---

> 本项目的构建过程中使用了 AI 辅助（DeepSeek-v4-Pro-0813）。
