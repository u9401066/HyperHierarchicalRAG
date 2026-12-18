# HyperHierarchicalRAG v2.1

> **Retrieval-First 四層認知記憶 ＋ 複雜度驅動動態多跳超圖 RAG Agent Plugin（MCP + Skill + CLI）**
>
> 通用架構、醫療實證：結合統一 SQLite 情節/超圖記憶、**複雜度驅動動態多跳擴展（Adaptive Multi-Hop）**、雙時間軸記憶鞏固，以及 [`GeoEmerge-RAG`](https://github.com/u9401066/GeoEmerge-RAG) v0.3.0 的零空間低秩校準與熵門控融合（L3），開箱即用、零外部資料庫依賴。

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![MCP v2 Compatible](https://img.shields.io/badge/MCP-v2%20Compatible-green.svg)](https://modelcontextprotocol.io/)
[![Version](https://img.shields.io/badge/version-2.1.0-brightgreen.svg)](CHANGELOG.md)

---

## 核心架構：四層認知記憶 ＋ 動態多跳（v2.1.0）

```
┌─────────────────────────────────────────────────────────────────────────┐
│             External Agent Plugin (MCP 10 Tools + SKILL.md + CLI)       │
│  recall (hop_policy="adaptive") │ ingest │ remember │ consolidate │ ... │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────┐
│                  RAGEngine v2.1 (Retrieval-First)                       │
│  Stage 1 (動態多跳): L0 BM25/Dense + L1 Adaptive Multi-Hop BFS/PPR       │
│           (分枝複雜度剪枝 + 擴散熵 + 子空間新穎度 + 跨種子橋接追蹤)        │
│  Stage 2 (熵門控融合): L3 GeoEmerge Low-Rank Calibration + Entropy Gate │
│  Stage 3 (證據輸出): 結構化證據 + 多跳路徑 + hop_trace 稽核軌跡           │
└─────────────────────────────────────────────────────────────────────────┘
         │                       │                         │
         ▼                       ▼                         ▼
┌─────────────────┐   ┌─────────────────────┐   ┌─────────────────────────┐
│ L0 Episodic     │   │ L1 Semantic         │   │ L2 Working/Consolidated │
│ SQLite WAL+FTS5 │   │ Dual-Level Nodes    │   │ Session Memory +        │
│ + Fingerprinted │   │ + N-ary HyperEdges  │   │ Bi-Temporal Conflicts + │
│ Dense Vectors   │   │ + Adaptive BFS/PPR  │   │ Decay/Prune/Promote L1  │
└─────────────────┘   └─────────────────────┘   └─────────────────────────┘
                                                           │
                                                           ▼
                      ┌───────────────────────────────────────────────────┐
                      │ L3 Calibration & Complexity (GeoEmerge-RAG v0.3)  │
                      │ Nullspace / Spectral + Effective-Rank Novelty +   │
                      │ Hub-Penalized Beam + Entropy-Gated Fusion         │
                      └───────────────────────────────────────────────────┘
```

### 解決的關鍵問題

1. **複雜度驅動動態多跳（取代固定 `max_hops` 預算）**：預設 `hop_policy="adaptive"`（`max_hops=6` 僅為安全護欄），依據局部圖分枝因子（超級樞紐自動縮減束寬）、增量 PPR 擴散熵、子空間新穎度與譜有效秩增量、以及未連通多種子橋接目標動態決定停機深度，並回傳可審計的 `hop_trace`；仍保留 `hop_policy="fixed"` 供消融實驗對照。
2. **熵門控 L1 × L3 動態融合**：當動態多跳探索出深層稀疏藥理鏈時自動保護 L1 拓撲權重；當 0–1 跳飽和但 L0 存在高詞彙重疊干擾項時自動向 L3 GeoEmerge 幾何校準傾斜，讓 `Arm 3` 穩定超越所有單獨臂。
3. **四層多層級記憶**：統一單檔 SQLite（WAL + FTS5），整合 L0 情節切片、L1 `LOCAL`/`GLOBAL` 雙層 n-ary 超圖、L2 Session 工作記憶與鞏固（合併重複、雙時間軸衝突覆寫 `superseded_by`、衰減淘汰、高確信度升格 L1）、L3 參數校準層。
4. **根治索引失效稅（Index Invalidation Tax）**：L0 向量全面綁定 `encoder_fingerprint`；L3 低秩校準作用於候選精排與層級路由，免重算全庫向量索引，附 Fail-Closed 保護閥（錨點漂移 `< 1e-16`）與一鍵回滾。
5. **Retrieval-First 現代 Agent Plugin 設計**：收斂為 **10 個正交 MCP 工具 ＋ 3 個 MCP Resources ＋ 標準 `SKILL.md`**，將原始證據與 `hop_trace` 交給宿主 Agent 推理。

---

## 快速開始（零配置 Local-First）

```bash
git clone https://github.com/u9401066/HyperHierarchicalRAG.git
cd HyperHierarchicalRAG
uv venv --python 3.12
uv pip install -e . --no-deps  # 或 uv sync

# 檢查四層系統與 L3 GeoEmerge SDK 健康狀態
hyper-rag health

# 寫入醫療文件並執行複雜度驅動動態多跳 Retrieval-First 檢索
hyper-rag ingest --doc-id rct_01 --text "Empagliflozin reduces HF hospitalization via tubuloglomerular feedback."
hyper-rag recall "Empagliflozin heart failure mechanism" --mode hybrid --hop-policy adaptive
```

### 作為外部 Agent Plugin 掛載

- **Claude Code**：直接使用內建 [`.claude-plugin/plugin.json`](.claude-plugin/plugin.json)、[`.mcp.json`](.mcp.json) 與 [`skills/hyperhierarchical-rag/SKILL.md`](skills/hyperhierarchical-rag/SKILL.md)。
- **VS Code / Cursor / Codex**：開箱支援 [`.vscode/mcp.json`](.vscode/mcp.json)（預設 `EMBEDDING_PROVIDER=local`、`LLM_PROVIDER=none`，可按需切換為 `ollama` / `openai`）。
- **Streamable HTTP 服務**：`hyper-rag serve --transport streamable-http --host 127.0.0.1 --port 8765`。

### 10 個正交 MCP 工具

| 工具 | 用途 |
|---|---|
| `ingest` | 寫入文件至 L0 情節記憶（FTS5 + 指紋向量）並抽取 L1 雙層超圖 |
| `recall` | Retrieval-First 動態多跳四層混合檢索（預設 `hop_policy="adaptive"`，回傳 `evidence`、`hypergraph_paths`、`hop_trace`） |
| `remember` | 寫入 Session 隔離的 L2 工作記憶（含雙時間軸有效窗） |
| `consolidate` | L2 記憶整理（合併重複、覆寫衝突、衰減淘汰、高確信度升格 L1 超邊） |
| `calibrate` | 管理 L3 GeoEmerge 無梯度低秩校準（`fit`/`status`/`rollback`/`deactivate`） |
| `evaluate_headroom` | 執行 GeoEmerge 群組配對 Bootstrap Headroom 與四臂消融評估 |
| `graph_ops` | L1 圖譜操作（`inspect_entity`/`upsert_entity`/`upsert_hyperedge`/`merge_entities`/`export`） |
| `visualize` | 即時匯出真實 SQLite 超圖為 Mermaid / 互動式 HTML / JSON |
| `forget` | 持久刪除文件、實體或指定記憶點 |
| `health` | 檢視 L0–L3 四層狀態、向量過期偵測與啟用中的校準檔 |

---

## 醫療領域實例：動態多跳 × 四臂消融基準（Medical Benchmark v2.1）

核心架構通用，但以醫療臨床與藥理情境作為主要驗證實例（[`examples/medical_four_arm_benchmark.py`](examples/medical_four_arm_benchmark.py)），涵蓋 10 個專科群組（12 題：4 跳深層藥理因果鏈、2 跳機制鏈、RCT 療效 vs 行政雜訊干擾項、4 個跨專科保護錨點）與臨床指引雙時間軸衝突鞏固：

```bash
python examples/medical_four_arm_benchmark.py
```

實測摘要（零外部 API、純本機 `LocalHashEmbedder` + `GeoEmerge-RAG` v0.3.0）：
- **4 跳深層藥理鏈（`Empagliflozin → ... → HFHospitalization`、`Olaparib → ... → SyntheticLethality`）**：
  - 固定 `max_hops=2`：**`0/2` 抵達**（總率 `58.33%`）
  - 動態 `hop_policy="adaptive"`：**`2/2` 抵達**（自動延伸至第 4 跳；4 題直接錨點查詢自動在 1 跳停機）
- **四臂消融（Arm 3 熵門控融合全面領先所有單一臂）**：
  - **Arm 0（Base L0 BM25+Dense）**：`33.33%`（4/12）
  - **Arm 1（+ L1 Adaptive Multi-Hop PPR）**：`66.67%`（8/12，`+33.33pp`，95% CI `[+9.09, +53.85]pp`）
  - **Arm 2（+ L3 GeoEmerge Nullspace Calibration）**：`58.33%`（7/12，`+25.00pp`，`max_anchor_drift = 3.92e-17`，4/4 保護專科零退化）
  - **Arm 3（L1 Adaptive Multi-Hop + L3 Entropy-Gated Fusion）**：**`83.33%`（10/12，`+50.00pp` vs Base，95% CI `[+20.00, +76.96]pp`，`+16.67pp` vs Graph-only）**
- **L2 臨床指引鞏固**：2026 新版 Empagliflozin 出院前給藥指引自動覆寫 2024 舊版記憶（`superseded_conflicts=1`）並升格為 L1 超邊（`promoted_to_l1=1`）。

---

## 本機 Pre-commit 驗證（取代遠端 CI）

為節省 GitHub Actions 額度，專案採本機離線 pre-commit 驗證（[`.githooks/pre-commit`](.githooks/pre-commit)）：

```bash
git config --local core.hooksPath .githooks
sh .githooks/pre-commit
```

檢查內容涵蓋：`pyproject.toml` 與 Plugin JSON Manifest 驗證、Ruff Lint、DDD 依賴邊界檢查（`scripts/check_ddd_deps.py`）、Skills 完整性檢查（`scripts/check_skills.py`）、MyPy 型別檢查與完整 Pytest 測試套件。

---

## 授權

Apache 2.0 — 詳見 [LICENSE](LICENSE)。
