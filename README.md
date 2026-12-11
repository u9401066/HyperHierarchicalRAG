# HyperHierarchicalRAG v2.0

> **Retrieval-First 四層認知記憶 ＋ 幾何校準超圖 RAG Agent Plugin（MCP + Skill + CLI）**
>
> 通用架構、醫療實證：結合統一 SQLite 情節/超圖記憶、雙時間軸記憶鞏固，以及 [`GeoEmerge-RAG`](https://github.com/u9401066/GeoEmerge-RAG) 的無梯度零空間低秩校準（L3），開箱即用、零外部資料庫依賴。

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![MCP v2 Compatible](https://img.shields.io/badge/MCP-v2%20Compatible-green.svg)](https://modelcontextprotocol.io/)
[![Version](https://img.shields.io/badge/version-2.0.0-brightgreen.svg)](CHANGELOG.md)

---

## 核心架構：四層認知記憶（4-Tier Cognitive Memory）

```
┌─────────────────────────────────────────────────────────────────────────┐
│             External Agent Plugin (MCP 10 Tools + SKILL.md + CLI)       │
│  recall (Retrieval-First) │ ingest │ remember │ consolidate │ calibrate │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
┌─────────────────────────────────────────────────────────────────────────┐
│                    RAGEngine v2.0 (Retrieval-First)                     │
│  Stage 1 (不變召回): L0 BM25/Dense + L1 Multi-Hop PPR + L2 Memory -> RRF │
│  Stage 2 (零重算精排): L3 GeoEmerge Low-Rank Calibration (rerank/level)  │
│  Stage 3 (證據輸出): 結構化證據包 + 多跳路徑 + 記憶脈絡 (可選 synthesize)  │
└─────────────────────────────────────────────────────────────────────────┘
         │                       │                         │
         ▼                       ▼                         ▼
┌─────────────────┐   ┌─────────────────────┐   ┌─────────────────────────┐
│ L0 Episodic     │   │ L1 Semantic         │   │ L2 Working/Consolidated │
│ SQLite WAL+FTS5 │   │ Dual-Level Nodes    │   │ Session Memory +        │
│ + Fingerprinted │   │ + N-ary HyperEdges  │   │ Bi-Temporal Conflicts + │
│ Dense Vectors   │   │ + Multi-Hop BFS/PPR │   │ Decay/Prune/Promote L1  │
└─────────────────┘   └─────────────────────┘   └─────────────────────────┘
                                                           │
                                                           ▼
                      ┌───────────────────────────────────────────────────┐
                      │ L3 Parametric Calibration (GeoEmerge-RAG SDK)     │
                      │ Nullspace Gap / Spectral Cross-Moment + Guard +   │
                      │ Zero-Reindexing Candidate Rerank + Instant Rollback│
                      └───────────────────────────────────────────────────┘
```

### 解決的關鍵問題

1. **四層多層級記憶**：統一單檔 SQLite（WAL + FTS5），整合 L0 情節切片、L1 `LOCAL`/`GLOBAL` 雙層 n-ary 超圖、L2 Session 工作記憶與鞏固（合併重複、雙時間軸衝突覆寫 `superseded_by`、衰減淘汰、高確信度升格 L1）、L3 參數校準層。
2. **根治索引失效稅（Index Invalidation Tax）**：L0 向量全面綁定 `encoder_fingerprint`；L3 低秩權重校準預設作用於**候選精排與層級路由**，免重算全庫向量索引，且具備 Fail-Closed 保護閥（錨點漂移 `< 1e-16`）與一鍵回滾。
3. **真正多跳超圖推理**：以跨不交超邊的 BFS ＋ 雙分超圖 Personalized PageRank（PPR）取代舊版 1-hop 截斷與字串匹配。
4. **Retrieval-First 現代 Agent Plugin 設計**：預設不透過內部小模型覆蓋細節，直接將高精準證據、分數拆解與多跳路徑交給宿主 Agent（Claude Code / Cursor / Codex / VS Code / Antigravity），收斂為 **10 個正交 MCP 工具 ＋ 3 個 MCP Resources ＋ 標準 `SKILL.md`**。

---

## 快速開始（零配置 Local-First）

```bash
git clone https://github.com/u9401066/HyperHierarchicalRAG.git
cd HyperHierarchicalRAG
uv venv --python 3.12
uv pip install -e . --no-deps  # 或 uv sync

# 檢查四層系統與 L3 GeoEmerge SDK 健康狀態
hyper-rag health

# 寫入醫療文件並執行 Retrieval-First 檢索
hyper-rag ingest --doc-id rct_01 --text "Empagliflozin reduces HF hospitalization via tubuloglomerular feedback."
hyper-rag recall "Empagliflozin heart failure mechanism" --mode hybrid --max-hops 2
```

### 作為外部 Agent Plugin 掛載

- **Claude Code**：直接使用內建 [`.claude-plugin/plugin.json`](.claude-plugin/plugin.json)、[`.mcp.json`](.mcp.json) 與 [`skills/hyperhierarchical-rag/SKILL.md`](skills/hyperhierarchical-rag/SKILL.md)。
- **VS Code / Cursor / Codex**：開箱支援 [`.vscode/mcp.json`](.vscode/mcp.json)（預設 `EMBEDDING_PROVIDER=local`、`LLM_PROVIDER=none`，可按需切換為 `ollama` / `openai`）。
- **Streamable HTTP 服務**：`hyper-rag serve --transport streamable-http --host 127.0.0.1 --port 8765`。

### 10 個正交 MCP 工具

| 工具 | 用途 |
|---|---|
| `ingest` | 寫入文件至 L0 情節記憶（FTS5 + 指紋向量）並抽取 L1 雙層超圖 |
| `recall` | Retrieval-First 四層混合檢索（支援 `hybrid`/`local`/`global`/`naive`、`max_hops`、`as_of`、`synthesize`） |
| `remember` | 寫入 Session 隔離的 L2 工作記憶（含雙時間軸有效窗） |
| `consolidate` | L2 記憶整理（合併重複、覆寫衝突、衰減淘汰、高確信度升格 L1 超邊） |
| `calibrate` | 管理 L3 GeoEmerge 無梯度低秩校準（`fit`/`status`/`rollback`/`deactivate`） |
| `evaluate_headroom` | 執行 GeoEmerge 群組配對 Bootstrap Headroom 與四臂消融評估 |
| `graph_ops` | L1 圖譜操作（`inspect_entity`/`upsert_entity`/`upsert_hyperedge`/`merge_entities`/`export`） |
| `visualize` | 即時匯出真實 SQLite 超圖為 Mermaid / 互動式 HTML / JSON |
| `forget` | 持久刪除文件、實體或指定記憶點 |
| `health` | 檢視 L0–L3 四層狀態、向量過期偵測與啟用中的校準檔 |

---

## 醫療領域實例：四臂消融基準（Medical 4-Arm Benchmark）

雖然核心架構通用，專案以醫療臨床與藥理情境作為主要驗證實例（[`examples/medical_four_arm_benchmark.py`](examples/medical_four_arm_benchmark.py)），涵蓋 10 個專科群組（12 題：藥理雙跳路徑、RCT 療效 vs 行政雜訊干擾項、4 個跨專科保護錨點）與臨床指引雙時間軸衝突鞏固：

```bash
python examples/medical_four_arm_benchmark.py
```

實測摘要（零外部 API、純本機 `LocalHashEmbedder` + `GeoEmerge-RAG` L3）：
- **Arm 0（Base L0 BM25+Dense）**：`33.33%`（4/12，僅命中保護錨點）
- **Arm 1（+ L1 Multi-Hop Hypergraph PPR）**：`75.00%`（9/12，`+41.67pp`，95% CI `[+9.09, +75.00]pp`）
- **Arm 2（+ L3 GeoEmerge Nullspace Calibration）**：`58.33%`（7/12，`+25.00pp`，`max_anchor_drift = 3.92e-17`，4/4 保護專科零退化）
- **Arm 3（L1 Hypergraph + L3 Calibration）**：`75.00%`（9/12，`+41.67pp`；成功救回 Arm 1 漏檢的 Colchicine RCT，同時透過四臂消融誠實呈現多跳權重與校準權重的平衡空間）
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
