# Changelog

所有重要變更都會記錄在此檔案中。

格式基於 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.0.0/)，
專案遵循 [語義化版本](https://semver.org/lang/zh-TW/)。

## [2.1.0] - 2026-12-18

### Added

- **複雜度驅動動態多跳擴展（Complexity-Driven Dynamic Multi-Hop）**
  - `SQLiteUnifiedRepository.expand_hypergraph_adaptive()`：以局部圖分枝複雜度、度數懲罰聯合流自適應束寬（Hub-Penalized Adaptive Beam）、增量 PPR 擴散熵、子空間新穎度與譜有效秩增量（透過 `GeoEmerge-RAG` v0.3.0 `src.calibration.complexity`）、以及未連通多種子橋接追蹤（Union-Find Bridge Seeking）取代靜態 `max_hops` 預算。
  - 新增 `DynamicHopReport` 與 `RecallResult.hop_trace`，每筆查詢完整記錄 `hops_executed`、`stop_reason` 與每跳複雜度診斷。
  - 預設 `hop_policy="adaptive"`（`max_hops=6` 作為安全護欄），同步支援 `hop_policy="fixed"` 供消融對照，並開放至 MCP `recall`、`hyper-rag recall` 與 `SKILL.md`。
- **熵門控 L1 × L3 動態融合（Entropy-Gated Fusion）**
  - 依據各通道濃度（`1 - entropy`）與實測跳深／橋接狀態動態調整 L0、L1 超圖 PPR 與 L3 GeoEmerge 校準權重，解決 v2.0.0 靜態加權下深層多跳與單跳精排互相干擾的問題。
- **升級醫療多拓撲基準與測試**
  - `examples/medical_four_arm_benchmark.py` 加入 4 跳深層藥理因果鏈（`adaptive` 2/2 抵達 vs 固定 2-hop 0/2），Arm 3 綜合準確率由 75.0% 提升至 **83.33%**（`+50.0pp` vs Base、`+16.67pp` vs Graph-only）。
  - 新增 `tests/test_v21_dynamic_multihop.py`（涵蓋 4 跳稀疏鏈、跨種子橋接、超級樞紐剪枝與熵門控融合）。

### Fixed

- 收緊 `RAGEngine.recall()` 的 L1 種子節點相似度門檻（`>= 0.22`，避免低雜訊餘弦分數污染種子並掩蓋多跳橋接目標）。

## [2.0.0] - 2026-12-11

### Added

- **四層認知記憶架構（4-Tier Cognitive Memory）**
  - **L0 Episodic Memory**：統一 SQLite WAL + FTS5 中英雙語 BM25 + 綁定 `encoder_fingerprint` 的 dense 向量儲存 + 雙時間軸有效窗（`valid_from`/`valid_until`）與存取強化。
  - **L1 Semantic Hypergraph Memory**：真正跨不交超邊的多跳 BFS ＋ 雙分超圖 Personalized PageRank（`expand_hypergraph_multihop`），加上自包含中英雙層實體/超邊抽取器（`HeuristicHypergraphExtractor` + 可選 `LLMHypergraphExtractor`）。
  - **L2 Working & Consolidated Memory**：Session 隔離記憶點與 `consolidate_memories()`（重複合併、雙時間軸衝突 `superseded_by` 覆寫、工作記憶衰減與淘汰、高確信度 n-ary 事實自動升格至 L1）。
  - **L3 Parametric Calibration Bridge**：整合 `GeoEmerge-RAG` v0.2.0 `src.calibration` SDK，以零重算索引的候選精排與層級路由校準（`rerank`/`level_local`/`level_global`），含 Fail-Closed 保護閥與一鍵回滾。
- **現代化外部 Agent Plugin 封裝**
  - MCP Server v2.0（相容 MCP SDK v2 `MCPServer` 與 v1 `FastMCP`）：收斂為 10 個高信噪比正交工具 ＋ 3 個 MCP Resources，預設 **Retrieval-First** 模式，支援 `stdio` 與 `streamable-http`。
  - 標準 Agent Skill（`skills/hyperhierarchical-rag/SKILL.md`）、Claude Code Plugin Manifest（`.claude-plugin/plugin.json`）、通用 `.mcp.json`、更新 `.vscode/mcp.json` 與統一 CLI（`hyper-rag`）。
- **醫療領域實例與跨 Repo 端到端測試**
  - `examples/medical_four_arm_benchmark.py`：10 專科群組醫療四臂消融基準與臨床指引雙時間軸鞏固示範。
  - `tests/test_v2_four_tier_plugin.py`：零 mock 端到端與跨 Repo L3 校準測試。
- **本機離線 Pre-commit Hook**：`.githooks/pre-commit` 取代遠端 GitHub Actions CI。

### Fixed

- 修正 `HyperNode.__post_init__` 確定性雜湊 ID 永不觸發的 Bug。
- 修正 `InMemoryHypergraphRepository` 缺少 9 個抽象方法導致無法實例化的問題。
- 修正 `EnhancedMemoryEvolver` 呼叫 `load_subquery_history`/`save_subquery_history` 缺少 `session_id` 與 `get_neighbors` 方法名不一致的問題。
- 修正 `clear_memory` 未持久刪除 SQLite 記憶點的問題。
- 修正 `visualize_graph` 讀取空白舊版 `MemoryManager` 的問題，改為直接渲染即時 SQLite 超圖。

### Changed

- 解除對缺失 `.gitmodules` 之 `external/LightRAG` 的硬依賴，改為零外部資料庫開箱即用的自包含引擎。
- 更新 `pyproject.toml` 支援 `numpy>=1.26,<3.0` 與 `hyper-rag` CLI 入口。

## [0.7.1] - 2026-02-15

### Added

- **Pre-commit Hooks 系統** (18 個 hooks)
  - 基礎檔案檢查: trailing-whitespace, end-of-file-fixer, BOM, YAML/TOML/JSON 驗證
  - 安全檢查: detect-private-key, check-merge-conflict, bandit 安全掃描
  - Lint/Format: ruff linter + formatter (自動修復)
  - 型別檢查: mypy (漸進式嚴格模式)
  - 自定義 hooks: DDD 架構依賴方向檢查、Skills 完整性驗證
  - Pre-push 測試: pytest 在推送前自動執行
- **`.vscode/mcp.json` MCP 配置**
  - 支援 `uv run --directory ${workspaceFolder}` 自動路徑
  - 5 個 VS Code `inputs` 參數（LLM provider, model, host, embedding, API key）
  - 預設 Ollama 零成本本地方案
- **`scripts/check_ddd_deps.py`** - DDD 架構依賴方向檢查腳本
  - 檢查 Domain 不 import Infrastructure/Application/Presentation
  - 只檢查模組級 import（忽略函數內 lazy import）
- **`scripts/check_skills.py`** - Skills 完整性檢查腳本
  - 驗證每個 skill 目錄有 SKILL.md
  - 支援 YAML frontmatter 和 # 標題格式

### Fixed

- 修復測試中 `SQLiteHypergraphRepository` → `SQLiteUnifiedRepository` 類名重命名
- 修復 `get_stats()` 回傳格式以匹配測試期望（nodes/edges 直接返回整數）
- 修復 ruff lint 問題: E731 (lambda), F841 (unused var), C401 (set comprehension), SIM103, B008
- 修復 `check_skills.py` Windows cp950 編碼 emoji 問題

### Changed

- **MyPy 配置**: 從 `strict=true` 改為漸進式嚴格（忽略 type-arg, unused-ignore）
- **`.gitignore`**: 允許 `.vscode/mcp.json`, `settings.json`, `extensions.json` 提交
- **`.env.example`**: 補充 MCP 內部 LLM 和多用戶儲存模式配置
- **`pyproject.toml`**: 完善 ruff per-file-ignores、bandit skips、pytest markers

## [0.7.0] - 2026-01-08

### Added

- **Python 3.12 升級** 🚀
  - 使用 `uv` 管理 Python 版本，釘選為 3.12.12。
  - 恢復現代 Python 語法，全面使用 PEP 604 `|` Union 標註。
- **型別系統現代化**
  - 修復了全專案的 Lint 錯誤（包括 `engine.py`, `mcp_server.py`, `persistence` 等）。
  - 在關鍵適配器中加入 `cast` 標註，提升代碼穩健性與 IDE 支援。

### Changed

- 優化 `engine.py` 的 LLM 函數簽名，解耦系統提示詞處理。
- 升級 `README.md` 環境配置，優先推薦使用 `uv sync`。

## [0.6.0] - 2026-01-07

### Added

- **Hypergraph Chain Expansion** 🎉 - 長 RAG 鏈多跳推理核心功能
  - `_expand_via_hypergraph()` 方法實現 2-hop BFS traversal
  - `_extract_seed_entities()` 從查詢和上下文提取種子實體
  - 通過 Memory Points 建立的 n-ary hyperedges 發現間接相關實體
- **Memory Points 持久化** - SQLite 存儲
  - `memory_points` 和 `subquery_history` 表結構
  - 啟動時自動載入已存在的 Memory Points
  - 查詢後自動保存新的 Memory Points
- **MCP Server v0.6.0** - 22 個完整工具
  - Document Tools: `insert_document`, `insert_text`, `insert_batch`
  - Query Tools: `query`, `query_simple`, `query_data`, `export_data`
  - Memory Tools: `evolve_memory`, `get_memory_context`, `clear_memory_points`
  - Graph Tools: `get_entity_info`, `get_relation_info`, `get_knowledge_graph`, `get_graph_stats`
  - KG Management: `insert_custom_kg`, `delete_document`, `delete_entity`
  - System Tools: `get_health`, `clear_cache`

### Fixed

- 修復 MCP LightRAG "not available" 問題 (`.vscode/mcp.json` 環境變數配置)
- 修復 Ollama LLM `'hashing_kv'` KeyError (改用 `_ollama_model_if_cache`)
- 修復 `get_memory_context` coroutine 序列化錯誤 (添加 `await`)

### Changed

- License 從 MIT 變更為 Apache 2.0

## [0.5.0] - 2026-01-06

### Added

- **EnhancedMemoryEvolver** 完整 HGMem 功能
  - `evolve_and_track()` - 演化 + 追蹤歷史
  - `reorganize_memory()` - 記憶重組/合併
  - `get_extended_info()` - 鄰居擴展上下文
- **Adapters 架構**
  - `LightRAGKGAdapter` - 連接 LightRAG Knowledge Graph
  - `VectorStoreAdapter` - 向量庫統一介面
  - `TextChunksAdapter` - KV + Vector 組合存儲
- **Domain Services**
  - `KGMemorySyncService` - collect_absent_entities_relationships()
  - `MemoryPointwiseRetriever` - get_memory_pointwise_related_info()
- **SQLiteHypergraphRepository** - 超圖持久化存儲
- 27 個測試通過 (13 E2E + 14 整合)

## [0.4.0] - 2026-01-05

### Added

- Ollama 整合 (使用 LightRAG 內建支援)
- 視覺化模組 (`HypergraphVisualizer`, `QueryPathVisualizer`)

### Removed

- 移除冗餘依賴 (`faiss-cpu`, `sentence-transformers`)

## [0.3.0] - 2025-12-20

### Added

- `HyperNode` / `HyperEdge` 實體定義
- `MemoryEvolver` 基礎版本
- `QueryProcessor` 框架
- `RAGEngine` 統一入口

## [0.2.0] - 2025-12-17

### Added

- DDD 架構建立 (Domain/Application/Infrastructure)
- Memory Bank 系統
- Claude Skills 基礎架構

## [0.1.0] - 2025-12-15

### Added

- 初始化專案結構
- 新增 Claude Skills 支援
  - `git-doc-updater` - Git 提交前自動更新文檔技能
- 新增 Memory Bank 系統
  - `activeContext.md` - 當前工作焦點
  - `productContext.md` - 專案上下文
  - `progress.md` - 進度追蹤
  - `decisionLog.md` - 決策記錄
  - `projectBrief.md` - 專案簡介
  - `systemPatterns.md` - 系統模式
  - `architect.md` - 架構文檔
- 新增 VS Code 設定
  - 啟用 Claude Skills
  - 啟用 Agent 模式
  - 啟用自定義指令檔案
