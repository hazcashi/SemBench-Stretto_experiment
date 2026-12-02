# 實驗紀錄

每次租 GPU 跑實驗都在最下面新增一筆。數字從結果檔抄，不要估；推論要標「推測」。
不要寫入金鑰、token、SSH 私鑰或租用平台帳號。

## 歷史（baseline 之前）

以下三批都用 `detailed` telemetry（`profile` action，含 torch trace），**時間包含 telemetry 本身的成本**。
KV 路徑每個 span 約多 1 ms（推測，由時間缺口反推，未實測），所以這些時間不能直接當 baseline。

| 日期 | 內容 | 設定 | 結果 | 紀錄 |
|---|---|---|---|---|
| 2026-10-22 | 上游固定的單題 Rotowire 查詢，100 篇與 728 篇 | batch 1 | 兩輪都完成 | `stretto-results/analysis/`、`raw-results-20261022.zip` |
| 2026-10-28～29 | RotowireRandom 60 題 | batch 1；phase 0 為 8693 s | 完成 51 題後由使用者停止（改跑 batch 對照）。中途：metadata 清理卡住 → recovery v1 在第 22 題 SIGSEGV → v2 跑第 22–51 題 | `stretto-results/analysis_51/`；phase 0 結果現在是 baseline 的 seed |
| 2026-10-29 | 728 篇單題，batch 1/2/4，之後 8/16/32/64 | 固定 batch | 全部完成，最大到 b=64 顯存峰值約 37.66 GiB，沒有 OOM | `stretto-results/batch_sweep_728/`、`batch_sweep_1_64/` |

## Baseline（第 0 步定義、第 1 步 profiling）

程式準備：2026-12-02。內容見 `docs/baseline_definition.md`、`docs/changes_vs_upstream.md`，操作見 `docs/baseline_runbook.md`。

- 設定檔：`configs/baseline_rotowire5x3.json`（5 題 × 3 次，0-based 1、6、15、24、50；auto batch、`light` telemetry、
  metadata workaround v2、seed phase 0）。2026-12-02 依使用者提議由 60 題改成 5 題 × 3 次；60 題設定保留。
- 本機驗證（Windows、Python 3.13、無 GPU）：`pytest tests/` 結果 108 passed、2 skipped（需要 CUDA）、5 failed。
  失敗的 5 個都和這次的修改無關：`test_experiment_suite.py` 兩個是 Windows 路徑分隔符，
  `test_metadata_cleanup_workaround.py` 三個是本機無法下載 DuckDB `vss` extension。要在 Linux image 上重跑確認。
- 尚未在 GPU 上執行。

---

## 範本（複製到最下面填寫）

```markdown
### YYYY-MM-DD：<A/B 或 baseline 或其他>

- 執行者：
- 平台／機型／時薪：
- GPU／driver／CUDA：
- RAM／磁碟：
- repo commit（`git log -1`）：
- bundle `Source tree SHA256`：
- 指令（完整一行）：
- EXP 路徑：
- RUN_ID（每次嘗試一個）：
- 結果：
  - A/B：light 最大成本 ____ %（PASS/FAIL）；detailed ____ %；答案是否一致；實際 batch size 範圍
  - baseline：完成次數 __/15（或 __/60）；接續次數；各題各次 wall_s；reference 加總；各次選到的 plan 是否相同
- 錯誤與處理（時間、訊息、怎麼處理）：
- 下載檔與 SHA256（遠端與本機都要對上）：
- 總租用時數：
- 備註（只寫觀察到的事實；推論標「推測」）：
```
