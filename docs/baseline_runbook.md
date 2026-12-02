# Baseline 實驗操作手冊（租 GPU 執行用）

更新：2026-12-02。給負責租 GPU、執行實驗的人（或 Claude）看。照順序做，每一步都有「怎樣算過」。
背景與定義見 `docs/baseline_definition.md`，與上游的差異見 `docs/changes_vs_upstream.md`。
無人值守執行與跑完後的分析，見 `docs/handoff_baseline_5x3.md`（與本手冊衝突時以它的第 4 節為準）。

## 這次要做什麼

1. **A/B（約 30–60 分鐘，估計）**：量 telemetry 本身拖慢多少。同時也是兩個模型在 auto batch 下的煙霧測試。
2. **Baseline：5 題 × 3 次**（設定檔 `configs/baseline_rotowire5x3.json`）。
   上游 Stretto 原樣，只換成 8B/3B、auto batch、低成本 telemetry（`light`）。
   5 題是從 60 題中分層隨機抽出（0-based 編號 1、6、15、24、50，分屬 5 種查詢形狀）。
   執行順序是輪流的：第 1 輪 5 題 → 第 2 輪 5 題 → 第 3 輪 5 題。8B reference 每題只跑一次，3 次都用它評分。

不要做：改程式、開 detailed/torch trace、改 batch size、改題目、跳過失敗的題目、在同一張 GPU 同時跑兩個實驗。
遇到下面沒寫到的情況，先停下來保留所有檔案，回報使用者。

## 0. 前置條件

- GitHub 上 `hazcashi/SemBench-Stretto_experiment` 的 `baseline-5x3` 分支已包含本手冊與 `configs/baseline_rotowire5x3.json`
  （若之後已合併進 `main`，clone 時改用 `main`）。
  在 VM 上 `git log -1` 的 commit 要記進實驗紀錄。
- 兩個 Llama 模型的 Hugging Face gated access；`.env` 內有 `HF_TOKEN`、`OPENAI_API_KEY`（OpenAI 要有額度）。
  `.env` 不進 Git，也不要貼到任何對話或紀錄裡。

## 1. 租機與環境

與 `docs/full_rotowire_vast.md` 第 1–3 節相同：

- 單張約 48 GB NVIDIA GPU；磁碟約 300 GB（程式會檢查至少 100 GiB 可用）；RAM 至少 64 GB。
- Image（沿用，不需重建；這次的改動沒有新增套件）：
  `ghcr.io/hazcashi/sembench-stretto_experiment@sha256:5ce3088106b16f1108ef70944e2cb779ee71289310e4a0c1e0dedc9e0d0710b7`
- 上傳 `.env` 到 `/workspace/stretto-run/.env`，`chmod 600`。
- 記錄 GPU 型號、driver（`nvidia-smi`）、RAM、磁碟、租用平台與時薪。

## 2. 取得程式、打包、離線檢查

```bash
tmux new -A -s baseline
cd /workspace
git clone --recurse-submodules --branch baseline-5x3 https://github.com/hazcashi/SemBench-Stretto_experiment.git
cd /workspace/SemBench-Stretto_experiment
# 已 clone 過的機器改用：git fetch origin && git checkout baseline-5x3 && git pull --ff-only
git submodule update --init --recursive
git log -1 --format='%H %s'
/opt/venv/bin/python scripts/fetch_rotowire.py
/opt/venv/bin/python scripts/package_full_rotowire.py
rm -rf dist/stretto-full-rotowire && /opt/venv/bin/python -m zipfile -e dist/stretto-full-rotowire.zip dist
/opt/venv/bin/python dist/stretto-full-rotowire/scripts/run_full_rotowire.py --check --config configs/baseline_rotowire5x3.json --action profile-light
```

**過關**：最後印出 `Offline checks passed`。打包時印出的 `Source tree SHA256` 要記下來。
之後所有指令都用這個 `dist/stretto-full-rotowire`，不要在實驗中途重新打包：重新打包會換掉 hash，
實驗目錄也會跟著換，已完成的部分就無法接續。

## 3. A/B：量 telemetry 的成本

```bash
/opt/venv/bin/python /workspace/SemBench-Stretto_experiment/dist/stretto-full-rotowire/scripts/run_full_rotowire.py \
  --env-file /workspace/stretto-run/.env --config configs/baseline_rotowire5x3.json --action overhead
```

做的事：啟動 3B、8B（與正式實驗相同的同卡配置），對同一批 96 篇報導，用 KV 和 vanilla、是非題和抽取題，
在 `off`、`light`、`detailed` 三種模式間輪流送相同請求，共 5 輪（模式順序每輪輪替）。

結果在終端印出的 `Results: /results/<RUN_ID>`：

- `overhead_ab_summary.json`：每種情況的中位數時間，以及相對 `off` 的百分比。
- `overhead_ab.csv`：每個請求的原始時間與實際 batch size。

**過關條件**

1. 終端最後一行是 `... light max overhead +x.xx% (threshold 2.0%): PASS`。
2. `manifest.json` 的 `status` 是 `completed`，沒有 backend error，也沒有 CUDA OOM。
3. `outputs_identical_across_modes` 全部是 `true`（telemetry 不應改變答案）。

**沒過的處理**：不要自己改程式或改 batch。保留 `/results`，把 `overhead_ab_summary.json` 回報給使用者決定。
如果使用者暫時聯絡不到，第 4 步改用 `--action run`（完全不開 telemetry，只保留每個請求的延遲紀錄），並在紀錄中寫明原因。
`detailed` 比 `off` 慢很多是預期中的，這正是要量的東西，不算失敗。

## 4. Baseline：5 題 × 3 次

在 tmux 中執行：

```bash
/opt/venv/bin/python /workspace/SemBench-Stretto_experiment/dist/stretto-full-rotowire/scripts/run_full_rotowire.py \
  --env-file /workspace/stretto-run/.env --config configs/baseline_rotowire5x3.json --action profile-light
```

開頭會印 `Experiment: /results/baseline-rotowire5x3/<hash>-profile-light`，記下這個路徑（下面叫 `EXP`），
以及 `Scope: ... queries [1, 6, 15, 24, 50] ... x 3 repeats`。

自動執行的順序：

1. 環境、權限、兩模型個別與同卡的回應檢查。
2. 從 `configs/baseline_seed/` 複製 phase 0 的結果（印出 `Seeding phase-0 state from ...`），不重跑 2.41 小時的 8B 統計。
3. 依序跑 15 次（印出 `[k/15] query i repeat r`）。每次都包含 GPT-4o 填參數（已 pin 的直接沿用）、
   最佳化器取樣、正式執行、評分；每題第一次另外跑 8B reference。
   第一次用到 KV 時會先生成 728 篇 × 2 個模型的 KV cache，所以第 1 輪第 1 題可能特別慢，這是預期中的。

時間參考：舊的 51 題（batch 固定 1、detailed telemetry）中，這 5 題的 benchmark 合計約 61 分鐘，
reference 合計約 49 分鐘。照此推算 3 輪約 3 小時、reference 約 50 分鐘，加上啟動約 4–5 小時（推測）。
這次是 auto batch，實際時間可能差很多。

### 開監控（建議）

離開 tmux（`Ctrl+B` 再 `D`）後：

```bash
tmux new-session -d -s baseline-watch /opt/venv/bin/python /workspace/SemBench-Stretto_experiment/scripts/watch_rotowire_overnight.py \
  --experiment-dir EXP --env-file /workspace/stretto-run/.env \
  --launcher bundle --config configs/baseline_rotowire5x3.json --action profile-light --max-restarts 3
cat /workspace/stretto-run/overnight/status.json
```

把 `EXP` 換成實際路徑。監控只在「45 分鐘沒有進度且 GPU 連續 3 次 0%」時才中斷並重啟；
重啟會從已評分的那一次接續。要停掉監控：`touch /workspace/stretto-run/overnight/STOP`。

### 看進度

```bash
cat EXP/state/progress.json          # scored_queries / expected_queries（15）、status、latest_run
tail -n 3 /results/RUN_ID/metrics.csv
```

### 這些情況要停下來回報，不要自己繞過

- CUDA OOM（auto batch 估太大）。不要擅自改成固定 batch，那會改變 baseline 的定義。
- 同一次連續失敗兩次以上、`Mismatched/incomplete query checkpoint`、`Seed state file changed`。
- OpenAI 額度用完或權限錯誤。補足後用同一行指令重跑即可，已評分的會略過。

## 5. 完成的標準

```bash
cat /results/RUN_ID/workload_summary.json
cat /results/RUN_ID/manifest.json
```

- `workload_summary.json`：`status: completed`、`scored_queries: 15`、`expected_queries: 15`、
  `selection` 為 `[1, 6, 15, 24, 50]` × 3。
- `manifest.json`：`status: completed`、`backend_errors` 為空、`telemetry_mode: light`、`batch_size_setting: auto`、
  `metadata_workaround` 有值、`seed_state` 有值。
- `metrics.csv` 有 15 列，每列都有 `query_index` 與 `repeat`。
- 有接續時（`resumed_queries > 0`），時間要用各列 `wall_s` 加總，不能用最後一次 run 的 `total_wall_s`。

## 6. 下載與關機

```bash
tar -czf /workspace/stretto-run/baseline-results.tar.gz -C /results .
tar -czf /workspace/stretto-run/baseline-llm-cache.tar.gz -C /data/cache llm_cache
sha256sum /workspace/stretto-run/baseline-*.tar.gz
```

下載兩個 tar 檔與 SHA256 到本機 `stretto-results/downloads/`，在本機重算 SHA256 確認相同後，才能 destroy instance。
`llm_cache` 是 GPT-4o 的回應快取（含提示詞與回答，不含金鑰），之後的改進版實驗要用同一份。
`/data/hf`（模型權重）和 `/data/cache` 下的 KV cache 不要下載，也不要放進 Git。

## 7. 實驗紀錄

在 `docs/experiment_log.md` 新增一筆（照裡面的範本），至少包含：日期、平台與時薪、GPU/driver、
repo commit、bundle 的 `Source tree SHA256`、A/B 結果（`light` 最大成本、是否 PASS）、
`EXP` 與每個 `RUN_ID`、完成次數、接續次數、遇到的錯誤與處理、下載檔的 SHA256、總租用時數。

## 附錄：要跑完整 60 題時

把上面所有 `configs/baseline_rotowire5x3.json` 換成 `configs/baseline_rotowire60.json`（結果目錄變成
`/results/baseline-rotowire60/`，完成標準變成 60 題）。舊的 51 題平均每題 benchmark 14.5 分鐘、reference 11.3 分鐘，
60 題約需一天以上（推測）。
