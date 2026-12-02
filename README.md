# Stretto：單卡 Rotowire 文字實驗

單張約 48GB NVIDIA GPU，Llama-3.2-3B（small）＋Llama-3.1-8B（large），沿用 Stretto optimizer 與 kvpress backend。

**目前實驗：[728 篇單題，batch＝1／2／4](docs/batch_sweep_728.md)。** 依序各跑一次正常 Stretto 單題流程，保留候選選擇、optimizer、KV 準備、profiling 與 reference 評分。各輪可能選不同方案，不是固定 physical plan 的純 backend 比較。

先前的 [728 篇／60 題操作手冊](docs/full_rotowire_vast.md) 保留作為紀錄；該實驗已依指示停止，51 題完整評分結果與原始 profiling 已下載並驗證。下載封存在本機 `stretto-results/downloads/`，不進 Git。新實驗仍使用 precision／recall=0.9、cr=0.8＋vanilla 候選；operator configuration／metadata 等仍使用 OpenAI API。

原始碼位於 `stretto-main/stretto-main/`，資料來源校驗檔位於 `configs/source_provenance.json`。模型權重、下載資料、KV cache、`.env` 不進 Git。GitHub 存放程式；GHCR 的預建 image 提供執行環境。

2026-10-22 的單題實驗結果與瓶頸分析保存在 [stretto-results](stretto-results/README.md)，與這次 batch 對照分開。新 batch=1/2/4 已通過設定與程式測試，完整三輪 GPU 結果仍待執行完成後驗收。
