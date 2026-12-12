# 個股橫斷面排序與選股：S&P 500 價量資料的前 20% 選股

**研究問題：** 只用每月底可取得的價量資訊，能不能在樣本外挑出下個月報酬落在前 20% 的股票，而且扣掉交易成本後仍然有超額報酬？

**做法：** 每月底 *t* 預測每檔股票在交易日 *t+2 … t+22* 的報酬落在截面前 20% 的機率。依預測選出前 20%，等權重持有，單邊交易成本 10 bps。

**資料：** Kaggle [`jacksaleeby/s-and-p500-historical-data`](https://www.kaggle.com/datasets/jacksaleeby/s-and-p500-historical-data)，用 `kagglehub` 自動下載。

> 最後更新：2026-12-12。**測試段（2021–2025）還沒用過。** 下面所有結果都來自訓練段 CV 或驗證段。

---

## 1. 環境與執行

```bash
pip install -r requirements.txt
python run_pipeline.py --steps data          # §3 清理資料、建立月度 panel、統計表
python run_pipeline.py --steps eda           # §4 只用訓練段：IC / MI / 五分位 / VIF
python run_pipeline.py --steps tune          # §5.2 HGB 網格搜尋（purged TimeSeriesSplit）
python run_pipeline.py --steps main          # §7.1 baseline vs Ours（CV + 驗證段）
python run_pipeline.py --steps ablation      # §7.2 Set A / B / C、逐群移除、C - size/price
python run_pipeline.py --steps analysis      # §8 permutation importance、分段表現、誤差案例
python run_pipeline.py --steps walkforward   # 穩健性：每年重訓，涵蓋 2008 / 2020 / 2022

# 所有設計定案後，只跑一次：
python run_pipeline.py --steps main ablation analysis --final-test
```
`tune` 加 `--fast` 可以用小網格快速試跑。`--data-path <folder>` 可以讀本地的資料。

輸出位置：`outputs/tables/*.csv`、`outputs/figures/*.png`。tune 選定的參數在 `outputs/best_params.json`。

| 檔案 | 論文章節 | 內容 |
|---|---|---|
| `config.py` | §3、§6 | 時點、切分、成本、決策門檻、搜尋範圍 |
| `src/data.py` | §3.2 | 讀檔、檢查價格調整、寬表、統計表 |
| `src/features.py` | §4、§5.1 | H1–H5 特徵群、label、截面排名標準化 |
| `src/cv.py` | §6.1 | 依月份切 60/20/20、purged 月度 TimeSeriesSplit |
| `src/models.py` | §5.2 | baseline、HGB、早停網格搜尋、Set B（在每個訓練折內用 MI 挑特徵） |
| `src/metrics.py` | §6.2、§7 | PR-AUC、Precision@20%、月度 IC、Newey-West t、block bootstrap |
| `src/backtest.py` | §6.2 | 前 20% 組合、換手率、成本、Sharpe、MDD |
| `src/analysis.py` | §4、§8 | 單變量 IC/MI、VIF、permutation importance、分段、誤差、walk-forward |
| `src/plots.py` | 圖 | 五分位長條、相關矩陣、調參曲線、forest plot、累積報酬 |
| `docs/related_work.md` | §2 | 文獻比較表與 EDA 對照（草稿） |

---

## 2. 任務卡（§3.1）

| 項目 | 定義 |
|---|---|
| 一列 | 一檔股票在一個月底的截面（stock, month-end *t*） |
| 預測時點 | 月底 *t* 收盤後，只用 ≤ *t* 的資料 |
| 執行 | *t+1* 交易；label 從 *t+2* 開始，特徵和 label 之間隔一天 |
| Target | *t+2…t+22* 的累積報酬在截面內排名，前 20% 為 1（正類比例 0.201） |
| 決策 | 每月等權持有模型選出的前 20% |
| 決策門檻（§6） | 扣成本後年化超額報酬（相對等權市場）≥ 3%，**而且**月度 IC 的 Newey-West t ≥ 2 |

## 3. 資料（§3.2）

| 項目 | 數值 |
|---|---|
| 原始資料 | 1 個 CSV，2,703,531 筆日資料，472 檔股票，2000-01-03 → 2026-02-20 |
| 月度樣本 | **122,141 列、299 個月**，每月平均 408 檔（324–471） |
| 樣本門檻 | 至少 13 個月歷史、近 21 日有成交、每月至少 30 檔 |
| `fwd_ret` | 平均 1.39%/月、標準差 9.8%、1% 分位 −23.7%、99% 分位 +29.2% |
| 切分（依月份） | 訓練 2001-02 → 2015-12（179 個月）／驗證 2016-01 → 2020-12（60）／測試 2021-01 → 2025-12（60） |

**資料檢查的結果：**
- `Close` 和 `Adj Close` 完全相同，而且已經還原分割**和股利**（例如 XOM 2000 年初是 17.14），所以報酬是總報酬。副作用是早期的成交金額會被低估。
- 單日漲跌超過 50% 的有 40 筆，幾乎都是真實事件，例如 AIG 2008-09-15、APA 2020-03-09、GL 2024-04-11。唯一可疑的是 **JCI 2007-07-02 −53%**，很可能是 Tyco 分拆後價格沒有還原。
- **存活者偏差：** 股票池是現任成分股。2000 年只有 332 檔有資料，裡面還有 2021 年才上市的 HOOD。

## 4. EDA 結果（§4，只用訓練段）

| 假說 | 特徵 | 月度 IC [NW t] | 和假說一致？ |
|---|---|---|---|
| H1 動能 + | mom_12_1 / mom_6_1 | +0.005 [0.38] / −0.014 [−1.10] | ✗ U 字形，過去輸家反彈（2009） |
| H2 短期反轉 − | r_1m / r_1w | −0.021 [−2.50] / −0.014 [−1.89] | ✓ |
| H3 低波動 − | vol_60d / dvol_60d | +0.024 [1.39] / +0.027 [1.55] | ✗ 方向相反 |
| H4 成交量 | log_dollar_vol | −0.046 [−6.28] | 方向對，但很可能是存活者偏差 |
| H5 52 週高點 + | high52_ratio | −0.028 [−1.76] | ✗ 方向相反 |
| — | log_price | −0.057 [−7.36] | 最強，很可能是存活者偏差 |

- VIF：vol_60d 和 dvol_60d 約 16；log_volume_1m 和 log_dollar_vol 約 11。兩組各自高度重複。
- 圖：`outputs/figures/eda_quintiles.png`、`eda_corr.png`。文獻對照見 `docs/related_work.md`。

## 5. 調參（§5.2）

- 搜尋範圍：max_depth {2,3,4,6,None} × learning_rate {0.01,0.05} × min_samples_leaf {100,500,1000}，樹的數量由早停決定。用 5 折 purged TimeSeriesSplit（gap 1 個月），以 PR-AUC 為目標。
- **選定：** depth 2、lr 0.01、leaf 500、780 棵樹，CV PR-AUC **0.2892 ± 0.0135**。
- 30 組參數只差 0.0026，遠小於折間標準差 0.013，曲線很平坦。深樹（6 / None）略差。圖：`outputs/figures/tuning_curves.png`。

## 6. 主要結果（§7.1，驗證段 2016–2020）

| 方法 | CV PR-AUC | CV P@20% | 驗證段 PR-AUC | 驗證段 P@20% | IC [NW t] | 年化超額（扣成本） | Sharpe |
|---|---|---|---|---|---|---|---|
| 隨機 | 0.202 ± 0.001 | 20.1% | 0.201 | 20.2% | −0.000 [−0.05] | −1.6% | 1.10 |
| 12-1 動能 | 0.230 ± 0.018 | 24.8% | 0.214 | 22.3% | −0.016 [−0.65] | +1.6% | 1.30 |
| 波動度 vol_60d | 0.277 ± 0.014 | 30.5% | 0.279 | 30.2% | 0.045 [1.67] | +12.7% | 1.27 |
| 單特徵 LR | 0.213 ± 0.011 | 22.3% | 0.214 | 22.3% | −0.016 [−0.65] | +1.6% | 1.30 |
| 隨機森林（raw） | 0.285 ± 0.016 | 30.8% | 0.284 | 31.0% | 0.044 [1.83] | +12.9% | 1.25 |
| GBM（raw） | 0.285 ± 0.017 | 30.9% | 0.285 | 31.2% | 0.044 [1.84] | +13.4% | 1.28 |
| **Ours（GBM + 特徵）** | **0.289 ± 0.015** | **31.4%** | **0.291** | **31.4%** | **0.047 [1.92]** | **+14.1%** | 1.28 |
| 等權市場 | — | — | — | — | — | 0 | 1.20 |

**Ours 和各 baseline 的差異檢定**（月度序列，Newey-West t；括號內為 block bootstrap 95% CI）：

| Ours 減… | IC 差 | 月報酬差 |
|---|---|---|
| 隨機 | +0.047, p=0.054 | +1.31%, **p=0.003** |
| 12-1 動能 | +0.063, p=0.15 | +1.04%, **p=0.042** |
| 波動度 vol_60d | +0.002, p=0.78 | +0.11%, p=0.23 |
| 隨機森林（raw） | +0.004, p=0.30 | +0.10%, p=0.061 |
| GBM（raw） | +0.003, p=0.43 | +0.06%, p=0.32 |

## 7. 目前的主要發現

1. **沒有任何方法通過決策門檻。** Ours 的超額報酬 14.1% 遠高於 3%，但 IC 的 t 只有 1.92，低於 2。
2. **PR-AUC 大部分在預測波動度。** 單用 vol_60d 就有 0.280（訓練段），而且它預測後 20% 也一樣準（0.261）。高波動股本來就比較常落在兩端。所以 PR-AUC 和 P@20% 會高估選股能力，IC 和超額報酬比較誠實。
3. **Ours 贏波動度和 raw 模型的幅度不顯著**。目前的選股能力大部分是「買高波動股」，工程特徵多貢獻多少還沒有證據。
4. **存活者偏差影響很大。** 等權市場 2016–2020 年化 21.9%，連隨機選股 Sharpe 都有 1.10。高波動但今天還在指數裡的股票，事後看來就是贏家。
5. 單特徵 LR 在驗證段等於動能排序（單一特徵不改變排序）。但有幾折 CV 學到負的係數，所以 CV IC 是 −0.023。

**已做的設計決定：**
- 保留 log_price、log_dollar_vol（選項 2），改用消融實驗「C - size/price」估計存活者偏差的貢獻。
- Simple baseline 加入「依 vol_60d 排序」。
- 測試段只在所有決定都定案後跑一次（`--final-test`）。

---

## 8. 待完成的程式工作與分工

**範圍：** 我們只負責程式。要交付的是程式碼、結果表和圖（`outputs/`），以及符合規定的 GitHub repo（程式、資料取得方式、簡短 README）。論文和投影片由其他組員負責。
**建議時程：** **12/20 code freeze**，把最終的表和圖交給寫論文的人。最後截止日是 12/28 23:59。
**執行時間參考：** data 約 3 分鐘、tune 約 10 分鐘、main / ablation 各幾分鐘。重跑的成本很低，所以有改動時直接重跑就好。

### 成員 A：實驗與評估
| # | 工作 | 產出 | 預計完成 |
|---|---|---|---|
| A1 | 等 B2 完成後，重跑 `main`（累積報酬圖已經加上 vol_60d、修好 y 軸） | `main_results_val`、`cum_returns_val.png` | 12/14 |
| A2 | 跑 `ablation`：Set A/B/C、逐群移除、**C - size/price**（估計存活者偏差的貢獻）、**C - risk**（拿掉波動度還剩多少能力） | `ablation_val.csv`、`ablation_slices_val.csv` | 12/14 |
| A3 | 跑 `analysis`：permutation importance + forest plot、規模/年度分段、誤差案例 | `perm_importance_val`、`slices_val`、`error_cases_val` | 12/15 |
| A4 | **新增：波動度中性的評估。** 在 `metrics.evaluate` 加一個指標：每月把 score 對 vol_60d 做截面回歸，用殘差算 IC（或改成在 vol 五分位內算 IC 再平均），加進 main 主表。用來直接回答「扣掉波動度之後，模型還有沒有選股能力」 | 主表新增 `vol_neutral_ic` 欄 | 12/16 |
| A5 | **新增：成本和組合敏感度。** 單邊成本 0 / 10 / 20 / 50 bps，加上多空組合（`backtest.portfolio_returns(long_short=True)` 已經支援），輸出一張補充表 | `cost_sensitivity_val.csv` | 12/16 |
| A6 | 跑 `walkforward`，**新增**把 vol_60d 排序和 GBM（raw）也放進 walk-forward，比較 2008 / 2020 / 2022 三個市場階段 | `walkforward_*.csv`、累積報酬圖 | 12/17 |
| A7 | **新增：CV 折間的 paired test。** 把每個方法 5 折的指標做 paired t-test（PDF p.14 的範例格式），輸出 Ours 對各 baseline 的 p 值 | `cv_paired_tests.csv` | 12/17 |
| A8 | **C1 定案後**跑 `--steps main ablation analysis --final-test`，**只跑一次**，並把結果填進 README | `*_test.csv`、`*_test.png` | 12/19 |

### 成員 B：資料品質、可靠性與延伸
| # | 工作 | 產出 | 預計完成 |
|---|---|---|---|
| B1 | **新增：防洩漏的單元測試**（`tests/`，用 pytest）：(1) 改動 *t* 之後的價格，*t* 的特徵必須完全不變；(2) label 剛好等於 *t+2…t+22* 的報酬；(3) CV 每一折的驗證月份都在訓練月份之後，而且中間有 1 個月的 gap；(4) 截面標準化只用同一個月的資料 | `tests/test_leakage.py`，全部通過 | 12/15 |
| B2 | **新增：資料排除清單。** 在 `config.py` 加 `EXCLUDE = [("JCI", "2007-07")]`（Tyco 分拆沒有還原），`data` 步驟自動排除。重跑 `data`，記錄排除前後的差異。**先做這項，A 再跑 A1–A3** | `config.py`、更新後的 panel | 12/14 |
| B3 | **新增：風險調整 label 實驗。** 加 `LABEL_MODE = "raw" \| "vol_adj"`，`vol_adj` 改成用 `fwd_ret / vol_60d` 排名取前 20%。在驗證段跑 main，看 PR-AUC 被波動度灌高的問題會不會消失 | `main_results_val_voladj.csv` | 12/17 |
| B4 | **新增：加強誤差分析。** 在 `error_cases` 加上持有期間的實際波動、前一個月的報酬、和月度 IC 的關係；畫「殘差 vs 特徵」或「殘差 vs 時間」的圖，找出誤差的共同模式 | 擴充後的 `error_cases_*.csv`、殘差圖 | 12/17 |
| B5 | （可選）**產業分段：** 從公開的 S&P 500 成分股清單取得 GICS 產業，存成 `data/sectors.csv`，加進 `slice_performance` | 產業分段表 | 12/18 |
| B6 | （可選）**MLP 延伸：** 用 sklearn `MLPClassifier` 加一個小型神經網路，對照 Gu et al. (2020)。要用同樣的切分和 CV | 主表新增一列 | 12/18 |
| B7 | **新增：輸出給寫論文的人。** `save_table` 同時輸出 LaTeX 版（`outputs/tables/*.tex`，最佳值粗體）；寫一個從頭重現所有結果的腳本（`run_all.ps1` 或 `Makefile`）；`requirements.txt` 鎖定版本 | `.tex` 表、重現腳本 | 12/19 |

### 兩人一起
| # | 工作 | 預計完成 |
|---|---|---|
| C1 | 看完 A2–A7、B3 的結果，**凍結所有設計**（特徵集、label、參數、baseline），然後才讓 A8 跑測試段 | 12/18 |
| C2 | **Code freeze：** 更新 README 的結果（包括測試段），把 `outputs/` 的表和圖交給寫論文的人 | 12/20 |
| C3 | 整理 repo：`.gitignore` 排除 `data/*.pkl` 等快取；由沒寫過那部分程式的人在乾淨環境 clone 下來，從頭跑一次確認可以重現 | 12/20 |

**相依關係：** B2 → A1–A3（資料改了要重跑）→ A4–A7、B3、B4 → C1 → A8 → C2、C3。B1、B5、B6、B7 可以隨時並行。

---

## 9. 已知限制
- **存活者偏差：** 股票池是現任 S&P 500 成分股，過去被剔除的公司都不在資料裡，報酬很可能被高估。
- 月內權重漂移沒有算進換手率。股利還原價會讓早期的成交金額偏低。
- PR-AUC 和 P@20% 會被「預測波動度」灌高，判斷選股能力要以 IC 和超額報酬為主。
