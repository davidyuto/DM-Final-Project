# Related work comparison (draft for §2 and §4)

Status column: **abstract** = number confirmed from the abstract or publisher page;
**to check** = must be confirmed against the full text before it goes into the paper.

## 1. Prior methods

| Work | Data | Features | Model / strategy | Reported result | Status |
|---|---|---|---|---|---|
| Jegadeesh & Titman (1993) | US stocks, 1965–1989 | Past 3–12 month return | Buy past winners, sell past losers; hold 3–12 months | Significant positive returns. 6-month/6-month example earns about 1%/month | abstract (1%/month figure: to check) |
| George & Hwang (2004) | US stocks | Price / 52-week high | Rank by nearness to 52-week high | Predicts returns better than past returns; does not reverse in the long run | abstract |
| Krauss, Do & Huck (2017) | S&P 500 constituents **without survivorship bias**, 1992–2015, daily | Lagged returns | DNN, GBT, RF, ensemble; long top-k / short bottom-k, k = 10 | Ensemble > 0.45%/day before costs; profits fall and are sometimes negative in later years | abstract |
| Fischer & Krauss (2018) | Same S&P 500 setup, 1992–2015, daily | Lagged returns | LSTM vs RF, DNN, logistic regression | Sharpe 5.8 before costs; after 2010 profits fluctuate around zero after costs | abstract |
| Gu, Kelly & Xiu (2020) | ~30k US stocks, 1957–2016, monthly | 94 firm characteristics plus macro variables | OLS, ENet, RF, GBRT, NN1–NN5 | Value-weighted long-short decile NN, annualized Sharpe 1.35. Top predictors are momentum, liquidity and volatility | abstract (sample size and predictor list: to check) |
| Rasekhschaffe & Jones (2019) | Large international universe, monthly | ~194 firm-level variables | Combinations of several ML algorithms | ML alpha clearly larger than linear regression. Some of the alpha comes from factor timing | abstract (">1% monthly net" is a secondary source: to check) |

**How this project differs:**
1. **Same universe as Krauss et al. / Fischer & Krauss, but a different horizon.** They predict daily and turnover is high. We predict monthly, with a 1-day execution gap and 10 bps costs, so after-cost results are more realistic.
2. **Narrower inputs than Gu et al.** We use 15 price-volume features with no fundamentals. The question is how much of the signal those features alone can capture.
3. **Explicit treatment of survivorship bias.** Krauss et al. remove it. Our data cannot, so we measure its effect as a finding (see 2b).

## 2. Our EDA (training portion 2001-02 to 2015-12, 179 months) vs the literature

Monthly Spearman IC, Newey-West t in brackets. Q5−Q1 = mean forward return of top quintile minus bottom quintile (%/month, read from `outputs/figures/eda_quintiles.png`).

| Hypothesis | Literature | Our feature | IC [t] | Q5−Q1 | Agrees? |
|---|---|---|---|---|---|
| H1 momentum + | Jegadeesh & Titman 1993 | mom_12_1 | +0.005 [0.38] | ≈ −0.3 | **No** (U-shape: past losers did best) |
| | | mom_6_1 | −0.014 [−1.10] | ≈ −0.5 | **No** |
| H2 short-term reversal − | (reversal literature) | r_1m | −0.021 [−2.50] | ≈ −0.3 | **Yes**, significant |
| | | r_1w | −0.014 [−1.89] | ≈ −0.4 | Yes, borderline |
| H3 low volatility − | (low-volatility anomaly) | vol_60d | +0.024 [1.39] | ≈ +1.3 | **No**, opposite sign |
| | | dvol_60d | +0.027 [1.55] | ≈ +1.3 | **No** |
| H5 52-week high + | George & Hwang 2004 | high52_ratio | −0.028 [−1.76] | ≈ −1.2 | **No**, opposite sign |
| Size / liquidity | Gu et al. 2020 (liquidity is a top predictor) | log_dollar_vol | −0.046 [−6.28] | ≈ −1.3 | Same direction, but magnitude is suspicious (see 2b) |
| — | — | log_price | −0.057 [−7.36] | ≈ −1.9 | Strongest feature (see 2b) |

### 2a. Why momentum and low-vol fail here
* 2001–2015 covers the momentum crash after March 2009 (past losers rebounded sharply) and the dot-com unwind. The U-shape in momentum and the high-vol premium fit that history. Daniel & Moskowitz (2016, *JFE*, "Momentum crashes") is the reference to check and cite.
* This is a **hypothesis check, not a failure.** GBM can learn U-shapes and interactions with volatility that a linear momentum sort cannot. That gives a data-driven justification for §5.2.

### 2b. Warning: survivorship-bias signature
`log_price` and `log_dollar_vol` are the two most significant features (|t| > 6). The universe is
**today's** S&P 500. A stock that was cheap or illiquid in 2001 and is in the index today must have
grown a lot in between. So "small/cheap in the past → high future return" is partly built in by how the sample was selected, and it is not an exploitable signal. The dividend-adjusted price makes this worse: historical prices of high-dividend stocks are pushed down.

Options (decide before `tune`):
1. Drop `log_price` from Set C and keep `log_dollar_vol` only as a slice variable. Most conservative.
2. Keep them and report an ablation "C without size/price" as an estimate of how much of the result comes from the bias. This makes a good §8/§9 discussion.

### 2c. Redundancy (VIF, training portion)
vol_60d / dvol_60d have VIF ≈ 16; log_volume_1m / log_dollar_vol ≈ 11. Each pair carries roughly the same
information. Consider keeping one of each pair, or note that permutation importance splits credit between correlated features.

## 3. References (BibTeX keys to create)
* Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers: Implications for stock market efficiency. *Journal of Finance*, 48(1), 65–91. doi:10.1111/j.1540-6261.1993.tb04702.x
* George, T. J., & Hwang, C.-Y. (2004). The 52-week high and momentum investing. *Journal of Finance*, 59(5), 2145–2176. doi:10.1111/j.1540-6261.2004.00695.x
* Krauss, C., Do, X. A., & Huck, N. (2017). Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500. *European Journal of Operational Research*, 259(2), 689–702. doi:10.1016/j.ejor.2016.10.031
* Fischer, T., & Krauss, C. (2018). Deep learning with long short-term memory networks for financial market predictions. *European Journal of Operational Research*, 270(2), 654–669.
* Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2274.
* Rasekhschaffe, K. C., & Jones, R. C. (2019). Machine learning for stock selection. *Financial Analysts Journal*, 75(3), 70–88. doi:10.1080/0015198X.2019.1596678
* (to check) Daniel, K., & Moskowitz, T. J. (2016). Momentum crashes. *Journal of Financial Economics*.
