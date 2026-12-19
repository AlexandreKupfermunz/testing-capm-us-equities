# Testing the CAPM on Large U.S. Equities

**Is the model wrong, or are the estimators?**

Alexandre Kupfermunz · Asset Pricing, KU Leuven · Full report: [`Report.pdf`](Report.pdf)

This started as a group assignment with Téo Kechad-Santin and Paul Morelle, who worked on the analysis and interpretation of the results. I wrote the code and this version of the report.

The naive CAPM test on large U.S. stocks gives a clear rejection: the slope on beta is negative. This project asks whether that rejection comes from the model or from the way it is estimated. I fix the econometric problems one at a time (survivorship bias, errors in variables, look-ahead in betas, estimation error in portfolio weights) and check which conclusions survive.

## Main findings

| Question | Naive answer | After corrections |
|---|---|---|
| Price of beta risk (γ₁) | −0.36 %/month, t = −2.9 (CAPM rejected, t = −7.7 vs. market premium) | +0.35 %/month with rolling betas and beta portfolios. Not different from the premium, but not from zero either |
| Intercept (γ₀) | 0.82 %/month, t = 5.2 | Not significant with Fama-MacBeth and rolling betas |
| Joint test, 10 beta portfolios | | GRS F(10, 229) = 1.33, p = 0.21 |
| Specific risk (γ₃) | Significant (t = −4.0) | Not significant (\|t\| < 1). Driven by the unbalanced panel |
| Value effect | Alpha on log(B/M): t = 1.65 | Disappears without two internet firms or with FF3. HML loadings track B/M closely (t = 6.9) |
| Best out-of-sample portfolio | Tangency: Sharpe 0.37 | GMV rules: Sharpe 0.96 to 1.14 vs. market 0.86, but not significant (block bootstrap p ≥ 0.17) |

**Bottom line.** The naive rejection does not survive a correct estimation. But the corrected tests have low power: with 300 months, an alpha must be about 11 % per year to be significant. Not rejecting the CAPM is not evidence that it holds.

**Recommendation.** A long-only global minimum variance portfolio, rebalanced yearly. It does not use estimated means (the noisiest input). Out of sample (2010-2024) it has a Sharpe of 0.96, volatility of 12.1 % vs. 15.1 % for the market, and no leverage.

## Data and sample

- **Universe:** 100 largest U.S. firms by market cap in December 1999 (CRSP, NYSE/AMEX/Nasdaq, share classes summed per firm). Fixing the universe in 1999 avoids survivorship and look-ahead bias.
- **Period:** January 2000 to December 2024 (300 months), delisting returns included.
- **Filter:** at least 36 months of data, which leaves 89 firms (only 58 survive all 300 months). Robustness with 24 and 60 months in the appendix.
- **Market and risk-free rate:** CRSP value-weighted index and one-month T-bill (Kenneth French data library).
- **Book-to-market:** Fama-French book equity from Compustat, fiscal year ending by June 1999, linked with the CRSP-Compustat link table.

## Methods

1. **Time-series betas** by OLS, with OLS and Newey-West standard errors.
2. **Cross-sectional tests:** naive second pass, 10 beta-sorted portfolios (Black, Jensen and Scholes), Fama-MacBeth with fixed and rolling 60-month betas, GRS joint test.
3. **Mean-variance frontier** in sample, with and without short sales.
4. **Out-of-sample backtest (2010-2024):** 1/N, GMV and tangency portfolios with sample covariance, Ledoit-Wolf shrinkage and no-short constraints. 120-month rolling window, yearly rebalancing.
5. **Sharpe ratio test:** circular block bootstrap (10,000 draws, 6-month blocks).
6. **Value effect:** CAPM alphas regressed on B/M (HC1 standard errors), Fama-French three-factor model, joint test on five B/M portfolios.
7. **Robustness:** minimum history of 24, 36 and 60 months.

## Figures

| Security market line | Mean-variance frontier |
|---|---|
| ![SML](results/figures/sml.png) | ![Frontier](results/figures/mean_variance.png) |

| CAPM alpha vs. book-to-market | Out-of-sample wealth |
|---|---|
| ![Alpha vs B/M](results/figures/alpha_bm.png) | ![OOS wealth](results/figures/oos_wealth.png) |

## Repository structure

```
src/
  data/          download.py (WRDS), build_sample.py (top 100, excess returns)
  estimation/    time_series_betas, cross_section, fama_macbeth, book_to_market,
                 alpha_value, ff3, robustness
  portfolio/     optimizers, beta_sorted, frontier, backtest, sharpe_bootstrap
  plots/         plot_sml.R, plot_portfolios.R, plot_value.R
data/
  raw/           WRDS downloads (not in the repo)
  processed/     sample and intermediate tables (not in the repo)
results/
  tables/        result tables used in the report (csv, not in the repo)
  figures/       figures used in the report (png)
report/          main.tex (LaTeX source of Report.pdf)
Report.pdf       final report
```

## Reproducing the results

The data come from WRDS (CRSP, Compustat, CRSP-Compustat link, Fama-French factors). They are licensed, so `data/` and the csv tables are not in the repository. You need a WRDS account: set your username in `src/data/download.py`.

Requirements: Python 3.12 (`pip install -r requirements.txt`) and R with ggplot2.

Run from the repository root, in this order:

```bash
python src/data/download.py               # needs WRDS
python src/data/build_sample.py
python src/estimation/time_series_betas.py
python src/portfolio/beta_sorted.py
python src/estimation/cross_section.py
python src/estimation/fama_macbeth.py
python src/portfolio/frontier.py
python src/portfolio/backtest.py
python src/estimation/book_to_market.py
python src/estimation/alpha_value.py
python src/estimation/ff3.py
python src/estimation/robustness.py
python src/portfolio/sharpe_bootstrap.py
Rscript src/plots/plot_sml.R
Rscript src/plots/plot_portfolios.R
Rscript src/plots/plot_value.R
```

To compile the report: `cd report`, then run `pdflatex main.tex` twice (figures are read from `../results/figures/`).

## Limitations and next steps

- **Low power:** 300 months and 89 stocks. Large standard errors, not proof that the CAPM holds.
- **Sample:** one formation date, unbalanced panel, and the frontier and backtest use surviving firms only. The sample starts at the top of the internet bubble.
- **Roll critique:** the CRSP index is only a proxy for the true market portfolio.
- **No Shanken correction** on Fama-MacBeth standard errors, and no transaction costs in the backtest.

Next steps: a conditional CAPM with time-varying betas (DCC-GARCH or Kalman filter), a larger universe rebuilt every year, and sub-period analysis (for example without 2000-2002).
