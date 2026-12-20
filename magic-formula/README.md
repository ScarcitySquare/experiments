# Magic Formula (2017–2026 Zero-Lookahead Study)

A 10-year (`2017–2026`) point-in-time evaluation of Joel Greenblatt's Magic Formula across `4,022` NYSE and NASDAQ equities with complete daily price history and SEC EDGAR XBRL filings (`filed`-date aligned, `10 bps` per-side transaction costs).

For the full narrative, charts, and discussion, read the post: **[Does the Magic Formula Still Work? As of Late 2026](http://scarcitysquare.com/posts/magic-formula-2026/)**.

A video version of this study is on the [ScarcitySquare YouTube channel](https://www.youtube.com/@ScarcitySquare): **[Does the Magic Formula Still Beat the Market? (2017–2026 Backtest)](https://youtu.be/SNKRYjuQVtw)**.

Contact: [contact@scarcitysquare.com](mailto:contact@scarcitysquare.com)

## Key Findings

- **Excess Return Over the Base Pool:** Inside an equal-weighted Quality Base averaging `468` eligible stocks (`12.74%/yr`), both 50/50 Quality + Valuation rules deliver substantial excess return: **Original MF (`ROIC + EBIT/EV`, Ann 30)** compounds at **`17.98%/yr`** (`0.64` Sharpe) and **Our Ranking (`ROA + ROE + E/P`, Ann 30)** at **`19.31%/yr`** (`0.69` Sharpe), versus **`12.19%/yr`** for the S&P 500.
- **Rate-Hike Cushion vs. Liquidity Shocks:** The formula does not beat the NASDAQ-100 (`18.44%/yr`) on raw return or March 2020 drawdown (`-41.5%` vs. `-28.0%`), but it cushioned the 2022 rate-hike bear (`-6.9%` vs. `-33.0%` NDX). Blended `50/50` with the NASDAQ-100 (`0.71` daily correlation), it achieves `18.7%/yr` with a `0.71` Sharpe and `-34.5%` max drawdown.
- **Ranks vs. Raw Normalized Scores:** Percentile ranks cleanly isolate the top decile (`D10` achieves `0.60–0.66` Sharpe at the 1-year horizon), but **clipped $z$-scores (`OG_Z`, `Our_Z`) carry more than double the linear predictive power** (`r = +0.041`, $p \le 0.01$ vs. `r = +0.018–0.019`, $p > 0.22$) because ranking flattens the right tail.
- **5-Factor Attribution & Theoretical Optimum:** Homemade 5-factor regressions (`MKT`, `SMB`, `VAL`, `QUAL`, `MOM`) explain `87%–88%` of daily variance while leaving `+4.1%` to `+5.3%/yr` of residual alpha. Sweeping concentration (`N = 1..40`) shows `N = 10–15` is the risk-adjusted Sharpe plateau (`24.70%/yr`, `0.81` Sharpe at `N = 11`).

## How to Run the Code

See **[`Magic_Formula_Blog_Post.ipynb`](Magic_Formula_Blog_Post.ipynb)** for the complete, runnable walkthrough. All universe filters (`UNIVERSE_GATE`), transaction-cost/horizon settings (`BACKTEST_CFG`), and module calls (`src/data_pipeline.py`, `src/backtest.py`, `src/analysis.py`) are explicitly configured in the first cell.

```bash
pip install -r requirements.txt
export MF_CACHE_DIR=/path/to/pit_cache   # directory with pit_nyse_nasdaq_prices.pkl & pit_nyse_nasdaq_sec.pkl
jupyter notebook Magic_Formula_Blog_Post.ipynb
```

Run type checks and the unit test suite (no external cache required):

```bash
mypy src tests
python -m unittest discover -s tests -v
```

## Structure

- [`Magic_Formula_Blog_Post.ipynb`](Magic_Formula_Blog_Post.ipynb) — End-to-end notebook reproducing all tables and figures
- [`src/data_pipeline.py`](src/data_pipeline.py) — Point-in-time SEC filing alignment, matrix builder, and eligibility gate
- [`src/backtest.py`](src/backtest.py) — Portfolio simulator, decile analysis, 5-factor attribution, and hyperparameter grid
- [`src/analysis.py`](src/analysis.py) — Scatterplots, decile plots, factor charts, and optimum comparison plots
- [`tests/`](tests/) — Unit tests covering PIT alignment, gating, backtest engine, and plotting
- [`figures/`](figures/) — Generated PNG figures

## Disclaimer

This study is research and education, not investment advice. Backtested results are not a forecast, and past performance does not predict future returns. The sample has known limits, including survivorship bias from using currently listed tickers.

## License

The code in this repository is released under the [MIT License](../LICENSE).
