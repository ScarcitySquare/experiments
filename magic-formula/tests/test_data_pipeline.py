from __future__ import annotations

import os
import pickle
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.data_pipeline import DEFAULT_GATE, align_pit, load_pit_panel, opt1_mask, rk, zscore_clip
from tests.helpers import make_synthetic_panel


class TestDataPipeline(unittest.TestCase):
    def test_align_pit_no_lookahead_and_deduplicates(self) -> None:
        idx = pd.bdate_range('2022-01-03', periods=10)
        # Filing on day 3 (2022-01-05) with duplicate timestamp keeping 'last',
        # and a second filing on day 7 (2022-01-11).
        filings = pd.Series(
            [100.0, 120.0, 200.0],
            index=pd.DatetimeIndex(['2022-01-05', '2022-01-05', '2022-01-11']),
        )
        aligned = align_pit(filings, idx)
        self.assertEqual(len(aligned), len(idx))
        # Before first filing: strictly NaN (zero lookahead)
        self.assertTrue(aligned.iloc[0:2].isna().all())
        # From first filing until second filing: 120.0 (kept 'last')
        self.assertTrue((aligned.iloc[2:6] == 120.0).all())
        # From second filing onward: 200.0
        self.assertTrue((aligned.iloc[6:] == 200.0).all())

    def test_align_pit_weekend_holiday_and_unsorted(self) -> None:
        # Trading days: Thu 2022-01-06, Fri 2022-01-07, Mon 2022-01-10, Tue 2022-01-11
        idx = pd.DatetimeIndex(['2022-01-06', '2022-01-07', '2022-01-10', '2022-01-11'])
        # Unsorted filings including a Saturday filing (2022-01-08, non-trading day)
        filings = pd.Series(
            [200.0, 100.0],
            index=pd.DatetimeIndex(['2022-01-08', '2022-01-06']),
        )
        aligned = align_pit(filings, idx)
        # Thu & Fri see the 2022-01-06 filing (100.0); Saturday's filing must NOT leak to Friday
        self.assertEqual(aligned.loc['2022-01-06'], 100.0)
        self.assertEqual(aligned.loc['2022-01-07'], 100.0)
        # Next trading day (Monday) picks up Saturday's filing
        self.assertEqual(aligned.loc['2022-01-10'], 200.0)
        self.assertEqual(aligned.loc['2022-01-11'], 200.0)

    def test_align_pit_handles_none_or_empty(self) -> None:
        idx = pd.bdate_range('2022-01-03', periods=5)
        self.assertTrue(align_pit(None, idx).isna().all())
        self.assertTrue(align_pit(pd.Series(dtype=float), idx).isna().all())

    def test_rk_percentile_ordering(self) -> None:
        arr = np.array([10.0, 30.0, 20.0, 40.0])
        ranks = rk(arr)
        self.assertTrue(np.all((ranks > 0.0) & (ranks <= 1.0)))
        self.assertLess(ranks[0], ranks[2])
        self.assertLess(ranks[2], ranks[1])
        self.assertLess(ranks[1], ranks[3])

    def test_zscore_clip_outliers_nans_infs_and_constant(self) -> None:
        x = np.array([0.0, 1.0, 2.0, np.nan, 1000.0])
        z = zscore_clip(x, clip=2.5)
        self.assertTrue(np.isnan(z[3]))
        self.assertLessEqual(float(np.nanmax(z)), 2.5)
        self.assertGreaterEqual(float(np.nanmin(z)), -2.5)

        inf_arr = np.array([1.0, 2.0, np.inf])
        z_inf = zscore_clip(inf_arr, clip=3.0)
        self.assertAlmostEqual(float(z_inf[2]), 3.0)
        self.assertTrue(np.isfinite(z_inf).all())

        const = np.array([5.0, 5.0, 5.0])
        self.assertTrue(np.allclose(zscore_clip(const), 0.0))

        all_nan = np.array([np.nan, np.nan])
        self.assertTrue(np.allclose(zscore_clip(all_nan), 0.0))

    def test_opt1_mask_enforces_every_threshold(self) -> None:
        panel = make_synthetic_panel(n_days=40, n_tics=5, start_idx=5)
        t = 10
        # Baseline: all 5 tickers pass
        self.assertTrue(bool(opt1_mask(panel, t).all()))

        checks = [
            ('hist_ok', 0.0),
            ('close', DEFAULT_GATE['min_price'] - 0.1),
            ('mc', DEFAULT_GATE['min_mkt_cap'] - 1_000_000.0),
            ('dv_m', DEFAULT_GATE['min_dollar_volume_m'] - 0.1),
            ('vol20', DEFAULT_GATE['max_vol_20d'] + 0.05),
            ('ev', -1.0),
            ('roic', 0.0),
            ('roic', DEFAULT_GATE['max_roic'] + 0.1),
            ('ey_ev', 0.0),
            ('ey_ev', DEFAULT_GATE['max_ebit_ev'] + 0.1),
            ('roa', DEFAULT_GATE['min_roa'] - 0.01),
            ('roa', DEFAULT_GATE['max_roa'] + 0.1),
            ('roe', DEFAULT_GATE['min_roe'] - 0.01),
            ('ey_ep', np.nan),
        ]
        for key, bad_val in checks:
            p_copy = make_synthetic_panel(n_days=40, n_tics=5, start_idx=5)
            p_copy['mats'][key][t, 0] = bad_val
            mask = opt1_mask(p_copy, t)
            self.assertFalse(bool(mask[0]), msg=f'Expected ticker 0 to fail for {key}={bad_val}')
            self.assertTrue(bool(mask[1:].all()), msg=f'Expected tickers 1..4 to pass for {key}={bad_val}')

    def test_load_pit_panel_end_to_end(self) -> None:
        dates = pd.bdate_range('2016-01-04', '2018-06-29')
        n = len(dates)
        spx_df = pd.DataFrame({'Close': np.linspace(2000.0, 2700.0, n)}, index=dates)
        ndx_df = pd.DataFrame({'Close': np.linspace(4500.0, 7000.0, n)}, index=dates)
        aaa_df = pd.DataFrame(
            {
                'Close': np.linspace(20.0, 35.0, n),
                'Volume': np.full(n, 2_000_000.0),
            },
            index=dates,
        )
        prices = {'^GSPC': spx_df, '^NDX': ndx_df, 'AAA': aaa_df}

        filing_dates = pd.DatetimeIndex(['2016-06-01', '2017-06-01'])
        sec_data = {
            'AAA': {
                'ni_ttm': pd.Series([2e8, 2.5e8], index=filing_dates),
                'ebit_ttm': pd.Series([3e8, 3.5e8], index=filing_dates),
                'eps_ttm': pd.Series([2.0, 2.5], index=filing_dates),
                'assets': pd.Series([2e9, 2.1e9], index=filing_dates),
                'equity': pd.Series([1e9, 1.1e9], index=filing_dates),
                'debt': pd.Series([2e8, 2e8], index=filing_dates),
                'cash': pd.Series([1e8, 1.5e8], index=filing_dates),
                'shares': pd.Series([1e8, 1e8], index=filing_dates),
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, 'pit_nyse_nasdaq_prices.pkl'), 'wb') as f:
                pickle.dump(prices, f)
            with open(os.path.join(tmpdir, 'pit_nyse_nasdaq_sec.pkl'), 'wb') as f:
                pickle.dump(sec_data, f)

            panel = load_pit_panel(tmpdir, start_date='2017-01-03', rf_annual=0.04)

        self.assertEqual(panel['tics'], ['AAA'])
        self.assertEqual(panel['n_days'], n)
        self.assertEqual(panel['n_tics'], 1)
        self.assertAlmostEqual(panel['rf_d'], 0.04 / 252.0)
        # Before first filing (index 0 in 2016-01), ROA must be NaN (no lookahead)
        self.assertTrue(np.isnan(panel['mats']['roa'][0, 0]))
        # At start_idx (2017-01-03), ROA is populated from 2016-06-01 filing
        self.assertTrue(np.isfinite(panel['mats']['roa'][panel['start_idx'], 0]))

    def test_load_pit_panel_tz_mismatch_gaps_and_zero_denominators(self) -> None:
        dates = pd.bdate_range('2016-01-04', '2017-06-30')
        n = len(dates)
        spx_df = pd.DataFrame({'Close': np.linspace(2000.0, 2400.0, n)}, index=dates)
        ndx_df = pd.DataFrame({'Close': np.linspace(4500.0, 5500.0, n)}, index=dates)

        # Ticker with tz-aware index, late IPO (starts at day 30), and an 8-day halt gap (>5d ffill limit)
        tz_dates = dates.tz_localize('America/New_York')
        close_vals = np.linspace(20.0, 30.0, n)
        close_vals[:30] = np.nan
        close_vals[100:108] = np.nan
        gap_df = pd.DataFrame(
            {'Close': close_vals, 'Volume': np.full(n, 1_000_000.0)},
            index=tz_dates,
        )
        prices = {'^GSPC': spx_df, '^NDX': ndx_df, 'GAP': gap_df}

        # Zero equity, zero assets, missing ebit_ttm (must fall back to ni_ttm without inf)
        filing_dates = pd.DatetimeIndex(['2016-06-01'])
        sec_data = {
            'GAP': {
                'ni_ttm': pd.Series([1e8], index=filing_dates),
                'ebit_ttm': None,
                'eps_ttm': pd.Series([1.0], index=filing_dates),
                'assets': pd.Series([0.0], index=filing_dates),
                'equity': pd.Series([-5e7], index=filing_dates),
                'debt': pd.Series([0.0], index=filing_dates),
                'cash': pd.Series([0.0], index=filing_dates),
                'shares': pd.Series([1e8], index=filing_dates),
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, 'pit_nyse_nasdaq_prices.pkl'), 'wb') as f:
                pickle.dump(prices, f)
            with open(os.path.join(tmpdir, 'pit_nyse_nasdaq_sec.pkl'), 'wb') as f:
                pickle.dump(sec_data, f)
            panel = load_pit_panel(tmpdir, start_date='2017-01-03')

        # Pre-IPO remains NaN
        self.assertTrue(np.isnan(panel['mats']['close'][0, 0]))
        # Within 5-day ffill limit (day 102) is filled, beyond limit (day 106) is NaN
        self.assertTrue(np.isfinite(panel['mats']['close'][102, 0]))
        self.assertTrue(np.isnan(panel['mats']['close'][106, 0]))
        # Zero assets / negative equity must produce NaN, never +/-inf
        self.assertTrue(np.isnan(panel['mats']['roa'][-1, 0]))
        self.assertTrue(np.isnan(panel['mats']['roe'][-1, 0]))
        # Missing ebit_ttm falls back to ni_ttm -> finite ey_ev
        self.assertTrue(np.isfinite(panel['mats']['ey_ev'][-1, 0]))


if __name__ == '__main__':
    unittest.main()
