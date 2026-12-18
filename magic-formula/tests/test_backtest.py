from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.backtest import (
    calc_stats,
    calendar_year_table,
    compute_factor_attribution,
    compute_horizon_ic,
    compute_rolling_capm,
    decile_analysis,
    make_blend_score,
    run_optimum_grid,
    score_og,
    score_our,
    sim,
)
from tests.helpers import make_synthetic_panel


class TestBacktest(unittest.TestCase):
    def setUp(self) -> None:
        self.panel = make_synthetic_panel(n_days=340, n_tics=50, start_idx=30, seed=42)

    def test_scores_monotonic_and_size_tilt(self) -> None:
        idx = np.arange(self.panel['n_tics'])
        t = self.panel['start_idx']
        s_og = score_og(self.panel, t, idx)
        s_our = score_our(self.panel, t, idx)
        self.assertEqual(s_og.shape, (50,))
        self.assertEqual(s_our.shape, (50,))
        # Synthetic panel has signals strictly increasing with ticker index
        self.assertLess(s_og[0], s_og[-1])
        self.assertLess(s_our[0], s_our[-1])

        s_size_fn = make_blend_score(0.0, 0.0, 0.0, 0.0, 0.0, w_size=1.0)
        s_size = s_size_fn(self.panel, t, idx)
        # Smallest cap is index 0, largest cap is index -1
        self.assertGreater(s_size[0], s_size[-1])

    def test_sim_ew_and_top_n_and_tc_drag(self) -> None:
        s_0tc, avg_el = sim(self.panel, score_og, reb=63, top_n=10, tc_bps=0.0)
        s_hi_tc, _ = sim(self.panel, score_og, reb=63, top_n=10, tc_bps=50.0)
        self.assertEqual(len(s_0tc), self.panel['n_days'] - self.panel['start_idx'] - 1)
        self.assertAlmostEqual(avg_el, 50.0)
        # Higher transaction costs must reduce cumulative return
        self.assertGreater((1 + s_0tc).prod(), (1 + s_hi_tc).prod())

        s_ew, _ = sim(self.panel, None, reb=63, ew_all=True, tc_bps=10.0)
        self.assertEqual(len(s_ew), len(s_0tc))
        self.assertTrue(np.isfinite(s_ew.to_numpy()).all())

    def test_sim_handles_empty_eligible_universe(self) -> None:
        p_empty = make_synthetic_panel(n_days=80, n_tics=10, start_idx=10)
        p_empty['mats']['hist_ok'][:] = 0.0
        s_ret, avg_el = sim(p_empty, score_og, reb=21, top_n=5, tc_bps=10.0)
        self.assertEqual(avg_el, 0.0)
        self.assertTrue(np.allclose(s_ret.to_numpy(), 0.0))

    def test_sim_top_n_exceeds_eligible_and_nan_return_mid_hold(self) -> None:
        p = make_synthetic_panel(n_days=80, n_tics=6, start_idx=10)
        # Make ret[12, 0] NaN mid-hold; portfolio return on day 12 must remain finite
        p['mats']['ret'][12, 0] = np.nan
        # top_n=30 exceeds 6 eligible tickers: weights must normalize to 1/6 each
        p['mats']['ret'][11, :] = 0.01
        s_ret, avg_el = sim(p, score_og, reb=63, top_n=30, tc_bps=0.0)
        self.assertEqual(avg_el, 6.0)
        self.assertAlmostEqual(float(s_ret.iloc[0]), 0.01, places=6)
        self.assertTrue(np.isfinite(s_ret.to_numpy()).all())

    def test_sim_no_same_day_lookahead(self) -> None:
        p = make_synthetic_panel(n_days=60, n_tics=4, start_idx=10)
        # Rebalance at t=10 uses scores at t=10 and earns ret[11]; shock at t=10 must not appear in s_ret
        p['mats']['ret'][10, :] = 0.50
        p['mats']['ret'][11, :] = 0.02
        s_ret, _ = sim(p, score_og, reb=63, top_n=2, tc_bps=0.0)
        self.assertAlmostEqual(float(s_ret.iloc[0]), 0.02, places=6)

    def test_calc_stats_known_series(self) -> None:
        dates = pd.bdate_range('2020-01-01', periods=252)
        daily_r = 0.0005
        s = pd.Series(np.full(252, daily_r), index=dates)
        bench = pd.Series(np.linspace(-0.01, 0.01, 252), index=dates)
        st = calc_stats(s, bench, rf_d=0.0)
        expected_ann = ((1.0 + daily_r) ** 252 - 1.0) * 100.0
        self.assertAlmostEqual(float(st['Ann %']), round(expected_ann, 2), places=2)
        self.assertEqual(st['MaxDD %'], 0.0)
        self.assertTrue(str(st['$10k Final']).startswith('$'))

    def test_decile_analysis_returns_10_deciles(self) -> None:
        df = decile_analysis(self.panel, score_og, reb_days=63, label='OG 1Q', s_spx=self.panel['spx_ret'])
        self.assertEqual(len(df), 10)
        self.assertListEqual(list(df['Decile']), [f'D{d}' for d in range(1, 11)])
        self.assertTrue((df['Variant'] == 'OG 1Q').all())
        # Since synthetic forward returns increase with signal, D10 should outperform D1
        self.assertGreater(float(df.loc[9, 'Mean Ann %']), float(df.loc[0, 'Mean Ann %']))

    def test_run_optimum_grid_sorted_by_sharpe(self) -> None:
        configs = {'OG': (0.0, 0.5, 0.5, 0.0, 0.0, 0.0)}
        grid = run_optimum_grid(self.panel, configs, self.panel['spx_ret'], tc_bps=10.0)
        # 3 rebalance speeds * 40 top_n values = 120 rows
        self.assertEqual(len(grid), 120)
        sharpes = grid['Sharpe'].to_numpy()
        self.assertTrue(np.all(sharpes[:-1] >= sharpes[1:]))

    def test_calendar_year_table_and_horizon_ic(self) -> None:
        s_og, _ = sim(self.panel, score_og, reb=63, top_n=10)
        s_our, _ = sim(self.panel, score_our, reb=63, top_n=10)
        tbl = calendar_year_table({'OG': s_og, 'Our': s_our})
        self.assertListEqual(list(tbl.columns), ['OG', 'Our'])
        self.assertGreaterEqual(len(tbl), 1)

        ic63, ic252 = compute_horizon_ic(self.panel)
        self.assertSetEqual(set(ic63.keys()), {'EBIT/EV', 'ROIC', 'E/P', 'ROA+ROE', '-Log(MktCap)'})
        self.assertSetEqual(set(ic252.keys()), set(ic63.keys()))
        self.assertTrue(np.isfinite(ic63['EBIT/EV']))

    def test_factor_attribution_and_rolling_capm(self) -> None:
        s_og, _ = sim(self.panel, score_og, reb=63, top_n=10)
        s_our, _ = sim(self.panel, score_our, reb=63, top_n=10)
        ff_og, ff_our = compute_factor_attribution(self.panel, self.panel['spx_ret'], s_og, s_our)
        for fit in (ff_og, ff_our):
            self.assertSetEqual(set(fit.keys()), {'alpha', 'r2', 'SMB', 'VAL', 'QUAL', 'MOM'})
            self.assertTrue(0.0 <= fit['r2'] <= 1.0)

        half_dec, ra, inv_b = compute_rolling_capm(self.panel['spx_ret'], s_og, s_our, self.panel['rf_d'])
        self.assertSetEqual(set(half_dec.keys()), {'OG_17_21', 'OG_22_26', 'Our_17_21', 'Our_22_26'})
        self.assertEqual(len(ra), len(s_og))
        self.assertEqual(len(inv_b), len(s_og))


if __name__ == '__main__':
    unittest.main()
