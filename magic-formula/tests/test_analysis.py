from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.analysis import (
    collect_horizon_samples,
    plot_decile_grid,
    plot_factor_attribution,
    plot_horizon_ic,
    plot_optimum_comparison,
    plot_rolling_alpha_beta,
    plot_scatter_grid,
    plot_single_ratios,
    plot_sweeps,
)
from src.backtest import (
    calc_stats,
    compute_factor_attribution,
    compute_horizon_ic,
    compute_rolling_capm,
    decile_analysis,
    score_og,
    score_our,
    sim,
)
from tests.helpers import make_synthetic_panel


class TestAnalysis(unittest.TestCase):
    def setUp(self) -> None:
        self.panel = make_synthetic_panel(n_days=340, n_tics=50, start_idx=30, seed=42)

    def tearDown(self) -> None:
        plt.close('all')

    def test_collect_horizon_samples_columns(self) -> None:
        df_q = collect_horizon_samples(self.panel, horizon_days=63, step_days=63)
        expected_cols = [
            'ROIC', 'EBIT/EV', 'ROA', 'ROE', 'E/P',
            'OG_Z', 'Our_Z', 'OG_Rank', 'Our_Rank', 'FwdRet',
        ]
        self.assertListEqual(list(df_q.columns), expected_cols)
        self.assertGreater(len(df_q), 0)

    @patch('matplotlib.pyplot.show')
    def test_plotting_functions_save_pngs(self, _mock_show: object) -> None:
        df_q = collect_horizon_samples(self.panel, horizon_days=63, step_days=63)
        df_y = collect_horizon_samples(self.panel, horizon_days=252, step_days=21)
        s_og, _ = sim(self.panel, score_og, reb=63, top_n=10)
        s_our, _ = sim(self.panel, score_our, reb=63, top_n=10)
        dec_1q = decile_analysis(self.panel, score_og, 63, 'OG 1Q', self.panel['spx_ret'])
        dec_1y = decile_analysis(self.panel, score_our, 252, 'Our 1Y', self.panel['spx_ret'])
        ic63, ic252 = compute_horizon_ic(self.panel)
        ff_og, ff_our = compute_factor_attribution(self.panel, self.panel['spx_ret'], s_og, s_our)
        half_dec, ra, inv_b = compute_rolling_capm(self.panel['spx_ret'], s_og, s_our, self.panel['rf_d'])

        with tempfile.TemporaryDirectory() as tmpdir:
            p_scatter = os.path.join(tmpdir, 'scatter.png')
            plot_scatter_grid(df_q, df_y, [('OG_Rank', 'OG Rank', '#10B981'), ('Our_Rank', 'Our Rank', '#F59E0B')], 'Test', save_path=p_scatter)
            self.assertTrue(os.path.exists(p_scatter))

            p_dec = os.path.join(tmpdir, 'deciles.png')
            plot_decile_grid(dec_1q, dec_1y, dec_1q, dec_1y, save_path=p_dec)
            self.assertTrue(os.path.exists(p_dec))

            p_opt = os.path.join(tmpdir, 'opt.png')
            plot_optimum_comparison(
                [(s_og, 'OG', '#10B981', 2.0, '-'), (s_our, 'Our', '#F59E0B', 2.0, '--')],
                self.panel['spx_ret'],
                self.panel['rf_d'],
                save_path=p_opt,
            )
            self.assertTrue(os.path.exists(p_opt))

            p_single = os.path.join(tmpdir, 'single.png')
            singles = {
                'OG': calc_stats(s_og, self.panel['spx_ret'], self.panel['rf_d']),
                'Our': calc_stats(s_our, self.panel['spx_ret'], self.panel['rf_d']),
            }
            plot_single_ratios(singles, 10.0, save_path=p_single)
            self.assertTrue(os.path.exists(p_single))

            p_ic = os.path.join(tmpdir, 'ic.png')
            plot_horizon_ic(ic63, ic252, save_path=p_ic)
            self.assertTrue(os.path.exists(p_ic))

            p_sweep = os.path.join(tmpdir, 'sweep.png')
            plot_sweeps([10, 20], [12.0, 11.0], [13.0, 12.0], ['63d', '252d'], [12.0, 11.5], [13.0, 12.5], save_path=p_sweep)
            self.assertTrue(os.path.exists(p_sweep))

            p_ff = os.path.join(tmpdir, 'ff.png')
            plot_factor_attribution(ff_og, ff_our, save_path=p_ff)
            self.assertTrue(os.path.exists(p_ff))

            p_roll = os.path.join(tmpdir, 'roll.png')
            plot_rolling_alpha_beta(half_dec, ra, inv_b, save_path=p_roll)
            self.assertTrue(os.path.exists(p_roll))


if __name__ == '__main__':
    unittest.main()
