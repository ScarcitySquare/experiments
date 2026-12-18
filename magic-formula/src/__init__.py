"""Self-contained Magic Formula research modules."""
from __future__ import annotations

from .data_pipeline import DEFAULT_GATE, PanelData, UniverseGate, align_pit, load_pit_panel, opt1_mask, rk, zscore_clip
from .backtest import (
    FactorFit,
    PortfolioStats,
    ScoreFn,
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

__all__ = [
    'DEFAULT_GATE',
    'FactorFit',
    'PanelData',
    'PortfolioStats',
    'ScoreFn',
    'UniverseGate',
    'align_pit',
    'calc_stats',
    'calendar_year_table',
    'compute_factor_attribution',
    'compute_horizon_ic',
    'compute_rolling_capm',
    'decile_analysis',
    'load_pit_panel',
    'make_blend_score',
    'opt1_mask',
    'rk',
    'run_optimum_grid',
    'score_og',
    'score_our',
    'sim',
    'zscore_clip',
]
