from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_pipeline import DEFAULT_GATE, PanelData


def make_synthetic_panel(
    n_days: int = 360,
    n_tics: int = 50,
    start_idx: int = 30,
    seed: int = 42,
) -> PanelData:
    """Build a deterministic, self-contained synthetic PanelData for unit tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2021-06-01', periods=n_days)
    tics = [f'T{i:03d}' for i in range(n_tics)]

    # Cross-sectional quality/value signals that positively correlate with forward returns
    signal_strength = np.linspace(0.0, 1.0, n_tics)
    base_ret = rng.normal(0.0003, 0.012, size=(n_days, n_tics))
    ret = base_ret + 0.0004 * signal_strength[None, :]
    close = 50.0 * np.cumprod(1.0 + ret, axis=0)

    roic = np.broadcast_to(0.05 + 0.35 * signal_strength, (n_days, n_tics)).copy()
    ey_ev = np.broadcast_to(0.02 + 0.12 * signal_strength, (n_days, n_tics)).copy()
    roa = np.broadcast_to(0.05 + 0.20 * signal_strength, (n_days, n_tics)).copy()
    roe = np.broadcast_to(0.12 + 0.30 * signal_strength, (n_days, n_tics)).copy()
    ey_ep = np.broadcast_to(0.02 + 0.10 * signal_strength, (n_days, n_tics)).copy()

    mc = np.full((n_days, n_tics), 2_000_000_000.0, dtype=np.float32)
    # Give tickers distinct market caps for SMB / log_mc tests
    mc *= np.linspace(0.5, 5.0, n_tics)[None, :].astype(np.float32)
    ev = mc * 1.1

    mats: dict[str, np.ndarray] = {
        'close': close.astype(np.float32),
        'ret': ret.astype(np.float32),
        'hist_ok': np.ones((n_days, n_tics), dtype=np.float32),
        'dv_m': np.full((n_days, n_tics), 25.0, dtype=np.float32),
        'vol20': np.full((n_days, n_tics), 0.22, dtype=np.float32),
        'mc': mc,
        'ev': ev,
        'debt_ev': np.full((n_days, n_tics), 0.1, dtype=np.float32),
        'roa': roa.astype(np.float32),
        'roe': roe.astype(np.float32),
        'roic': roic.astype(np.float32),
        'ey_ep': ey_ep.astype(np.float32),
        'ey_ev': ey_ev.astype(np.float32),
        'log_mc': np.log10(mc),
        'mom_12_1': rng.normal(0.05, 0.15, size=(n_days, n_tics)).astype(np.float32),
    }

    close_df = pd.DataFrame(mats['close'], index=dates, columns=tics)
    fwd63 = (close_df.shift(-63) / close_df - 1.0).to_numpy()
    fwd252 = (close_df.shift(-252) / close_df - 1.0).to_numpy()

    spx_ret = pd.Series(
        rng.normal(0.0004, 0.01, size=n_days - start_idx - 1),
        index=dates[start_idx + 1 :],
    )
    ndx_ret = pd.Series(
        rng.normal(0.0005, 0.012, size=n_days - start_idx - 1),
        index=dates[start_idx + 1 :],
    )

    return {
        'dates': dates,
        'tics': tics,
        'mats': mats,
        'fwd63': fwd63,
        'fwd252': fwd252,
        'spx_ret': spx_ret,
        'ndx_ret': ndx_ret,
        'start_idx': start_idx,
        'n_days': n_days,
        'n_tics': n_tics,
        'rf_d': 0.04 / 252.0,
        'rf_annual': 0.04,
        'gate': dict(DEFAULT_GATE),  # type: ignore[typeddict-item]
        'n_price_series': n_tics + 2,
        'n_sec_filings': n_tics,
    }
