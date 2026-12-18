import os
import pickle
import numpy as np
import pandas as pd


def align_pit(s, idx):
    """Forward-fill SEC XBRL series strictly from its filing date onto trading days."""
    if s is None or len(s) == 0:
        return pd.Series(np.nan, index=idx)
    s = s[~s.index.duplicated(keep='last')].sort_index()
    return s.reindex(s.index.union(idx)).ffill().reindex(idx)


def rk(x):
    """Cross-sectional percentile rank in (0, 1]."""
    return pd.Series(x).rank(pct=True).values


def zscore_clip(x, clip=3.0):
    """Cross-sectional z-score clipped at +-clip sigma to prevent outlier distortion."""
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if not np.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(x)
    return np.clip((x - mu) / sd, -clip, clip)


DEFAULT_GATE = {
    'min_history_days': 220,
    'min_price': 5.0,
    'min_mkt_cap': 500_000_000,
    'min_dollar_volume_m': 5.0,
    'max_vol_20d': 0.70,
    'min_roa': 0.04,
    'max_roa': 2.0,
    'min_roe': 0.10,
    'min_roic': 0.0,
    'max_roic': 5.0,
    'min_ebit_ev': 0.0,
    'max_ebit_ev': 1.0,
}


def load_pit_panel(cache_dir, start_date='2017-01-03', gate=None, rf_annual=0.04):
    """Load cached PIT prices & SEC EDGAR filings and construct aligned daily matrices."""
    with open(os.path.join(cache_dir, 'pit_nyse_nasdaq_prices.pkl'), 'rb') as f:
        prices = pickle.load(f)
    with open(os.path.join(CACHE_DIR := cache_dir, 'pit_nyse_nasdaq_sec.pkl'), 'rb') as f:
        sec_data = pickle.load(f)

    spx = prices['^GSPC']['Close'].dropna()
    spx.index = pd.to_datetime(spx.index).tz_localize(None)
    spx = spx.loc['2015-01-01':'2026-12-11']
    dates = spx.index
    spx_ret = spx.pct_change().fillna(0.0)

    ndx_c = prices['^NDX']['Close'].dropna()
    ndx_c.index = pd.to_datetime(ndx_c.index).tz_localize(None)
    ndx_ret = ndx_c.pct_change().reindex(dates).fillna(0.0)

    gate = dict(DEFAULT_GATE if gate is None else gate)
    tics = sorted([t for t in prices.keys() if not t.startswith('^') and t in sec_data])
    cols = [
        'close', 'ret', 'hist_ok', 'dv_m', 'vol20', 'mc', 'ev', 'debt_ev',
        'roa', 'roe', 'roic', 'ey_ep', 'ey_ev',
    ]
    mats = {c: np.full((len(dates), len(tics)), np.nan, dtype=np.float32) for c in cols}

    for j, tic in enumerate(tics):
        df_p = prices[tic].copy()
        df_p.index = pd.to_datetime(df_p.index).tz_localize(None)
        c = df_p['Close'].reindex(dates)
        v = df_p['Volume'].reindex(dates)
        fv, lv = c.first_valid_index(), c.last_valid_index()
        if fv is None or lv is None:
            continue
        cs = c.loc[fv:lv].ffill(limit=5).reindex(dates)
        vs = v.loc[fv:lv].ffill(limit=5).reindex(dates)
        r = cs.pct_change()
        mats['close'][:, j] = cs.values
        mats['ret'][:, j] = r.values
        mats['hist_ok'][:, j] = (cs.notna().cumsum() >= int(gate['min_history_days'])).astype(np.float32).values
        mats['dv_m'][:, j] = ((cs * vs).rolling(20).median() / 1e6).values
        mats['vol20'][:, j] = (r.rolling(20).std() * np.sqrt(252.0)).values

        sec = sec_data[tic]
        ni = align_pit(sec.get('ni_ttm'), dates)
        er = sec.get('ebit_ttm')
        ebit = align_pit(er, dates) if er is not None and len(er) > 0 else ni
        eps = align_pit(sec.get('eps_ttm'), dates)
        assets = align_pit(sec.get('assets'), dates)
        equity = align_pit(sec.get('equity'), dates)
        debt = align_pit(sec.get('debt'), dates).fillna(0.0)
        cash = align_pit(sec.get('cash'), dates).fillna(0.0)
        shares = align_pit(sec.get('shares'), dates)
        mc = cs * shares
        ev = mc + debt - cash
        ic = (equity + debt - cash).where((equity + debt - cash) > 0, np.nan)
        ey_ep = (eps / cs.where(cs > 0, np.nan)).fillna(ni / mc.where(mc > 0, np.nan))

        mats['mc'][:, j] = mc.values
        mats['ev'][:, j] = ev.values
        mats['debt_ev'][:, j] = (debt / ev.where(ev > 0, np.nan)).values
        mats['roa'][:, j] = (ni / assets.replace(0, np.nan)).values
        mats['roe'][:, j] = (ni / equity.where(equity > 0, np.nan)).values
        mats['roic'][:, j] = (ebit / ic).values
        mats['ey_ep'][:, j] = ey_ep.values
        mats['ey_ev'][:, j] = (ebit / ev.where(ev > 0, np.nan)).values

    mats['log_mc'] = np.log10(np.where(mats['mc'] > 0, mats['mc'], np.nan))
    close_df = pd.DataFrame(mats['close'], index=dates, columns=tics)
    mats['mom_12_1'] = (close_df.shift(21) / close_df.shift(252) - 1.0).values
    fwd63 = (close_df.shift(-63) / close_df - 1.0).values
    fwd252 = (close_df.shift(-252) / close_df - 1.0).values

    start_idx = int(np.searchsorted(dates, pd.Timestamp(start_date)))
    n_days, n_tics = mats['ret'].shape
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
        'rf_d': rf_annual / 252.0,
        'rf_annual': rf_annual,
        'gate': gate,
        'n_price_series': len(prices),
        'n_sec_filings': len(sec_data),
    }


def opt1_mask(panel, t):
    """Zero-lookahead eligibility gate. Thresholds come from panel['gate']."""
    m = panel['mats']
    g = panel['gate']
    return (
        (m['hist_ok'][t] == 1) & np.isfinite(m['close'][t]) & (m['close'][t] >= g['min_price']) &
        np.isfinite(m['ret'][t + 1]) & (m['mc'][t] >= g['min_mkt_cap']) &
        (m['dv_m'][t] >= g['min_dollar_volume_m']) &
        (m['vol20'][t] <= g['max_vol_20d']) & (m['ev'][t] > 0) &
        (m['roic'][t] > g['min_roic']) & (m['roic'][t] < g['max_roic']) &
        (m['ey_ev'][t] > g['min_ebit_ev']) & (m['ey_ev'][t] < g['max_ebit_ev']) &
        (m['roa'][t] >= g['min_roa']) & (m['roa'][t] < g['max_roa']) &
        (m['roe'][t] >= g['min_roe']) & np.isfinite(m['ey_ep'][t])
    )
