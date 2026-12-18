import numpy as np
import pandas as pd
import statsmodels.api as sm
from .data_pipeline import opt1_mask, rk


def sim(panel, score_fn, reb=252, top_n=30, ew_all=False, off=0, tc_bps=10.0):
    """Simulate a daily portfolio with periodic rebalancing and per-side transaction costs."""
    n_days, n_tics = panel['n_days'], panel['n_tics']
    start_idx = panel['start_idx']
    dates = panel['dates']
    ret_mat = panel['mats']['ret']

    w = np.zeros(n_tics)
    pr = np.zeros(n_days)
    el = []
    s0 = start_idx + off
    for t in range(s0, n_days - 1):
        if (t - s0) % reb == 0:
            ok = opt1_mask(panel, t)
            idx = np.where(ok)[0]
            el.append(len(idx))
            if len(idx) > 0:
                if ew_all:
                    nw = np.zeros(n_tics)
                    nw[idx] = 1.0 / len(idx)
                else:
                    sc = score_fn(panel, t, idx)
                    k = min(top_n, len(idx))
                    sel = idx[np.argsort(-sc)[:k]]
                    nw = np.zeros(n_tics)
                    nw[sel] = 1.0 / k
                tc = np.sum(np.abs(nw - w)) * (tc_bps / 10000.0)
                w = nw
            else:
                tc = 0.0
        else:
            tc = 0.0
        pr[t + 1] = np.nansum(w * np.nan_to_num(ret_mat[t + 1], 0.0)) - tc
    return pd.Series(pr, index=dates).iloc[start_idx + 1:], float(np.mean(el))


def calc_stats(s, bench, rf_d=0.04 / 252.0):
    """Compute annualized return, volatility, Sharpe, MaxDD, $10k final value, and CAPM alpha/beta."""
    eq = (1 + s).cumprod()
    n_yrs = len(s) / 252.0
    ann = (eq.iloc[-1] ** (1.0 / n_yrs) - 1) * 100
    vol = s.std() * np.sqrt(252.0) * 100
    fin = 10000 * eq.iloc[-1]
    sh = np.sqrt(252.0) * (s - rf_d).mean() / max(s.std(), 1e-9)
    dd = (eq / eq.cummax() - 1).min() * 100
    mod = sm.OLS((s - rf_d).values, sm.add_constant((bench - rf_d).values)).fit()
    return {
        'Ann %': round(ann, 2),
        'Vol %': round(vol, 2),
        'Sharpe': round(sh, 2),
        'MaxDD %': round(dd, 1),
        '$10k Final': f"${fin:,.0f}",
        'CAPM Alpha %': round(mod.params[0] * 252 * 100, 2),
        'Beta': round(mod.params[1], 2),
    }


def score_og(panel, t, idx):
    m = panel['mats']
    return 0.50 * rk(m['roic'][t][idx]) + 0.50 * rk(m['ey_ev'][t][idx])


def score_our(panel, t, idx):
    m = panel['mats']
    return 0.25 * rk(m['roa'][t][idx]) + 0.25 * rk(m['roe'][t][idx]) + 0.50 * rk(m['ey_ep'][t][idx])


def make_blend_score(w_ep, w_eyev, w_roic, w_roa, w_roe, w_size=0.0):
    def _fn(panel, t, idx):
        m = panel['mats']
        s = (
            w_ep * rk(m['ey_ep'][t][idx]) +
            w_eyev * rk(m['ey_ev'][t][idx]) +
            w_roic * rk(m['roic'][t][idx]) +
            w_roa * rk(m['roa'][t][idx]) +
            w_roe * rk(m['roe'][t][idx])
        )
        if w_size > 0:
            s = s + w_size * rk(-m['log_mc'][t][idx])
        return s
    return _fn


def decile_analysis(panel, score_fn, reb_days, label, s_spx, tc_bps=10.0):
    """Bin eligible stocks into 10 deciles at each rebalance and track pooled & daily metrics."""
    n_days, n_tics = panel['n_days'], panel['n_tics']
    start_idx = panel['start_idx']
    dates = panel['dates']
    rf_d = panel['rf_d']
    ret_mat = panel['mats']['ret']
    fwd_mat = panel['fwd63'] if reb_days == 63 else panel['fwd252']
    ann_mult = 252.0 / reb_days

    pooled = {d: [] for d in range(1, 11)}
    w_dec = {d: np.zeros(n_tics) for d in range(1, 11)}
    r_dec = {d: np.zeros(n_days) for d in range(1, 11)}

    for t in range(start_idx, n_days - 1):
        if (t - start_idx) % reb_days == 0:
            ok = opt1_mask(panel, t)
            idx = np.where(ok)[0]
            if len(idx) >= 20:
                sc = score_fn(panel, t, idx)
                bins = pd.qcut(pd.Series(sc).rank(method='first'), 10, labels=range(1, 11))
                for d in range(1, 11):
                    d_idx = idx[bins.values == d]
                    nw = np.zeros(n_tics)
                    if len(d_idx) > 0:
                        nw[d_idx] = 1.0 / len(d_idx)
                    tc = np.sum(np.abs(nw - w_dec[d])) * (tc_bps / 10000.0)
                    w_dec[d] = nw
                    r_dec[d][t + 1] -= tc
                    if t < n_days - reb_days - 1:
                        v = fwd_mat[t][d_idx]
                        v = v[np.isfinite(v)]
                        if len(v) > 0:
                            pooled[d].extend(v.tolist())
        for d in range(1, 11):
            r_dec[d][t + 1] += np.nansum(w_dec[d] * np.nan_to_num(ret_mat[t + 1], 0.0))

    rows = []
    for d in range(1, 11):
        arr = np.asarray(pooled[d])
        mean_ann = ((1 + np.mean(arr)) ** ann_mult - 1) * 100.0
        med_ann = ((1 + np.median(arr)) ** ann_mult - 1) * 100.0
        s = pd.Series(r_dec[d], index=dates).iloc[start_idx + 1:]
        sh = np.sqrt(252.0) * (s - rf_d).mean() / max(s.std(), 1e-9)
        mod = sm.OLS((s - rf_d).values, sm.add_constant((s_spx - rf_d).values)).fit()
        alpha = mod.params[0] * 252.0 * 100.0
        rows.append({
            'Decile': f'D{d}',
            'Mean Ann %': round(mean_ann, 2),
            'Median Ann %': round(med_ann, 2),
            'CAPM Alpha %': round(alpha, 2),
            'Sharpe': round(sh, 2),
        })
    df_out = pd.DataFrame(rows)
    df_out['Variant'] = label
    return df_out


def run_optimum_grid(panel, predictor_configs, s_spx, tc_bps=10.0):
    """Search predictor blends and rebalance/portfolio-size hyperparameters."""
    grid_rows = []
    for pname, wts in predictor_configs.items():
        sfn = make_blend_score(*wts)
        for reb in [63, 126, 252]:
            for top_n in range(1, 41):
                s_p, _ = sim(panel, sfn, reb=reb, top_n=top_n, tc_bps=tc_bps)
                st = calc_stats(s_p, s_spx, panel['rf_d'])
                grid_rows.append({
                    'Predictors': pname,
                    'Reb (d)': reb,
                    'Top N': top_n,
                    'Ann %': st['Ann %'],
                    'Vol %': st['Vol %'],
                    'Sharpe': st['Sharpe'],
                    'MaxDD %': st['MaxDD %'],
                    'CAPM Alpha %': st['CAPM Alpha %'],
                })
    return pd.DataFrame(grid_rows).sort_values(['Sharpe', 'Ann %'], ascending=False).reset_index(drop=True)


def calendar_year_table(series_dict):
    """Compute calendar-year percentage returns for a dictionary of daily return series."""
    years = sorted(next(iter(series_dict.values())).index.year.unique())
    rows = []
    for y in years:
        row = {'Year': y}
        for k, s in series_dict.items():
            sub = s[s.index.year == y]
            row[k] = round(float(((1 + sub).prod() - 1) * 100), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index('Year')


def compute_horizon_ic(panel):
    """Compute 63d vs 252d average cross-sectional Spearman IC inside Option 1."""
    from scipy.stats import spearmanr
    m = panel['mats']
    sigs = {
        'EBIT/EV': m['ey_ev'],
        'ROIC': m['roic'],
        'E/P': m['ey_ep'],
        'ROA+ROE': 0.5 * m['roa'] + 0.5 * m['roe'],
        '-Log(MktCap)': -m['log_mc'],
    }
    ic_63, ic_252 = {}, {}
    for sname, smat in sigs.items():
        v63, v252 = [], []
        for t in range(panel['start_idx'], panel['n_days'] - 253, 21):
            ok = opt1_mask(panel, t) & np.isfinite(smat[t])
            ok63 = ok & np.isfinite(panel['fwd63'][t])
            if ok63.sum() >= 30:
                v63.append(spearmanr(smat[t][ok63], panel['fwd63'][t][ok63])[0])
            ok252 = ok & np.isfinite(panel['fwd252'][t])
            if ok252.sum() >= 30:
                v252.append(spearmanr(smat[t][ok252], panel['fwd252'][t][ok252])[0])
        ic_63[sname] = round(float(np.nanmean(v63)), 4)
        ic_252[sname] = round(float(np.nanmean(v252)), 4)
    return ic_63, ic_252


def compute_factor_attribution(panel, s_spx, s_og, s_our):
    """Build homemade 21d-rebalanced SMB, VAL, QUAL, MOM factors and run 5-factor OLS."""
    n_days, n_tics = panel['n_days'], panel['n_tics']
    start_idx = panel['start_idx']
    rf_d = panel['rf_d']
    m = panel['mats']
    f_names = ['SMB', 'VAL', 'QUAL', 'MOM']
    f_w = {fn: np.zeros(n_tics) for fn in f_names}
    f_r = {fn: np.zeros(n_days) for fn in f_names}

    for t in range(start_idx, n_days - 1):
        if (t - start_idx) % 21 == 0:
            ok = opt1_mask(panel, t)
            idx = np.where(ok)[0]
            if len(idx) >= 30:
                sigs_f = {
                    'SMB': -m['log_mc'][t][idx],
                    'VAL': m['ey_ev'][t][idx],
                    'QUAL': m['roic'][t][idx],
                    'MOM': m['mom_12_1'][t][idx],
                }
                for fn, sv in sigs_f.items():
                    vok = np.isfinite(sv)
                    if vok.sum() >= 20:
                        vi = idx[vok]; vs = sv[vok]
                        q30 = max(5, int(len(vi) * 0.3))
                        ord_i = np.argsort(vs)
                        nw = np.zeros(n_tics)
                        nw[vi[ord_i[-q30:]]] = 1.0 / q30
                        nw[vi[ord_i[:q30]]] = -1.0 / q30
                        f_w[fn] = nw
        for fn in f_names:
            f_r[fn][t + 1] = np.nansum(f_w[fn] * np.nan_to_num(m['ret'][t + 1], 0.0))

    F = pd.DataFrame({
        'MKT': (s_spx - rf_d).values,
        'SMB': f_r['SMB'][start_idx + 1:],
        'VAL': f_r['VAL'][start_idx + 1:],
        'QUAL': f_r['QUAL'][start_idx + 1:],
        'MOM': f_r['MOM'][start_idx + 1:],
    }, index=s_spx.index)

    def _fit(s):
        mod = sm.OLS((s - rf_d).values, sm.add_constant(F)).fit()
        return {
            'alpha': round(float(mod.params['const'] * 252 * 100), 2),
            'r2': round(float(mod.rsquared), 3),
            'SMB': round(float(mod.params['SMB']), 2),
            'VAL': round(float(mod.params['VAL']), 2),
            'QUAL': round(float(mod.params['QUAL']), 2),
            'MOM': round(float(mod.params['MOM']), 2),
        }

    return _fit(s_og), _fit(s_our)


def compute_rolling_capm(s_spx, s_og, s_our, rf_d=0.04 / 252.0):
    """Compute half-decade CAPM alphas and trailing 252d rolling alpha & inverse beta."""
    def _sub(s, y1, y2):
        sub = s[(s.index.year >= y1) & (s.index.year <= y2)]
        mx = s_spx.reindex(sub.index)
        mod = sm.OLS((sub - rf_d).values, sm.add_constant((mx - rf_d).values)).fit()
        return round(float(mod.params[0] * 252 * 100), 2)

    half_decade = {
        'OG_17_21': _sub(s_og, 2017, 2021),
        'OG_22_26': _sub(s_og, 2022, 2026),
        'Our_17_21': _sub(s_our, 2017, 2021),
        'Our_22_26': _sub(s_our, 2022, 2026),
    }
    ex_og = s_og - rf_d
    ex_spx = s_spx - rf_d
    rb = ex_og.rolling(252).cov(ex_spx) / ex_spx.rolling(252).var()
    ra = (ex_og.rolling(252).mean() - rb * ex_spx.rolling(252).mean()) * 252.0 * 100.0
    inv_b = 1.0 / rb.replace(0, np.nan)
    return half_decade, ra, inv_b


def calendar_returns(series_map):
    """Calendar-year simple returns, in percent, for each named daily return series."""
    sample = next(iter(series_map.values()))
    rows = []
    for year in sorted(sample.index.year.unique()):
        row = {}
        for name, series in series_map.items():
            sub = series[series.index.year == year]
            row[name] = round(float((1.0 + sub).prod() - 1.0) * 100.0, 1)
        rows.append(row)
    return pd.DataFrame(rows, index=sorted(sample.index.year.unique()))


def path_risk(series, ndx):
    """Volatility, peak-to-trough, the 2020 and 2022 windows, and correlation with NDX."""
    equity = (1.0 + series).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    window = lambda a, b: float(drawdown.loc[a:b].min()) * 100.0
    return {
        'Ann Vol %': round(float(series.std() * np.sqrt(252.0)) * 100.0, 2),
        'Max DD %': round(float(drawdown.min()) * 100.0, 1),
        '2020 Window %': round(window('2020-01-01', '2020-06-01'), 1),
        '2022 Window %': round(window('2022-01-01', '2023-06-01'), 1),
        'Corr vs NDX': round(float(series.corr(ndx)), 2),
    }


def capm_alpha_years(series, bench, rf_d, year_start, year_end):
    """Annualized CAPM alpha, in percent, on a calendar-year slice."""
    sub = series[(series.index.year >= year_start) & (series.index.year <= year_end)]
    market = bench.reindex(sub.index)
    model = sm.OLS((sub - rf_d).values, sm.add_constant((market - rf_d).values)).fit()
    return round(float(model.params[0] * 252.0 * 100.0), 2)


def rolling_capm(series, bench, rf_d, window=252):
    """Trailing CAPM alpha (%/yr), beta, and inverse beta."""
    excess = series - rf_d
    market = bench.reindex(series.index) - rf_d
    beta = excess.rolling(window).cov(market) / market.rolling(window).var()
    alpha = (excess.rolling(window).mean() - beta * market.rolling(window).mean()) * 252.0 * 100.0
    inverse = 1.0 / beta.replace(0, np.nan)
    return pd.DataFrame({'Alpha %': alpha, 'Beta': beta, 'Inv Beta': inverse})


def style_factors(panel, market_excess, reb=21, tail=0.30, min_names=30):
    """Monthly long-short style portfolios inside the same eligibility gate.

    Market is the supplied excess return (S&P 500 minus the risk-free rate).
    SMB, VAL, QUAL and MOM are top-minus-bottom tails of size, EBIT/EV, ROIC
    and 12-1 momentum, rebuilt every `reb` trading days.
    """
    n_days, n_tics = panel['n_days'], panel['n_tics']
    start_idx = panel['start_idx']
    mats = panel['mats']
    names = ['SMB', 'VAL', 'QUAL', 'MOM']
    weights = {name: np.zeros(n_tics) for name in names}
    daily = {name: np.zeros(n_days) for name in names}
    signals = {
        'SMB': -mats['log_mc'],
        'VAL': mats['ey_ev'],
        'QUAL': mats['roic'],
        'MOM': mats['mom_12_1'],
    }
    for t in range(start_idx, n_days - 1):
        if (t - start_idx) % reb == 0:
            ok = opt1_mask(panel, t)
            idx = np.where(ok)[0]
            if len(idx) >= min_names:
                for name, matrix in signals.items():
                    values = matrix[t][idx]
                    finite = np.isfinite(values)
                    if finite.sum() < 20:
                        continue
                    chosen = idx[finite]
                    ranked = values[finite]
                    count = max(5, int(len(chosen) * tail))
                    order = np.argsort(ranked)
                    new_w = np.zeros(n_tics)
                    new_w[chosen[order[-count:]]] = 1.0 / count
                    new_w[chosen[order[:count]]] = -1.0 / count
                    weights[name] = new_w
        for name in names:
            daily[name][t + 1] = np.nansum(weights[name] * np.nan_to_num(mats['ret'][t + 1], 0.0))
    index = market_excess.index
    return pd.DataFrame(
        {
            'MKT': market_excess.values,
            'SMB': daily['SMB'][start_idx + 1:],
            'VAL': daily['VAL'][start_idx + 1:],
            'QUAL': daily['QUAL'][start_idx + 1:],
            'MOM': daily['MOM'][start_idx + 1:],
        },
        index=index,
    )


def factor_attribution(series, factors, rf_d):
    """OLS of excess returns on the five style factors. Alpha is annualized percent."""
    model = sm.OLS((series - rf_d).values, sm.add_constant(factors.reindex(series.index))).fit()
    out = {
        'Alpha %': round(float(model.params['const'] * 252.0 * 100.0), 2),
        'R2': round(float(model.rsquared), 3),
    }
    for name in factors.columns:
        out[name] = round(float(model.params[name]), 2)
    return out
