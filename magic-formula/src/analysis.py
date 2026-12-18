import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from .data_pipeline import opt1_mask, rk, zscore_clip
from .backtest import calc_stats


def mean_spearman_ic(panel, step_days=21):
    """Mean cross-sectional Spearman IC of each signal versus the next quarter and year."""
    mats = panel['mats']
    signals = {
        'EBIT/EV': mats['ey_ev'],
        'ROIC': mats['roic'],
        'E/P': mats['ey_ep'],
        'ROA+ROE': 0.5 * mats['roa'] + 0.5 * mats['roe'],
        '-Log(MktCap)': -mats['log_mc'],
    }
    rows = []
    for name, matrix in signals.items():
        quarter, year = [], []
        for t in range(panel['start_idx'], panel['n_days'] - 253, step_days):
            eligible = opt1_mask(panel, t) & np.isfinite(matrix[t])
            for bucket, forward in ((quarter, panel['fwd63']), (year, panel['fwd252'])):
                ok = eligible & np.isfinite(forward[t])
                if ok.sum() >= 30:
                    bucket.append(spearmanr(matrix[t][ok], forward[t][ok])[0])
        rows.append({
            'Signal': name,
            'IC 63d': round(float(np.nanmean(quarter)), 4),
            'IC 252d': round(float(np.nanmean(year)), 4),
        })
    return pd.DataFrame(rows).set_index('Signal')


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_single_ratios(annual_returns, save_path=None):
    """Bar chart of annualized return for the base pool, single ratios, and the two combined books."""
    colors = ['#94A3B8', '#64748B', '#0EA5E9', '#0284C7', '#0369A1', '#10B981', '#F59E0B']
    labels = [name.replace(' ', '\n') for name in annual_returns.index]
    values = annual_returns.values
    fig, ax = plt.subplots(figsize=(11.2, 4.6), dpi=140)
    bars = ax.bar(labels, values, color=colors[:len(values)], width=0.72)
    ax.axhline(values[0], color='#64748B', ls='--', lw=1.1)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.25, f'{value:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylim(0, max(values) + 3.2)
    ax.set_ylabel('Annualized return (%)', fontweight='bold')
    ax.set_title('Single ratios versus the combined rules (annual top 30)', fontweight='bold', fontsize=14)
    _finish(fig, save_path)


def plot_horizon_ic(ic_table, save_path=None):
    """Grouped bars of mean Spearman IC at a quarter and at a year."""
    names = list(ic_table.index)
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.4, 4.6), dpi=140)
    ax.bar(x - width / 2, ic_table['IC 63d'], width=width, color='#94A3B8', label='Next quarter (63d)')
    ax.bar(x + width / 2, ic_table['IC 252d'], width=width, color='#10B981', label='Next year (252d)')
    ax.axhline(0, color='#94A3B8', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel('Mean Spearman IC', fontweight='bold')
    ax.set_title('Rank correlation with the next return, quarter versus year', fontweight='bold', fontsize=14)
    ax.legend(frameon=False)
    _finish(fig, save_path)


def plot_sweeps(size_table, speed_table, save_path=None):
    """Annualized return against book size and against rebalance cadence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=140)
    ax1.plot(size_table.index, size_table['Original MF'], marker='o', ms=4.5, color='#10B981', lw=2.2, label='Original MF')
    ax1.plot(size_table.index, size_table['Our Ranking'], marker='s', ms=4.5, color='#F59E0B', lw=2.2, label='Our Ranking')
    ax1.xaxis.set_major_locator(mtick.MaxNLocator(integer=True))
    ax1.set_xlabel('Top N positions', fontweight='bold')
    ax1.set_ylabel('Annualized return (%)', fontweight='bold')
    ax1.set_title('Book size, annual rebalance', fontweight='bold')
    ax1.legend(frameon=False)
    labels = [f'{int(v)}d' for v in speed_table.index]
    ax2.plot(labels, speed_table['Original MF'], marker='o', ms=6, color='#10B981', lw=2.2, label='Original MF')
    ax2.plot(labels, speed_table['Our Ranking'], marker='s', ms=6, color='#F59E0B', lw=2.2, label='Our Ranking')
    ax2.set_xlabel('Rebalance cadence', fontweight='bold')
    ax2.set_title('Refresh rate, top 30', fontweight='bold')
    ax2.legend(frameon=False)
    _finish(fig, save_path)


def plot_factor_attribution(fits, save_path=None):
    """Style loadings and the annualized intercept left after the five-factor regression."""
    names = ['SMB', 'VAL', 'QUAL', 'MOM']
    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=140, gridspec_kw={'width_ratios': [1.5, 1]})
    ax1.bar(x - 0.18, [fits.loc['Original MF', name] for name in names], width=0.36, color='#10B981', label='Original MF')
    ax1.bar(x + 0.18, [fits.loc['Our Ranking', name] for name in names], width=0.36, color='#F59E0B', label='Our Ranking')
    ax1.axhline(0, color='#94A3B8', lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel('Factor loading', fontweight='bold')
    ax1.set_title('Style tilts inside the same pool', fontweight='bold')
    ax1.legend(frameon=False)
    alphas = [fits.loc['Original MF', 'Alpha %'], fits.loc['Our Ranking', 'Alpha %']]
    bars = ax2.bar(['Original MF', 'Our Ranking'], alphas, color=['#10B981', '#F59E0B'], width=0.55)
    for bar, value in zip(bars, alphas):
        ax2.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f'{value:.1f}%', ha='center', fontweight='bold')
    ax2.set_ylim(0, max(alphas) + 1.2)
    ax2.set_ylabel('Residual alpha (%/yr)', fontweight='bold')
    ax2.set_title('What the five factors leave', fontweight='bold')
    _finish(fig, save_path)


def _ylim_sharing_level(left, right, left_level=0.0, right_level=1.0, pad=0.08):
    """Limits where left_level and right_level sit at the same height."""
    def sides(values, level):
        lo, hi = float(np.min(values)), float(np.max(values))
        below = max(level - lo, 0.0)
        above = max(hi - level, 0.0)
        span = max(below + above, 1e-9)
        return below + pad * span, above + pad * span

    left_below, left_above = sides(left, left_level)
    right_below, right_above = sides(right, right_level)
    ratio = max(left_below / left_above, right_below / right_above)

    def fit(below, above):
        above_used = max(above, below / ratio)
        return ratio * above_used, above_used

    left_below, left_above = fit(left_below, left_above)
    right_below, right_above = fit(right_below, right_above)
    return (
        (left_level - left_below, left_level + left_above),
        (right_level - right_below, right_level + right_above),
    )


def plot_rolling_alpha(rolling, save_path=None, halves=None):
    """Half-decade CAPM alpha beside the trailing one-year alpha and inverse beta."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=140, gridspec_kw={'width_ratios': [1, 1.55]})
    if halves is not None:
        labels = ['OG\n2017–21', 'OG\n2022–26', 'Our\n2017–21', 'Our\n2022–26']
        order = [('Original MF', '2017-2021 CAPM Alpha %'), ('Original MF', '2022-2026 CAPM Alpha %'),
                 ('Our Ranking', '2017-2021 CAPM Alpha %'), ('Our Ranking', '2022-2026 CAPM Alpha %')]
        vals = [float(halves.loc[name, col]) for name, col in order]
        bars = ax1.bar(labels, vals, color=['#10B981', '#059669', '#F59E0B', '#D97706'], width=0.72)
        for bar, value in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, value + 0.12, f'{value:.1f}', ha='center', fontsize=10, fontweight='bold')
        ax1.set_ylim(0, max(vals) + 1.6)
    ax1.set_ylabel('CAPM alpha (%/yr)', fontweight='bold')
    ax1.set_title('CAPM alpha by half decade', fontweight='bold')
    ax2.plot(rolling.index, rolling['Alpha %'], color='#10B981', lw=1.8, label='Rolling 252d alpha (%/yr)')
    ax2.axhline(0, color='#EF4444', ls='--', lw=1)
    ax2.set_ylabel('Alpha (%/yr)', fontweight='bold')
    twin = ax2.twinx()
    twin.plot(rolling.index, rolling['Inv Beta'], color='#0EA5E9', lw=1.6, label='Inverse beta (1/β)')
    alpha_lim, beta_lim = _ylim_sharing_level(rolling['Alpha %'], rolling['Inv Beta'])
    ax2.set_ylim(*alpha_lim)
    twin.set_ylim(*beta_lim)
    twin.set_ylabel('Inverse beta', fontweight='bold')
    twin.spines['top'].set_visible(False)
    left, left_labels = ax2.get_legend_handles_labels()
    right, right_labels = twin.get_legend_handles_labels()
    ax2.legend(left + right, left_labels + right_labels, frameon=False, loc='upper left')
    ax2.set_title('Rolling alpha and inverse beta, original book', fontweight='bold')
    _finish(fig, save_path)


def collect_horizon_samples(panel, horizon_days, step_days):
    """Collect pooled cross-sectional scores and forward returns at non-overlapping dates."""
    fwd_mat = panel['fwd63'] if horizon_days == 63 else panel['fwd252']
    m = panel['mats']
    rows = []
    for t in range(panel['start_idx'], panel['n_days'] - horizon_days - 1, step_days):
        ok = opt1_mask(panel, t) & np.isfinite(fwd_mat[t])
        idx = np.where(ok)[0]
        if len(idx) < 30:
            continue
        roic = m['roic'][t][idx]
        eyev = m['ey_ev'][t][idx]
        roa = m['roa'][t][idx]
        roe = m['roe'][t][idx]
        ep = m['ey_ep'][t][idx]
        y = fwd_mat[t][idx] * 100.0

        og_z = 0.50 * zscore_clip(roic) + 0.50 * zscore_clip(eyev)
        our_z = 0.25 * zscore_clip(roa) + 0.25 * zscore_clip(roe) + 0.50 * zscore_clip(ep)
        og_rk = 0.50 * rk(roic) + 0.50 * rk(eyev)
        our_rk = 0.25 * rk(roa) + 0.25 * rk(roe) + 0.50 * rk(ep)

        rows.append(pd.DataFrame({
            'ROIC': roic, 'EBIT/EV': eyev, 'ROA': roa, 'ROE': roe, 'E/P': ep,
            'OG_Z': og_z, 'Our_Z': our_z, 'OG_Rank': og_rk, 'Our_Rank': our_rk,
            'FwdRet': y,
        }))
    return pd.concat(rows, ignore_index=True)


def plot_scatter_grid(df_q, df_y, cols_info, suptitle, winsor_x=True, max_pts=4500, save_path=None):
    """Plot 2-row (1Q vs 1Y) scatterplots with Pearson r, Spearman rho, p-values, and OLS fit."""
    n_cols = len(cols_info)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.2 * n_cols, 7.6), dpi=140)
    rng = np.random.default_rng(42)

    for row_i, (df_h, h_lbl, y_lim) in enumerate([
        (df_q, '1Q Ahead (63d) Return %', (-60, 90)),
        (df_y, '1Y Ahead (252d) Return %', (-75, 160)),
    ]):
        for col_i, (col, title, color) in enumerate(cols_info):
            ax = axes[row_i, col_i] if n_cols > 1 else axes[row_i]
            sub = df_h[[col, 'FwdRet']].dropna()
            x_all = sub[col].values
            y_all = sub['FwdRet'].values
            pr, pp = pearsonr(x_all, y_all)
            sr, sp = spearmanr(x_all, y_all)

            if winsor_x:
                x_lo, x_hi = np.quantile(x_all, [0.01, 0.99])
            else:
                x_lo, x_hi = x_all.min(), x_all.max()

            if len(sub) > max_pts:
                sel = rng.choice(len(sub), size=max_pts, replace=False)
                xp, yp = x_all[sel], y_all[sel]
            else:
                xp, yp = x_all, y_all

            mask_disp = (xp >= x_lo) & (xp <= x_hi) & (yp >= y_lim[0]) & (yp <= y_lim[1])
            ax.scatter(xp[mask_disp], yp[mask_disp], s=7, alpha=0.18, color=color, edgecolors='none')

            m_fit = (x_all >= x_lo) & (x_all <= x_hi)
            slope, intercept = np.polyfit(x_all[m_fit], y_all[m_fit], 1)
            xs = np.linspace(x_lo, x_hi, 100)
            ax.plot(xs, slope * xs + intercept, color='#111827', lw=2.0, ls='--')
            ax.axhline(0, color='#94A3B8', lw=0.8, alpha=0.6)

            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(y_lim)
            if row_i == 0:
                ax.set_title(title, fontweight='bold', fontsize=11)
            if col_i == 0:
                ax.set_ylabel(h_lbl, fontweight='bold')

            p_str = lambda p: '<1e-4' if p < 1e-4 else f'{p:.3f}'
            ax.text(
                0.03, 0.96,
                f"r={pr:+.3f} (p={p_str(pp)})\n\u03c1={sr:+.3f} (p={p_str(sp)})",
                transform=ax.transAxes, va='top', ha='left', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.88, edgecolor='#CBD5E1')
            )

    fig.suptitle(suptitle, fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_decile_grid(dec_og_1q, dec_og_1y, dec_our_1q, dec_our_1y, save_path=None):
    """Plot 2x2 grid of 10-decile Mean, Median, CAPM Alpha, and Sharpe for OG & Our variants."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=140)
    metrics = [
        ('Mean Ann %', 'Mean Annualized Return (%)'),
        ('Median Ann %', 'Median Annualized Return (%)'),
        ('CAPM Alpha %', 'Realized CAPM Alpha vs. S&P 500 (% / yr)'),
        ('Sharpe', 'Realized Sharpe Ratio'),
    ]
    series_list = [
        (dec_og_1q, 'OG (1Q)', '#6EE7B7', '--', 'o'),
        (dec_og_1y, 'OG (1Y)', '#059669', '-', 'o'),
        (dec_our_1q, 'Our (1Q)', '#FCD34D', '--', 's'),
        (dec_our_1y, 'Our (1Y)', '#D97706', '-', 's'),
    ]

    x = np.arange(1, 11)
    for ax, (col, title) in zip(axes.flat, metrics):
        for ddf, lbl, col_hex, ls, mk in series_list:
            ax.plot(x, ddf[col], label=lbl, color=col_hex, linestyle=ls, marker=mk, lw=2.2, markersize=5.5)
        if 'Alpha' in col:
            ax.axhline(0, color='#64748B', lw=1.0, ls=':')
        ax.set_xticks(x)
        ax.set_xticklabels([f'D{i}' for i in x])
        ax.set_title(title, fontweight='bold', fontsize=11.5)
        ax.legend(fontsize=8.5, frameon=True)

    fig.suptitle('10-Decile Performance (D1 Lowest Score \u2192 D10 Highest Score): OG vs. Our Variant',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_optimum_comparison(curves, s_spx, rf_d, save_path=None):
    """Plot $10,000 cumulative equity curves and drawdowns vs. SPX and NDX."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.5, 8.2), dpi=140, sharex=True, gridspec_kw={'height_ratios': [2.2, 1.0]}
    )

    for s, lbl, col, lw, ls in curves:
        eq = 10000.0 * (1 + s).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        st = calc_stats(s, s_spx, rf_d)
        ax1.plot(eq.index, eq.values, label=f"{lbl} ({st['Ann %']:.1f}%/yr, Sharpe {st['Sharpe']:.2f})",
                 color=col, lw=lw, ls=ls)
        ax2.plot(dd.index, dd.values, color=col, lw=lw * 0.85, ls=ls)

    ax1.set_ylabel('Portfolio Value ($10,000 Start)', fontweight='bold')
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter('${x:,.0f}'))
    ax1.set_title('Theoretical Optimum & 50/50 NDX Blend vs. S&P 500 and NASDAQ-100 (2017\u20132026)',
                  fontweight='bold', fontsize=13)
    ax1.legend(loc='upper left', fontsize=9.5, frameon=True)

    ax2.set_ylabel('Drawdown (%)', fontweight='bold')
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.axhline(0, color='#94A3B8', lw=0.8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_single_ratios(singles_dict, base_ann, save_path=None):
    """Bar chart comparing single-factor annual returns against combined rules."""
    labels = list(singles_dict.keys())
    vals = [singles_dict[k]['Ann %'] for k in labels]
    colors = ['#64748B', '#0EA5E9', '#94A3B8', '#F59E0B', '#10B981', '#D97706']

    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=140)
    bars = ax.bar(labels, vals, color=colors[:len(labels)], width=0.58)
    ax.axhline(base_ann, color='#475569', ls='--', lw=1.4, label=f'Quality Base EW ({base_ann:.2f}%)')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=9.5)
    ax.set_ylabel('Annualized Return (%)', fontweight='bold')
    ax.set_title('Single Ratios vs. Combined Magic Formula Rules (2017\u20132026)', fontweight='bold', fontsize=12.5)
    ax.set_ylim(0, max(vals) + 3.0)
    ax.legend(frameon=True)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_horizon_ic(ic_63, ic_252, save_path=None):
    """Grouped bar chart of 63d vs 252d Spearman IC."""
    names = list(ic_63.keys())
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=140)
    ax.bar(x - w / 2, [ic_63[k] for k in names], width=w, label='1 Quarter (63d)', color='#94A3B8')
    ax.bar(x + w / 2, [ic_252[k] for k in names], width=w, label='1 Year (252d)', color='#10B981')
    ax.axhline(0, color='#475569', lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight='bold')
    ax.set_ylabel('Mean Spearman IC', fontweight='bold')
    ax.set_title('Cross-Sectional Rank Correlation: 1 Quarter vs. 1 Year Ahead', fontweight='bold', fontsize=12.5)
    ax.legend(frameon=True)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_sweeps(ns, sw_n_og, sw_n_our, reb_lbls, sw_r_og, sw_r_our, save_path=None):
    """Two-panel sweep over portfolio width N and rebalance speed."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=140)
    ax1.plot(ns, sw_n_og, marker='o', markersize=4, lw=2.2, color='#10B981', label='Original MF')
    ax1.plot(ns, sw_n_our, marker='s', markersize=4, lw=2.2, color='#F59E0B', label='Our Ranking')
    ax1.set_xlabel('Number of Stocks (N)', fontweight='bold')
    ax1.set_ylabel('Annualized Return (%)', fontweight='bold')
    ax1.set_title('Book Size Sweep (N = 20\u201340, Annual)', fontweight='bold')
    ax1.legend(frameon=True)

    ax2.plot(reb_lbls, sw_r_og, marker='o', markersize=5.5, lw=2.2, color='#10B981', label='Original MF')
    ax2.plot(reb_lbls, sw_r_our, marker='s', markersize=5.5, lw=2.2, color='#F59E0B', label='Our Ranking')
    ax2.set_xlabel('Rebalance Interval', fontweight='bold')
    ax2.set_ylabel('Annualized Return (%)', fontweight='bold')
    ax2.set_title('Rebalance Speed Sweep (Top 30)', fontweight='bold')
    ax2.legend(frameon=True)

    fig.suptitle('Parameter Robustness: Book Size & Rebalance Cadence', fontweight='bold', fontsize=13, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_factor_attribution(ff_og, ff_our, save_path=None):
    """Plot 5-factor style loadings and residual annual alpha."""
    factors = ['SMB', 'VAL', 'QUAL', 'MOM']
    x = np.arange(len(factors))
    w = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=140, gridspec_kw={'width_ratios': [1.6, 1.0]})

    ax1.bar(x - w / 2, [ff_og[f] for f in factors], width=w, color='#10B981', label=f"Original MF (R\u00b2={ff_og['r2']})")
    ax1.bar(x + w / 2, [ff_our[f] for f in factors], width=w, color='#F59E0B', label=f"Our Ranking (R\u00b2={ff_our['r2']})")
    ax1.axhline(0, color='#475569', lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(factors, fontweight='bold')
    ax1.set_ylabel('Factor Loading', fontweight='bold')
    ax1.set_title('Homemade 5-Factor Style Loadings', fontweight='bold')
    ax1.legend(frameon=True)

    ax2.bar(['Original MF', 'Our Ranking'], [ff_og['alpha'], ff_our['alpha']], color=['#10B981', '#F59E0B'], width=0.45)
    for idx, val in enumerate([ff_og['alpha'], ff_our['alpha']]):
        ax2.text(idx, val + 0.15, f"+{val:.2f}%/yr", ha='center', fontweight='bold')
    ax2.set_ylabel('Residual Alpha (% / yr)', fontweight='bold')
    ax2.set_title('Annualized 5-Factor Alpha', fontweight='bold')
    ax2.set_ylim(0, max(ff_og['alpha'], ff_our['alpha']) + 1.2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_rolling_alpha_beta(half_decade, ra, inv_b, save_path=None):
    """Plot half-decade CAPM alpha bars alongside trailing 252d rolling alpha & inverse beta."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), dpi=140, gridspec_kw={'width_ratios': [1.0, 1.5]})

    x = np.arange(2)
    w = 0.32
    ax1.bar(x - w / 2, [half_decade['OG_17_21'], half_decade['OG_22_26']], width=w, color='#10B981', label='Original MF')
    ax1.bar(x + w / 2, [half_decade['Our_17_21'], half_decade['Our_22_26']], width=w, color='#F59E0B', label='Our Ranking')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['2017\u20132021', '2022\u20132026'], fontweight='bold')
    ax1.set_ylabel('CAPM Alpha (% / yr)', fontweight='bold')
    ax1.set_title('Half-Decade CAPM Alpha', fontweight='bold')
    ax1.legend(frameon=True)

    ax2.plot(ra.index, ra.values, color='#10B981', lw=2.0, label='Rolling 252d Alpha (%/yr)')
    ax2.axhline(0, color='#64748B', ls='--', lw=1.0)
    ax2.set_ylabel('Rolling Alpha (% / yr)', color='#10B981', fontweight='bold')
    ax2_r = ax2.twinx()
    ax2_r.plot(inv_b.index, inv_b.values, color='#0EA5E9', lw=2.0, alpha=0.85, label='Inverse Beta (1/\u03b2)')
    ax2_r.set_ylabel('Inverse Beta (1/\u03b2)', color='#0EA5E9', fontweight='bold')
    ax2.set_title('Original MF: Rolling 252d Alpha & Inverse Beta', fontweight='bold')

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
