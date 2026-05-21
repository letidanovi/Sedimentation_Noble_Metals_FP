"""
LDA Downcomer Profile Analysis
================================
Tesi MSc — Letizia Danovi, TU Delft / Reactor Institute Delft
Airlift column, downcomer velocity profile U(z)

File format: .txt (DXEX v5), semicolon-separated, European decimals.
Structure:
  - 1 group per z level (e.g. Measurement_top_buffle)
  - 6-7 files per group = 6-7 y positions (depth in column)
  - Each file = 1 independent measurement point

Produce:
  - U_z medio per livello z  (media su y ad ogni altezza)
  - U_z medio globale        (media su tutto il downcomer -> tau_ciclo)
  - Layout punti di misura (vista frontale + sezione)
  - Data rate per punto di misura
  - Profilo U(y) per ogni livello z
"""

import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import defaultdict

# ── 1. PARSER SINGOLO FILE ────────────────────────────────────────────────────

def parse_txt(filepath: str) -> dict | None:
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        lines = [l.strip() for l in f.readlines()]

    y_mm = x_mm = z_mm = None
    data_start = None

    for i, line in enumerate(lines):
        m = re.search(
            r'([\d.,\-]+)\s*mm\s*;\s*([\d.,\-]+)\s*mm\s*;\s*([\d.,\-]+)\s*mm',
            line
        )
        if m:
            y_mm = float(m.group(1).replace(',', '.'))
            x_mm = float(m.group(2).replace(',', '.'))
            z_mm = float(m.group(3).replace(',', '.'))

        if line.startswith('"Row#"') or line.startswith('Row#'):
            data_start = i + 1
            break
        if re.match(r'^\d+;', line) and data_start is None:
            data_start = i
            break

    if data_start is None:
        return None

    velocities = []
    for line in lines[data_start:]:
        parts = line.split(';')
        if len(parts) < 2:
            continue
        try:
            velocities.append(float(parts[1].replace(',', '.')))
        except ValueError:
            continue

    if not velocities:
        return None

    v = np.array(velocities)
    return {
        'filename': os.path.basename(filepath),
        'y_mm':     y_mm,
        'x_mm':     x_mm,
        'z_mm':     z_mm,
        'mean':     float(np.mean(v)),
        'std':      float(np.std(v, ddof=1)),
        'N':        len(v),
    }


# ── 2. CARICAMENTO FILE ───────────────────────────────────────────────────────

def group_name(filename: str) -> str:
    name = os.path.basename(filename)
    name = re.sub(r'\.\d+\.txt$', '', name)
    name = re.sub(r'\.txt$', '', name)
    return name


def load_all(folder: str = '.') -> pd.DataFrame:
    paths = sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith('.txt') and '(1)' not in f
    ])

    if not paths:
        raise FileNotFoundError(f"Nessun file .txt trovato in '{folder}'")

    print(f"Trovati {len(paths)} file .txt\n")

    records = []
    skipped = []
    for fp in paths:
        r = parse_txt(fp)
        if r is None:
            skipped.append(os.path.basename(fp))
            continue
        r['group'] = group_name(fp)
        records.append(r)

    if skipped:
        print(f"  [WARN] Saltati {len(skipped)} file: {skipped}\n")

    df = (pd.DataFrame(records)
            .sort_values(['z_mm', 'y_mm'])
            .reset_index(drop=True))

    print(f"{'Gruppo (z level)':35}  {'z [mm]':>8}  {'n punti y':>9}  {'y values [mm]'}")
    print("-" * 80)
    for gname, grp in df.groupby('group'):
        y_vals = ', '.join([f"{v:.1f}" for v in sorted(grp['y_mm'])])
        print(f"  {gname:33}  {grp['z_mm'].iloc[0]:8.1f}  "
              f"{len(grp):9d}  [{y_vals}]")

    print(f"\nTotale: {len(df)} punti su {df['z_mm'].nunique()} livelli z.\n")
    return df


# ── 3. STATISTICHE ────────────────────────────────────────────────────────────

Z_LABELS = {
      0.0: 'Mixing zone',
    100.0: 'Top baffle',
    235.0: 'Mid baffle',
    247.0: 'Mid baffle (L)',
    285.0: 'Down baffle',
}

def compute_profiles(df: pd.DataFrame) -> tuple:
    def sem(s):
        return np.std(s, ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0.0
    def std_safe(s):
        return np.std(s, ddof=1) if len(s) > 1 else 0.0

    profile = (
        df.groupby('z_mm')
          .agg(
              U_mean   = ('mean', 'mean'),
              U_std    = ('mean', std_safe),
              U_sem    = ('mean', sem),
              n_points = ('mean', 'count'),
              N_total  = ('N',    'sum'),
          )
          .reset_index()
          .sort_values('z_mm')
    )
    profile['label'] = (profile['z_mm']
                        .map(Z_LABELS)
                        .fillna(profile['z_mm'].astype(str) + ' mm'))

    # Esclude mixing zone (z=0) dal calcolo globale
    df_down = df[df['z_mm'] != 0.0]
    down_means = df_down['mean'].values

    global_stats = {
        'U_global_mean':     float(np.mean(down_means)),
        'U_global_mean_abs': float(np.mean(np.abs(down_means))),
        'U_global_std':      float(np.std(down_means, ddof=1)),
        'U_global_sem':      float(np.std(down_means, ddof=1) / np.sqrt(len(down_means))),
        'n_points_total':    len(down_means),
    }
    return profile, global_stats


# ── 4. TAU_CICLO ──────────────────────────────────────────────────────────────

def compute_tau_cycle(global_stats: dict,
                      L_riser:     float = 0.27,
                      L_mixing:    float = 0.15,
                      L_downcomer: float = 0.27,
                      U_circ_ref:  float = 0.15,
                      ) -> tuple:
    U  = global_stats['U_global_mean_abs']
    dU = global_stats['U_global_sem']

    rows = []
    for label, u_val in [('LDA (questo lavoro)', U), ('Rif. 0.15 m/s', U_circ_ref)]:
        tau_r   = L_riser     / u_val
        tau_m   = L_mixing    / u_val
        tau_d   = L_downcomer / u_val
        tau_tot = tau_r + tau_m + tau_d
        rows.append({
            'Fonte':         label,
            'U_circ [m/s]':  round(u_val, 5),
            'tau_riser [s]': round(tau_r, 3),
            'tau_mix [s]':   round(tau_m, 3),
            'tau_down [s]':  round(tau_d, 3),
            'tau_ciclo [s]': round(tau_tot, 3),
        })

    tau_df  = pd.DataFrame(rows)
    tau_LDA = rows[0]['tau_ciclo [s]']
    dtau    = tau_LDA * dU / U
    return tau_df, tau_LDA, dtau


# ── 5. STAMPA RISULTATI ───────────────────────────────────────────────────────

def print_results(profile, global_stats, tau_df, tau_total, dtau):
    print("=" * 68)
    print("  U_z MEDIO PER LIVELLO z  (media sui punti y)")
    print("=" * 68)
    print(f"{'z [mm]':>8}  {'Label':22}  {'U_mean [m/s]':>12}  "
          f"{'+-SEM':>8}  {'n_y':>4}  {'N_tot':>7}")
    print("-" * 68)
    for _, row in profile.iterrows():
        print(f"{row['z_mm']:8.1f}  {row['label']:22}  {row['U_mean']:+12.5f}  "
              f"{row['U_sem']:8.5f}  {int(row['n_points']):4d}  {int(row['N_total']):7d}")

    print()
    print("=" * 68)
    print("  U_z MEDIO GLOBALE  (downcomer, esclude mixing zone)")
    print("=" * 68)
    print(f"  U_mean (con segno) = {global_stats['U_global_mean']:+.5f} m/s")
    print(f"  |U_mean|           = {global_stats['U_global_mean_abs']:.5f} m/s  <- usato per tau")
    print(f"  sigma              = {global_stats['U_global_std']:.5f} m/s")
    print(f"  SEM                = {global_stats['U_global_sem']:.5f} m/s")
    print(f"  n punti            = {global_stats['n_points_total']}")

    print()
    print("=" * 68)
    print("  TAU_CICLO")
    print("=" * 68)
    print(tau_df.to_string(index=False))
    print(f"\n  Incertezza tau_ciclo (LDA): +/- {dtau:.2f} s")


# ── 6. LAYOUT PUNTI DI MISURA ─────────────────────────────────────────────────

def plot_lda_layout(df, save=True, filename='lda_layout.pdf'):
    R = 15.0
    col_height = 420
    baffle_top = 270

    z_exclude = [247.0]
    z_levels  = sorted([z for z in df['z_mm'].unique()
                        if z not in z_exclude])

    z_label_map = {0.0: 'Mixing zone', 100.0: 'Top baffle',
                   235.0: 'Mid baffle', 285.0: 'Bottom baffle'}
    colors_z    = {0.0: '#E67E22', 100.0: '#2980B9',
                   235.0: '#27AE60', 285.0: '#C0392B'}
    z_to_height = {0.0: 320, 100.0: 270, 235.0: 135, 285.0: 20}

    def get_r(y_mm):
        return y_mm - 242.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7),
                                    gridspec_kw={'width_ratios': [1, 1.2]})
    fig.subplots_adjust(wspace=0.42)

    ax1.axvline(-R, color='#7F8C8D', lw=2)
    ax1.axvline( R, color='#7F8C8D', lw=2)
    ax1.axhline(0,  color='#7F8C8D', lw=2)
    ax1.plot([0, 0], [0, baffle_top], color='#2C3E50', lw=3)

    for z in z_levels:
        h   = z_to_height.get(z, baffle_top - z)
        col = colors_z.get(z, 'grey')
        lbl = z_label_map.get(z, f'z={z:.0f} mm')
        sub = df[df['z_mm'] == z].sort_values('y_mm')
        r_pts = get_r(sub['y_mm'].values)
        ax1.scatter(r_pts, [h]*len(r_pts), color=col, s=50,
                    zorder=5, label=lbl)
        ax1.axhline(h, color=col, lw=0.8, ls='--', alpha=0.4)

    ax1.annotate('', xy=(7.0, z_to_height[100.0]),
                xytext=(R+7, z_to_height[100.0]),
                arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=1.5))
    ax1.text(R+8, z_to_height[100.0], 'Laser', fontsize=8,
             color='#E74C3C', va='center')
    ax1.text( R*0.55, col_height*0.87, 'Downcomer', ha='center',
              fontsize=9, color='#1A5276', fontweight='bold')
    ax1.text(-R*0.55, col_height*0.87, 'Riser', ha='center',
              fontsize=9, color='#1A5276', fontweight='bold')
    ax1.text(0, col_height*0.96, 'Mixing zone', ha='center',
              fontsize=8.5, color='#784212')
    ax1.text(0.5, baffle_top/2, 'Baffle', ha='center', fontsize=8,
             color='#2C3E50', rotation=90, va='center',
             bbox=dict(fc='white', ec='none', alpha=0.7))
    ax1.set_xlim(-R-4, R+18)
    ax1.set_ylim(-20, col_height+25)
    ax1.set_xlabel('r from baffle centre [mm]', fontsize=9)
    ax1.set_ylabel('Height from bottom [mm]', fontsize=9)
    ax1.set_title('(a) Front view', fontsize=10, pad=8)
    ax1.tick_params(labelsize=8)
    ax1.legend(loc='lower left', fontsize=8, framealpha=0.9)

    theta = np.linspace(0, 2*np.pi, 400)
    ax2.plot(R*np.cos(theta), R*np.sin(theta), color='#7F8C8D', lw=2)
    ax2.plot([0, 0], [-R, R], color='#2C3E50', lw=3)

    for z in z_levels:
        col = colors_z.get(z, 'grey')
        lbl = z_label_map.get(z, f'z={z:.0f} mm')
        sub = df[df['z_mm'] == z].sort_values('y_mm')
        r_pts = get_r(sub['y_mm'].values)
        ax2.scatter(r_pts, [0]*len(r_pts), color=col, s=55,
                    zorder=5, label=lbl, alpha=0.9)

    ax2.axhline(0, color='grey', lw=0.6, ls=':', alpha=0.7)
    ax2.text(R+1.5, 0.6, 'Fixed x', fontsize=7.5, va='bottom', color='grey')
    ax2.text(-R*0.5, 0, 'Riser', ha='center', va='center',
             fontsize=9, color='#1A5276', fontweight='bold')
    ax2.text( R*0.55, R*0.6, 'Down-\ncomer', ha='center', va='center',
             fontsize=9, color='#1A5276', fontweight='bold')
    ax2.annotate('', xy=(R, -R-2.5), xytext=(-R, -R-2.5),
                arrowprops=dict(arrowstyle='<->', color='#2C3E50', lw=1.2))
    ax2.text(0, -R-4.5, 'D = 30 mm', ha='center',
             fontsize=8.5, color='#2C3E50')
    ax2.set_xlim(-R-3, R+7)
    ax2.set_ylim(-R-7, R+3)
    ax2.set_aspect('equal')
    ax2.set_xlabel('r from baffle centre [mm]', fontsize=9)
    ax2.set_ylabel('Lateral position [mm]', fontsize=9)
    ax2.set_title('(b) Cross-section (top view)', fontsize=10, pad=8)
    ax2.tick_params(labelsize=8)
    ax2.legend(loc='upper right', fontsize=8, framealpha=0.9)

    fig.suptitle('LDA measurement point layout', fontsize=11, y=1.01)
    plt.tight_layout()
    if save:
        fig.savefig(filename, bbox_inches='tight', dpi=150)
        fig.savefig(filename.replace('.pdf', '.png'),
                    bbox_inches='tight', dpi=150)
        print(f"Salvato: {filename}")
    plt.show()
    return fig


# ── 7. DATA RATE ──────────────────────────────────────────────────────────────

def plot_data_rate(df, save=True, filename='lda_data_rate.pdf'):
    z_exclude = [247.0]
    df_plot = df[~df['z_mm'].isin(z_exclude)].copy()
    df_plot['r_mm'] = df_plot['y_mm'] - 242.0

    z_to_height = {0.0: 320, 100.0: 270, 235.0: 135, 285.0: 20}
    df_plot['h_mm'] = df_plot['z_mm'].map(z_to_height)

    z_label_map = {0.0: 'Mixing zone', 100.0: 'Top baffle',
                   235.0: 'Mid baffle', 285.0: 'Bottom baffle'}

    bounds      = [0, 100, 1000, 10000, 100000, 1000000]
    colors_bins = ['#FFF3E0', '#FFE0B2', '#FFB74D', '#FF9800',
                   '#F57C00', '#E65100']
    cmap = mcolors.ListedColormap(colors_bins)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(6, 6))

    sc = ax.scatter(df_plot['r_mm'], df_plot['h_mm'],
                    c=df_plot['N'], cmap=cmap, norm=norm,
                    s=200, marker='s', edgecolors='k', linewidths=0.4,
                    zorder=5)

    for z, lbl in z_label_map.items():
        h = z_to_height.get(z)
        if h is not None and z in df_plot['z_mm'].values:
            ax.axhline(h, color='grey', lw=0.5, ls=':', alpha=0.5)
            ax.text(16.0, h, lbl, va='center', fontsize=8, color='#333')

    cb = plt.colorbar(sc, ax=ax, label='N samples')
    cb.set_ticks(bounds)
    cb.set_ticklabels([str(b) for b in bounds])

    ax.axvline(0, color='#2C3E50', lw=2, label='Baffle')
    ax.legend(fontsize=8, framealpha=0.9, loc='upper left')
    ax.set_xlabel('r from baffle [mm]', fontsize=9)
    ax.set_ylabel('Height from bottom [mm]', fontsize=9)
    ax.set_title('Data rate — LDA measurement points', fontsize=10)
    ax.set_xlim(-1, 19)
    ax.set_ylim(0, 350)
    ax.grid(True, lw=0.4, alpha=0.3)
    plt.tight_layout()

    if save:
        fig.savefig(filename, bbox_inches='tight', dpi=150)
        fig.savefig(filename.replace('.pdf', '.png'),
                    bbox_inches='tight', dpi=150)
        print(f"Salvato: {filename}")
    plt.show()
    return fig


# ── 8. U(y) PER OGNI LIVELLO Z ───────────────────────────────────────────────

def plot_u_y(df, profile, save=True, filename='lda_u_y.pdf'):
    z_exclude = [247.0, 0.0]
    z_levels  = sorted([z for z in df['z_mm'].unique()
                        if z not in z_exclude])

    z_label_map = {100.0: 'Top baffle',
                   235.0: 'Mid baffle', 285.0: 'Bottom baffle'}
    colors_z    = {100.0: '#2980B9',
                   235.0: '#27AE60', 285.0: '#C0392B'}

    n_z = len(z_levels)
    fig, axes = plt.subplots(1, n_z, figsize=(3.5 * n_z, 5),
                              sharex=True)
    if n_z == 1:
        axes = [axes]

    for ax, z in zip(axes, z_levels):
        sub = df[df['z_mm'] == z].sort_values('y_mm')
        col = colors_z.get(z, 'grey')
        lbl = z_label_map.get(z, f'z={z:.0f} mm')

        r_pts  = sub['y_mm'].values - 242.0
        u_vals = sub['mean'].values
        u_err  = sub['std'].values / np.sqrt(sub['N'].values)

        ax.errorbar(r_pts, u_vals,
                    yerr=u_err,
                    fmt='o', color=col,
                    ecolor=col, elinewidth=1.2,
                    capsize=4, markersize=6,
                    markeredgecolor='k', markeredgewidth=0.5,
                    zorder=5)

        ax.fill_between(r_pts,
                u_vals - sub['std'].values,
                u_vals + sub['std'].values,
                color=col, alpha=0.08)

        ax.axhline(0, color='grey', lw=0.8, ls=':', alpha=0.5)
        ax.axvline(0,  color='#2C3E50', lw=1, ls='--', alpha=0.5)
        ax.axvline(15, color='#7F8C8D', lw=1, ls='--', alpha=0.5)

        ax.set_xlim(-1, 18)
        ax.set_title(lbl, fontsize=9, color=col, fontweight='bold')
        ax.set_ylabel('$U_z$ [m/s]', fontsize=9)
        ax.set_xlabel('r from baffle [mm]', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, lw=0.4, alpha=0.4)

    # annotazioni parete e baffle dopo set_xlim
    for ax in axes:
        ymin = ax.get_ylim()[0]
        ax.text(2.2, ymin*0.88, 'Baffle',
                fontsize=7, color='#2C3E50')
        ax.text(14.0, ymin*0.88, 'Wall',
                fontsize=7, color='#7F8C8D')

    fig.suptitle('Lateral velocity profile $U_z(r)$ — Downcomer',
                 fontsize=11)
    plt.tight_layout()

    if save:
        fig.savefig(filename, bbox_inches='tight', dpi=150)
        fig.savefig(filename.replace('.pdf', '.png'),
                    bbox_inches='tight', dpi=150)
        print(f"Salvato: {filename}")
    plt.show()
    return fig

# ── 9. EXPORT ─────────────────────────────────────────────────────────────────

def export_results(df, profile, global_stats, tau_df):
    df.to_csv('lda_all_points.csv', index=False, float_format='%.6f')
    profile.to_csv('lda_profile_z.csv', index=False, float_format='%.6f')
    tau_df.to_csv('lda_tau_ciclo.csv', index=False, float_format='%.4f')
    with open('lda_global_mean.txt', 'w') as f:
        f.write("U_z MEDIO GLOBALE (downcomer)\n" + "=" * 40 + "\n")
        for k, v in global_stats.items():
            f.write(f"{k:25s} = {v:.6f}\n")
    print("Salvati: lda_all_points.csv, lda_profile_z.csv, "
          "lda_tau_ciclo.csv, lda_global_mean.txt")
def plot_sigma_ti(df, profile, save=True, filename='lda_sigma_ti.pdf'):
    """
    TI_z(r) = sigma_z / |U_mean| per ogni livello z
    (escluse mixing zone e z=247). Punti con TI > 2 esclusi.
    """
    z_exclude = [247.0, 0.0]
    z_levels  = sorted([z for z in df['z_mm'].unique()
                        if z not in z_exclude])

    z_label_map = {100.0: 'Top baffle',
                   235.0: 'Mid baffle', 285.0: 'Bottom baffle'}
    colors_z    = {100.0: '#2980B9',
                   235.0: '#27AE60', 285.0: '#C0392B'}

    TI_THRESHOLD = 2.0
    n_z = len(z_levels)
    fig, axes = plt.subplots(1, n_z, figsize=(3.5 * n_z, 4),
                              sharex=True, sharey=True)
    if n_z == 1:
        axes = [axes]

    for j, z in enumerate(z_levels):
        sub    = df[df['z_mm'] == z].sort_values('y_mm')
        col    = colors_z.get(z, 'grey')
        lbl    = z_label_map.get(z, f'z={z:.0f} mm')

        r_pts  = sub['y_mm'].values - 242.0
        sig_z  = sub['std'].values
        u_mean = np.abs(sub['mean'].values)

        with np.errstate(divide='ignore', invalid='ignore'):
            ti      = np.where(u_mean > 0.01, sig_z / u_mean, np.nan)
            ti_plot = np.where(ti <= TI_THRESHOLD, ti, np.nan)

        ax = axes[j]
        ax.scatter(r_pts, ti_plot, color=col, s=60,
                   edgecolors='k', linewidths=0.5, zorder=5)
        ax.plot(r_pts, ti_plot, color=col, lw=1, alpha=0.5)

        ax.axvline(0,   color='#2C3E50', lw=1, ls='--', alpha=0.5)
        ax.axvline(15,  color='#7F8C8D', lw=1, ls='--', alpha=0.5)
        ax.axhline(0.4, color='grey', lw=0.8, ls=':', alpha=0.5)
        ax.axhline(0.2, color='grey', lw=0.8, ls='--', alpha=0.5)

        ax.set_title(lbl, fontsize=9, color=col, fontweight='bold')
        ax.set_xlabel('r from baffle [mm]', fontsize=9)
        if j == 0:
            ax.set_ylabel('TI $= \\sigma_z / |\\bar{U}|$', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, lw=0.4, alpha=0.4)
        ax.set_xlim(-1, 18)

        ymin = ax.get_ylim()[0]
        ax.text(0.3,  0.02, 'Baffle', fontsize=7, color='#2C3E50',
                transform=ax.get_xaxis_transform())
        ax.text(14.0, 0.02, 'Wall',   fontsize=7, color='#7F8C8D',
                transform=ax.get_xaxis_transform())

    if n_z > 0:
        axes[-1].text(16.5, 0.4, 'TI = 40%', fontsize=7,
                      color='grey', va='center')
        axes[-1].text(16.5, 0.2, 'TI = 20%', fontsize=7,
                      color='grey', va='center')

    fig.suptitle('Turbulence intensity $\\mathrm{TI}_z$ — Downcomer',
                 fontsize=11)
    plt.tight_layout()

    if save:
        fig.savefig(filename, bbox_inches='tight', dpi=150)
        fig.savefig(filename.replace('.pdf', '.png'),
                    bbox_inches='tight', dpi=150)
        print(f"Salvato: {filename}")
    plt.show()
    return fig

# ── 10. MAIN ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    # In Colab: decommenta per caricare i file
    # from google.colab import files
    # uploaded = files.upload()

    folder = '.'

    df                      = load_all(folder)
    profile, global_stats   = compute_profiles(df)
    tau_df, tau_total, dtau = compute_tau_cycle(global_stats)

    print_results(profile, global_stats, tau_df, tau_total, dtau)
    export_results(df, profile, global_stats, tau_df)
    plot_lda_layout(df, save=True, filename='lda_layout.pdf')
    plot_data_rate(df, save=True, filename='lda_data_rate.pdf')
    plot_u_y(df, profile, save=True, filename='lda_u_y.pdf')
    plot_sigma_ti(df, profile, save=True, filename='lda_sigma_ti.pdf')
