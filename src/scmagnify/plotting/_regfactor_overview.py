"""Three-panel RegFactor overview plot (Lag bubble-heatmap, Top TF heatmap, Pseudotime ridgeline)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mudata import MuData

from scmagnify.plotting._palettes import default_26
from scmagnify.plotting._utils import _setup_rc_params, savefig_or_show
from scmagnify.utils import _get_data_modal, _to_dense, d

if TYPE_CHECKING:
    from anndata import AnnData

    from scmagnify.GRNMuData import GRNMuData

__all__ = ["regfactor_overview"]


@d.dedent
def regfactor_overview(
    data: AnnData | MuData | GRNMuData,
    regfactor_key: str = "regfactors",
    mod_key: str = "RegFactor",
    rna_modal: str = "RNA",
    time_key: str | None = "palantir_pseudotime",
    lag_key: str = "Lag",
    tf_key: str = "TF",
    n_top_tfs: int = 5,
    n_bins: int = 60,
    lag_cmap: str = "Reds",
    tf_cmap: str | None = None,
    palette: list[str] | str | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
    context: str | None = None,
    default_context: dict | None = None,
    font_scale: float | None = 1.0,
    theme: str | None = "ticks",
    show: bool | None = None,
    save: bool | str | None = None,
) -> tuple[plt.Figure, dict[str, plt.Axes]] | None:
    """
    Publication-grade planar overview of decomposed RegFactors.

    Combines up to three aligned panels:
    1. **Lag × RegFactor Bubble-Heatmap**: shows multi-scale temporal weights and dominant lags.
    2. **Top TF Loadings Heatmap**: highlights co-regulating TF modules ordered by dominant RegFactor.
    3. **Pseudotime Activity Ridgeline** (when ``mod_key`` and ``time_key`` are present): shows
       temporal activation profiles of each RegFactor along pseudotime.
    """
    if regfactor_key not in data.uns:
        raise KeyError(f"Key '{regfactor_key}' not found in `data.uns`.")
    decomp = data.uns[regfactor_key]
    if lag_key not in decomp or tf_key not in decomp:
        raise KeyError(f"Expected '{lag_key}' and '{tf_key}' in `data.uns['{regfactor_key}']`.")

    lag_df = decomp[lag_key].copy()  # (n_lags, n_factors)
    tf_df = decomp[tf_key].copy()  # (n_tfs, n_factors)
    rf_names = list(lag_df.columns)
    n_rf = len(rf_names)

    # Resolve colors per RegFactor
    if isinstance(palette, list):
        rf_colors = [palette[i % len(palette)] for i in range(n_rf)]
    elif isinstance(palette, str):
        cmap_obj = plt.get_cmap(palette)
        rf_colors = [mpl.colors.to_hex(cmap_obj(i / max(1, n_rf - 1))) for i in range(n_rf)]
    elif f"{regfactor_key}_colors" in data.uns and len(data.uns[f"{regfactor_key}_colors"]) >= n_rf:
        rf_colors = list(data.uns[f"{regfactor_key}_colors"][:n_rf])
    else:
        rf_colors = [default_26[i % len(default_26)] for i in range(n_rf)]

    # Check if pseudotime ridgeline can be drawn
    has_ridgeline = False
    time_vals = None
    act_df = None
    if isinstance(data, MuData) and mod_key in data.mod and time_key is not None:
        act_adata = data.mod[mod_key]
        if time_key in act_adata.obs:
            time_vals = act_adata.obs[time_key].to_numpy(dtype=float)
        else:
            rna_adata = _get_data_modal(data, rna_modal)
            if time_key in rna_adata.obs:
                time_vals = rna_adata.obs[time_key].to_numpy(dtype=float)
        if time_vals is not None and all(rf in act_adata.var_names for rf in rf_names):
            act_mat = _to_dense(act_adata[:, rf_names].X).astype(float)
            act_df = pd.DataFrame(act_mat, columns=rf_names)
            has_ridgeline = True

    # Select and order Top TFs by dominant RegFactor for block-diagonal structure
    top_tf_list: list[str] = []
    seen_tfs: set[str] = set()
    for rf in rf_names:
        for tf_name in tf_df[rf].nlargest(n_top_tfs).index:
            if tf_name not in seen_tfs:
                seen_tfs.add(tf_name)
                top_tf_list.append(tf_name)
    tf_sub = tf_df.loc[top_tf_list].copy()
    dom_rf = np.argmax(np.abs(tf_sub.to_numpy()), axis=1)
    tf_sub["_dom"] = dom_rf
    tf_sub["_peak"] = np.max(np.abs(tf_sub[rf_names].to_numpy()), axis=1)
    tf_sub = tf_sub.sort_values(["_dom", "_peak"], ascending=[True, False]).drop(columns=["_dom", "_peak"])

    n_cols = 3 if has_ridgeline else 2
    width_ratios = [1.15, 2.0, 1.5] if has_ridgeline else [1.15, 2.2]
    if figsize is None:
        figsize = (4.8 * n_cols, max(4.2, 0.55 * max(n_rf, len(tf_sub) * 0.45) + 1.5))

    rc_params = _setup_rc_params(context, default_context, font_scale, theme)
    with mpl.rc_context(rc_params):
        fig = plt.figure(figsize=figsize, dpi=dpi)
        gs = gridspec.GridSpec(
            2,
            n_cols,
            figure=fig,
            width_ratios=width_ratios,
            height_ratios=[14, 0.9],
            wspace=0.45,
            hspace=0.38,
        )
        axes_dict: dict[str, plt.Axes] = {}

        # --- Panel A: Lag x RegFactor Bubble-Heatmap ---
        ax_lag = fig.add_subplot(gs[0, 0])
        axes_dict["lag"] = ax_lag
        lag_mat = lag_df.T.loc[rf_names].to_numpy(dtype=float)  # (n_rf, n_lags)
        abs_lag = np.abs(lag_mat)
        max_abs_lag = float(np.nanmax(abs_lag)) if abs_lag.size and np.nanmax(abs_lag) > 0 else 1.0
        min_lag, max_lag = float(np.nanmin(lag_mat)), float(np.nanmax(lag_mat))
        if max_lag <= min_lag:
            max_lag = min_lag + 1.0

        xs, ys, sizes, cols, edge_cols, lws = [], [], [], [], [], []
        peak_lags = np.argmax(abs_lag, axis=1)
        for r_i in range(n_rf):
            for c_i in range(lag_mat.shape[1]):
                val = lag_mat[r_i, c_i]
                xs.append(c_i)
                ys.append(r_i)
                sizes.append(40.0 + 320.0 * (abs(val) / max_abs_lag))
                cols.append(val)
                is_peak = c_i == peak_lags[r_i]
                edge_cols.append("#111111" if is_peak else "#CCCCCC")
                lws.append(1.4 if is_peak else 0.5)

        sc_lag = ax_lag.scatter(
            xs,
            ys,
            s=sizes,
            c=cols,
            cmap=lag_cmap,
            vmin=min_lag,
            vmax=max_lag,
            edgecolors=edge_cols,
            linewidths=lws,
            zorder=3,
        )
        ax_lag.set_xticks(np.arange(lag_mat.shape[1]))
        ax_lag.set_xticklabels([str(c) for c in lag_df.index], rotation=45, ha="right", fontsize=8)
        ax_lag.set_yticks(np.arange(n_rf))
        ax_lag.set_yticklabels(rf_names, fontsize=9, fontweight="bold")
        ax_lag.set_xlim(-0.6, lag_mat.shape[1] - 0.4)
        ax_lag.set_ylim(-0.6, n_rf - 0.4)
        ax_lag.invert_yaxis()
        ax_lag.grid(True, linestyle=":", alpha=0.45, zorder=0)
        ax_lag.set_title("Time-Lag Loadings", fontsize=10, fontweight="bold", pad=8)
        sns.despine(ax=ax_lag)

        cax_lag = fig.add_subplot(gs[1, 0])
        cb_lag = fig.colorbar(sc_lag, cax=cax_lag, orientation="horizontal")
        cb_lag.ax.tick_params(labelsize=7)
        cb_lag.set_label("Lag Weight", fontsize=8)

        # --- Panel B: Top TF Loadings Heatmap ---
        ax_tf = fig.add_subplot(gs[0, 1])
        axes_dict["tf"] = ax_tf
        tf_vals = tf_sub[rf_names].to_numpy(dtype=float).T  # (n_rf, n_tfs)
        has_neg = bool(np.nanmin(tf_vals) < 0)
        resolved_tf_cmap = tf_cmap or ("RdBu_r" if has_neg else "YlGnBu")
        if has_neg:
            vlim = float(np.nanmax(np.abs(tf_vals))) or 1.0
            vmin_tf, vmax_tf = -vlim, vlim
        else:
            vmin_tf, vmax_tf = float(np.nanmin(tf_vals)), float(np.nanmax(tf_vals))
            if vmax_tf <= vmin_tf:
                vmax_tf = vmin_tf + 1.0

        im_tf = ax_tf.imshow(
            tf_vals, aspect="auto", cmap=resolved_tf_cmap, vmin=vmin_tf, vmax=vmax_tf, interpolation="nearest"
        )
        ax_tf.set_xticks(np.arange(len(tf_sub)))
        ax_tf.set_xticklabels(tf_sub.index, rotation=60, ha="right", fontsize=8, fontstyle="italic")
        ax_tf.set_yticks(np.arange(n_rf))
        ax_tf.set_yticklabels(rf_names, fontsize=8)
        ax_tf.set_xticks(np.arange(-0.5, len(tf_sub), 1), minor=True)
        ax_tf.set_yticks(np.arange(-0.5, n_rf, 1), minor=True)
        ax_tf.grid(which="minor", color="white", linestyle="-", linewidth=0.6)
        ax_tf.tick_params(which="minor", bottom=False, left=False)
        ax_tf.set_title(f"Top {n_top_tfs} TF Loadings / RegFactor", fontsize=10, fontweight="bold", pad=8)

        cax_tf = fig.add_subplot(gs[1, 1])
        cb_tf = fig.colorbar(im_tf, cax=cax_tf, orientation="horizontal")
        cb_tf.ax.tick_params(labelsize=7)
        cb_tf.set_label("TF Loading", fontsize=8)

        # --- Panel C: Pseudotime Activity Ridgeline ---
        if has_ridgeline and time_vals is not None and act_df is not None:
            ax_ridge = fig.add_subplot(gs[0, 2])
            axes_dict["ridgeline"] = ax_ridge

            valid = np.isfinite(time_vals)
            t_valid = time_vals[valid]
            act_valid = act_df.loc[valid].reset_index(drop=True)
            n_effective_bins = max(5, min(n_bins, len(t_valid) // 2))
            bin_edges = np.linspace(t_valid.min(), t_valid.max(), n_effective_bins + 1)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            bin_idx = np.clip(np.digitize(t_valid, bin_edges) - 1, 0, n_effective_bins - 1)

            for r_i, rf in enumerate(rf_names):
                y_raw = np.array(
                    [
                        act_valid.loc[bin_idx == b, rf].mean() if np.any(bin_idx == b) else np.nan
                        for b in range(n_effective_bins)
                    ],
                    dtype=float,
                )
                y_series = (
                    pd.Series(y_raw)
                    .interpolate(limit_direction="both")
                    .rolling(3, center=True, min_periods=1)
                    .mean()
                    .to_numpy()
                )
                ymin, ymax = float(np.nanmin(y_series)), float(np.nanmax(y_series))
                y_norm = (y_series - ymin) / (ymax - ymin) * 0.85 if ymax > ymin else np.full_like(y_series, 0.4)
                baseline = float(n_rf - 1 - r_i)
                ax_ridge.fill_between(
                    bin_centers, baseline, baseline + y_norm, color=rf_colors[r_i], alpha=0.65, zorder=r_i + 1
                )
                ax_ridge.plot(bin_centers, baseline + y_norm, color="#222222", linewidth=1.0, zorder=r_i + 1)

            ax_ridge.set_yticks(np.arange(n_rf) + 0.25)
            ax_ridge.set_yticklabels(rf_names[::-1], fontsize=8)
            ax_ridge.set_ylim(-0.1, n_rf + 0.1)
            ax_ridge.set_xlim(bin_centers[0], bin_centers[-1])
            ax_ridge.set_xlabel(time_key, fontsize=9)
            ax_ridge.set_title("Pseudotime Activity", fontsize=10, fontweight="bold", pad=8)
            sns.despine(ax=ax_ridge, left=True)

            ax_empty_bot = fig.add_subplot(gs[1, 2])
            ax_empty_bot.axis("off")

        savefig_or_show("regfactor_overview", dpi=dpi, save=save, show=show)
        if show is False:
            return fig, axes_dict
