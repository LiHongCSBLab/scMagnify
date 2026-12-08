"""Publication-grade functional enrichment bubble / dot plot."""

from __future__ import annotations

import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scmagnify.plotting._utils import _setup_rc_params, savefig_or_show
from scmagnify.utils import d

__all__ = ["enrichment_dotplot"]

_PREFIX_RE = re.compile(r"^(GOBP|GOMF|GOCC|KEGG|REACTOME|HALLMARK|WP)_", re.IGNORECASE)


def _clean_term_label(term: str, max_len: int = 45) -> str:
    """Format gene set names cleanly for publication figures."""
    cleaned = _PREFIX_RE.sub("", str(term)).replace("_", " ").strip().title()
    if len(cleaned) > max_len:
        return cleaned[: max(1, max_len - 3)].rstrip() + "..."
    return cleaned


@d.dedent
def enrichment_dotplot(
    enrich_res: pd.DataFrame | dict[str, pd.DataFrame],
    group_col: str | None = None,
    term_col: str = "Term",
    fdr_col: str = "FDR p-value",
    score_col: str = "Combined score",
    size_col: str = "Odds ratio",
    top_n: int = 8,
    fdr_cutoff: float = 0.05,
    format_terms: bool = True,
    max_label_len: int = 45,
    cmap: str = "YlOrRd",
    size_range: tuple[float, float] = (35.0, 260.0),
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
    title: str | None = None,
    context: str | None = None,
    default_context: dict | None = None,
    font_scale: float | None = 1.0,
    theme: str | None = "whitegrid",
    show: bool | None = None,
    save: bool | str | None = None,
) -> tuple[plt.Figure, plt.Axes] | None:
    """
    Plot functional enrichment results as a publication-grade bubble plot.

    Supports both:
    - **Single-group mode**: ``enrich_res`` is a single ``FuncEnrich`` DataFrame.
    - **Multi-group matrix mode**: ``enrich_res`` is a ``dict[group_name, DataFrame]``
      (e.g., across RegFactors) or a long DataFrame with ``group_col``.
    """
    is_multi = isinstance(enrich_res, dict) or group_col is not None

    if isinstance(enrich_res, dict):
        frames = []
        group_order = list(enrich_res.keys())
        for grp, df_g in enrich_res.items():
            if df_g is None or df_g.empty:
                continue
            sub = df_g.copy()
            sub["_group"] = str(grp)
            frames.append(sub)
        if not frames:
            raise ValueError("All enrichment DataFrames in `enrich_res` are empty.")
        df_all = pd.concat(frames, axis=0, ignore_index=True)
        grp_key = "_group"
    elif isinstance(enrich_res, pd.DataFrame):
        if enrich_res.empty:
            raise ValueError("`enrich_res` DataFrame is empty.")
        df_all = enrich_res.copy()
        grp_key = group_col
        group_order = list(dict.fromkeys(df_all[grp_key].astype(str))) if grp_key is not None else []
    else:
        raise TypeError(f"`enrich_res` must be a DataFrame or dict of DataFrames, got {type(enrich_res).__name__}.")

    for col in (term_col, fdr_col, score_col, size_col):
        if col not in df_all.columns:
            raise KeyError(f"Column '{col}' not found in enrichment DataFrame.")

    fdr_vals = np.clip(df_all[fdr_col].to_numpy(dtype=float), 1e-300, 1.0)
    df_all["_neg_log10_fdr"] = -np.log10(fdr_vals)

    rc_params = _setup_rc_params(context, default_context, font_scale, theme)

    if is_multi and grp_key is not None:
        selected_terms: list[str] = []
        seen: set[str] = set()
        for grp in group_order:
            sub_g = df_all[df_all[grp_key].astype(str) == str(grp)]
            sig_g = sub_g[sub_g[fdr_col] < fdr_cutoff]
            pool = sig_g if not sig_g.empty else sub_g
            top_g = pool.sort_values(score_col, ascending=False).head(top_n)
            for term in top_g[term_col]:
                if term not in seen:
                    seen.add(term)
                    selected_terms.append(term)

        plot_df = df_all[df_all[term_col].isin(selected_terms)].copy()
        term_to_y = {t: i for i, t in enumerate(selected_terms)}
        grp_to_x = {g: i for i, g in enumerate(group_order)}
        plot_df["_x"] = plot_df[grp_key].astype(str).map(grp_to_x)
        plot_df["_y"] = plot_df[term_col].map(term_to_y)
        y_labels = [_clean_term_label(t, max_label_len) if format_terms else str(t) for t in selected_terms]

        if figsize is None:
            figsize = (max(5.5, 0.75 * len(group_order) + 4.2), max(4.2, 0.35 * len(selected_terms) + 1.5))
    else:
        sig_df = df_all[df_all[fdr_col] < fdr_cutoff]
        pool = sig_df if not sig_df.empty else df_all
        plot_df = pool.sort_values(score_col, ascending=False).head(top_n).copy()
        plot_df = plot_df.iloc[::-1].reset_index(drop=True)
        plot_df["_x"] = plot_df[score_col].to_numpy(dtype=float)
        plot_df["_y"] = np.arange(len(plot_df))
        y_labels = [_clean_term_label(t, max_label_len) if format_terms else str(t) for t in plot_df[term_col].tolist()]

        if figsize is None:
            figsize = (7.2, max(3.8, 0.42 * len(plot_df) + 1.4))

    size_vals = plot_df[size_col].to_numpy(dtype=float)
    s_min, s_max = float(np.nanmin(size_vals)), float(np.nanmax(size_vals))
    if s_max > s_min:
        scaled_sizes = size_range[0] + (size_range[1] - size_range[0]) * (size_vals - s_min) / (s_max - s_min)
    else:
        scaled_sizes = np.full_like(size_vals, 0.5 * (size_range[0] + size_range[1]))

    color_vals = plot_df["_neg_log10_fdr"].to_numpy(dtype=float)
    c_min, c_max = 0.0, max(float(np.nanmax(color_vals)), 1.0)
    is_sig = plot_df[fdr_col].to_numpy(dtype=float) < fdr_cutoff
    edge_colors = ["#111111" if sig else "#888888" for sig in is_sig]
    linewidths = [1.1 if sig else 0.5 for sig in is_sig]

    with mpl.rc_context(rc_params):
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.subplots_adjust(left=0.42, right=0.76, top=0.90, bottom=0.14)

        sc_plot = ax.scatter(
            plot_df["_x"],
            plot_df["_y"],
            s=scaled_sizes,
            c=color_vals,
            cmap=cmap,
            vmin=c_min,
            vmax=c_max,
            edgecolors=edge_colors,
            linewidths=linewidths,
            zorder=3,
        )

        ax.set_yticks(np.arange(len(y_labels)))
        ax.set_yticklabels(y_labels, fontsize=8.5)
        ax.set_ylim(-0.6, len(y_labels) - 0.4)

        if is_multi and grp_key is not None:
            ax.set_xticks(np.arange(len(group_order)))
            ax.set_xticklabels(group_order, rotation=35, ha="right", fontsize=9)
            ax.set_xlim(-0.6, len(group_order) - 0.4)
            ax.invert_yaxis()
        else:
            ax.set_xlabel(score_col, fontsize=10)
            xmin, xmax = float(np.min(plot_df["_x"])), float(np.max(plot_df["_x"]))
            pad = 0.08 * (xmax - xmin) if xmax > xmin else 1.0
            ax.set_xlim(xmin - pad, xmax + pad)

        ax.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_title(title or "Functional Enrichment", fontsize=11, fontweight="bold", pad=10)
        sns.despine(ax=ax)

        # Dedicated right-hand legend rail (colorbar + size legend)
        cax = fig.add_axes([0.80, 0.56, 0.022, 0.28])
        cb = fig.colorbar(sc_plot, cax=cax, orientation="vertical")
        cb.set_label("-log10(FDR)", fontsize=8.5)
        cb.ax.tick_params(labelsize=8)

        sax = fig.add_axes([0.79, 0.18, 0.19, 0.28])
        sax.axis("off")
        sax.set_xlim(0, 1)
        sax.set_ylim(0, 1)
        sax.text(0.05, 0.92, size_col, fontsize=8.5, fontweight="bold", va="top", ha="left")
        rep_vals = [s_min, 0.5 * (s_min + s_max), s_max] if s_max > s_min else [s_min]
        rep_sizes = (
            [size_range[0], 0.5 * (size_range[0] + size_range[1]), size_range[1]]
            if s_max > s_min
            else [0.5 * (size_range[0] + size_range[1])]
        )
        y_pts = np.linspace(0.65, 0.18, len(rep_vals))
        sax.scatter([0.22] * len(rep_vals), y_pts, s=rep_sizes, facecolor="white", edgecolor="#222222", linewidths=0.9)
        for y_pt, val in zip(y_pts, rep_vals, strict=False):
            sax.text(0.48, y_pt, f"{val:.2g}", va="center", ha="left", fontsize=8)

        savefig_or_show("enrichment_dotplot", dpi=dpi, save=save, show=show)
        if show is False:
            return fig, ax
