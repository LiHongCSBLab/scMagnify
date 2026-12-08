"""Intracellular signaling-to-transcription cascade composite plot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

from scmagnify.plotting._palettes import default_20
from scmagnify.plotting._utils import _setup_rc_params, savefig_or_show
from scmagnify.utils import _get_data_modal, _to_dense, d

if TYPE_CHECKING:
    from typing import Literal

    from anndata import AnnData

    from scmagnify.GRNMuData import GRNMuData

__all__ = ["intracciplot"]


def _scale_values(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Safely min-max scale values to [low, high], guarding against constant arrays."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return np.full_like(arr, 0.5 * (low + high), dtype=float)
    return low + (high - low) * (arr - vmin) / (vmax - vmin)


def _group_mean_matrix(
    adata: AnnData,
    var_names: list[str],
    groupby: str,
    celltypes: list[str] | None,
    layer: str | None = None,
    standard_scale: Literal["var", "group"] | None = None,
    fallback_obs: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute a (genes x groups) mean expression/activity matrix in exact requested order."""
    if groupby in adata.obs:
        groups_series = adata.obs[groupby]
    elif fallback_obs is not None:
        groups_series = fallback_obs.reindex(adata.obs_names)
    else:
        raise KeyError(f"Groupby key '{groupby}' not found in adata.obs.")
    valid_vars = [v for v in var_names if v in adata.var_names]
    if not valid_vars:
        raise ValueError("None of the requested variables were found in adata.var_names.")

    if celltypes is not None:
        ordered_groups = [c for c in celltypes if c in set(groups_series.dropna().astype(str))]
    elif isinstance(groups_series.dtype, pd.CategoricalDtype):
        ordered_groups = [c for c in groups_series.cat.categories if c in set(groups_series.dropna())]
    else:
        ordered_groups = sorted(groups_series.dropna().unique().tolist())

    if not ordered_groups:
        raise ValueError(f"No matching groups found in adata.obs['{groupby}'].")

    mask = groups_series.isin(ordered_groups).to_numpy()
    sub = adata[mask, valid_vars]
    X = sub.layers[layer] if (layer is not None and layer in sub.layers) else sub.X
    X_dense = _to_dense(X).astype(float)

    df_cells = pd.DataFrame(X_dense, columns=valid_vars)
    df_cells["_group"] = groups_series.iloc[mask].astype(str).to_numpy()
    mat = df_cells.groupby("_group", observed=True).mean().reindex(ordered_groups).T

    if standard_scale == "var":
        row_min = mat.min(axis=1)
        row_rng = (mat.max(axis=1) - row_min).replace(0, 1.0)
        mat = mat.sub(row_min, axis=0).div(row_rng, axis=0)
    elif standard_scale == "group":
        col_min = mat.min(axis=0)
        col_rng = (mat.max(axis=0) - col_min).replace(0, 1.0)
        mat = mat.sub(col_min, axis=1).div(col_rng, axis=1)

    return mat


def _draw_matrix_panel(
    ax: plt.Axes,
    mat_df: pd.DataFrame,
    cmap: str,
    title: str,
    show_yticklabels: bool = True,
    ytick_right: bool = False,
) -> mpl.cm.ScalarMappable:
    """Render a clean matrix heatmap panel and return its ScalarMappable for colorbar creation."""
    vals = mat_df.to_numpy(dtype=float)
    vmin = float(np.nanmin(vals)) if vals.size else 0.0
    vmax = float(np.nanmax(vals)) if vals.size else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    im = ax.imshow(vals, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    n_rows, n_cols = vals.shape

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(mat_df.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(n_rows))
    if show_yticklabels:
        ax.set_yticklabels(mat_df.index, fontsize=8, fontstyle="italic")
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

    if ytick_right:
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")

    # Subtle cell gridlines for publication finish
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False, right=False)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)

    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#444444")

    return im


@d.dedent
def intracciplot(
    gdata: GRNMuData,
    adata_cci: AnnData,
    cci_df: pd.DataFrame,
    ligands: list[str] | None = None,
    receptors: list[str] | None = None,
    tfs: list[str] | None = None,
    sender_celltypes: list[str] | None = None,
    receiver_celltypes: list[str] | None = None,
    groupby: str = "celltype",
    sender_group_map: dict[str, list[str]] | None = None,
    sender_group_colors: dict[str, str] | list[str] | None = None,
    rna_modal: str = "RNA",
    grn_modal: str = "GRN",
    rna_layer: str | None = "log1p_norm",
    cci_layer: str | None = None,
    score_key: str = "network_score",
    score_col: str = "degree_centrality",
    ligand_col: str = "ligand",
    receptor_col: str = "receptor",
    tf_col: str = "TF",
    source_col: str = "source",
    target_col: str = "target",
    lr_score_col: str = "lr_probs",
    rtf_score_col: str = "covariance",
    top_n_ligands: int = 12,
    top_n_receptors: int = 10,
    top_n_tfs: int = 10,
    standard_scale: Literal["var", "group"] | None = None,
    show_ligand_counts: bool = True,
    show_tf_expr: bool = True,
    show_tf_activity: bool = True,
    show_centrality: bool = True,
    ligand_cmap: str = "Reds",
    receptor_cmap: str = "Reds",
    tf_expr_cmap: str = "Reds",
    tf_act_cmap: str = "Oranges",
    lr_color: str = "#B22222",
    rtf_color: str = "#C95902",
    lollipop_color: str = "#D97F2B",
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
    Publication-grade composite visualization of intercellular ligand-receptor to intracellular TF cascades.

    Combines up to six aligned panels:
    1. Sender ligand interaction count barplot (optional, stacked by ``sender_group_map``).
    2. Sender ligand expression matrixplot.
    3. Receiver receptor expression matrixplot.
    4. Receiver TF expression matrixplot (optional).
    5. Receiver TF regulatory activity matrixplot (optional).
    6. TF network centrality lollipop plot (optional).

    Curved cross-panel arcs connect Ligand -> Receptor (scaled by ``lr_score_col``)
    and Receptor -> TF (scaled by ``rtf_score_col``).
    """
    required_cols = {ligand_col, receptor_col, tf_col}
    if not required_cols.issubset(cci_df.columns):
        missing = required_cols - set(cci_df.columns)
        raise ValueError(f"`cci_df` is missing required columns: {sorted(missing)}")

    df = cci_df.copy()
    if sender_celltypes is not None and source_col in df.columns:
        df = df[df[source_col].isin(sender_celltypes)]
    if receiver_celltypes is not None and target_col in df.columns:
        df = df[df[target_col].isin(receiver_celltypes)]

    if ligands is not None:
        df = df[df[ligand_col].isin(ligands)]
    if receptors is not None:
        df = df[df[receptor_col].isin(receptors)]
    if tfs is not None:
        df = df[df[tf_col].isin(tfs)]

    if df.empty:
        raise ValueError("No interactions remain in `cci_df` after filtering.")

    adata_rna = _get_data_modal(gdata, rna_modal)
    adata_grn = _get_data_modal(gdata, grn_modal) if show_tf_activity or show_centrality else None

    # Resolve ordered feature lists
    if ligands is None:
        ligand_counts_total = df[ligand_col].value_counts()
        ligands = [g for g in ligand_counts_total.index if g in adata_cci.var_names][:top_n_ligands]
    else:
        ligands = [g for g in ligands if g in adata_cci.var_names]

    if receptors is None:
        rec_counts = df[receptor_col].value_counts()
        receptors = [g for g in rec_counts.index if g in adata_cci.var_names][:top_n_receptors]
    else:
        receptors = [g for g in receptors if g in adata_cci.var_names]

    if tfs is None:
        candidate_tfs = [g for g in df[tf_col].value_counts().index if g in adata_rna.var_names]
        tfs = candidate_tfs[:top_n_tfs]
    else:
        tfs = [g for g in tfs if g in adata_rna.var_names]

    if not ligands or not receptors or not tfs:
        raise ValueError("Ligands, receptors, and TFs must all have at least one valid gene in the data.")

    # Rank TFs by centrality if available
    tf_scores_series: pd.Series | None = None
    if adata_grn is not None and score_key in adata_grn.varm:
        score_df = adata_grn.varm[score_key]
        if score_col in score_df.columns:
            avail_tfs = [t for t in tfs if t in score_df.index]
            if avail_tfs:
                tf_scores_series = score_df.loc[avail_tfs, score_col].sort_values(ascending=False)
                tfs = tf_scores_series.index.tolist() + [t for t in tfs if t not in avail_tfs]

    # Build ligand count table for Panel 0
    if sender_group_map and source_col in df.columns:
        count_cols = {}
        for grp_name, grp_cts in sender_group_map.items():
            sub_l = df[df[source_col].isin(grp_cts)][ligand_col].value_counts()
            count_cols[grp_name] = sub_l
        counts_df = pd.DataFrame(count_cols).reindex(ligands).fillna(0.0)
    else:
        counts_df = pd.DataFrame({"Total": df[ligand_col].value_counts()}).reindex(ligands).fillna(0.0)

    counts_df["_total"] = counts_df.sum(axis=1)
    counts_df = counts_df.sort_values("_total", ascending=False).drop(columns=["_total"])
    ligands = counts_df.index.tolist()

    # Aggregate LR and RTF edge weights
    lr_agg = (
        df.groupby([ligand_col, receptor_col], observed=True)[lr_score_col].sum().reset_index()
        if lr_score_col in df.columns
        else df[[ligand_col, receptor_col]].drop_duplicates().assign(**{lr_score_col: 1.0})
    )
    rtf_agg = (
        df.groupby([receptor_col, tf_col], observed=True)[rtf_score_col].mean().reset_index()
        if rtf_score_col in df.columns
        else df[[receptor_col, tf_col]].drop_duplicates().assign(**{rtf_score_col: 1.0})
    )

    lr_agg["_lw"] = _scale_values(lr_agg[lr_score_col].to_numpy(), 0.9, 2.8)
    lr_agg["_alpha"] = _scale_values(lr_agg[lr_score_col].to_numpy(), 0.35, 0.95)
    rtf_agg["_lw"] = _scale_values(rtf_agg[rtf_score_col].to_numpy(), 0.9, 2.8)
    rtf_agg["_alpha"] = _scale_values(rtf_agg[rtf_score_col].to_numpy(), 0.35, 0.95)

    # Build expression/activity matrices
    mat_lig = _group_mean_matrix(
        adata_cci, ligands, groupby, sender_celltypes, layer=cci_layer, standard_scale=standard_scale
    )
    mat_rec = _group_mean_matrix(
        adata_cci, receptors, groupby, receiver_celltypes, layer=cci_layer, standard_scale=standard_scale
    )

    has_tf_expr = bool(show_tf_expr)
    has_tf_act = bool(show_tf_activity and adata_grn is not None and any(t in adata_grn.var_names for t in tfs))
    has_centrality = bool(show_centrality and tf_scores_series is not None)

    panel_specs: list[tuple[str, float]] = []
    if show_ligand_counts:
        panel_specs.append(("ligand_counts", 1.25))
    panel_specs.append(("ligands", max(1.2, 0.32 * mat_lig.shape[1] + 0.6)))
    panel_specs.append(("receptors", max(1.1, 0.32 * mat_rec.shape[1] + 0.6)))
    if has_tf_expr:
        mat_tf_expr = _group_mean_matrix(
            adata_rna, tfs, groupby, receiver_celltypes, layer=rna_layer, standard_scale=standard_scale
        )
        panel_specs.append(("tf_expr", max(1.1, 0.32 * mat_tf_expr.shape[1] + 0.6)))
    if has_tf_act:
        tfs_act = [t for t in tfs if t in adata_grn.var_names]
        fallback_grp = adata_rna.obs[groupby] if groupby in adata_rna.obs else None
        mat_tf_act = _group_mean_matrix(
            adata_grn,
            tfs_act,
            groupby,
            receiver_celltypes,
            layer=None,
            standard_scale=standard_scale,
            fallback_obs=fallback_grp,
        )
        panel_specs.append(("tf_act", max(1.1, 0.32 * mat_tf_act.shape[1] + 0.6)))
    if has_centrality:
        panel_specs.append(("centrality", 1.1))

    if figsize is None:
        max_rows = max(len(ligands), len(receptors), len(tfs))
        figsize = (sum(w for _, w in panel_specs) * 1.9 + 1.5, max(4.8, 0.36 * max_rows + 2.2))

    rc_params = _setup_rc_params(context, default_context, font_scale, theme)
    with mpl.rc_context(rc_params):
        fig = plt.figure(figsize=figsize, dpi=dpi)
        gs = gridspec.GridSpec(
            2,
            len(panel_specs),
            figure=fig,
            width_ratios=[w for _, w in panel_specs],
            height_ratios=[14, 0.9],
            wspace=0.58,
            hspace=0.48,
        )

        axes_dict: dict[str, plt.Axes] = {}
        cbar_specs: list[tuple[int, mpl.cm.ScalarMappable, str]] = []

        for col_idx, (name, _) in enumerate(panel_specs):
            ax = fig.add_subplot(gs[0, col_idx])
            axes_dict[name] = ax

            if name == "ligand_counts":
                y_pos = np.arange(len(counts_df))
                left_acc = np.zeros(len(counts_df), dtype=float)
                grp_names = list(counts_df.columns)
                for g_i, g_name in enumerate(grp_names):
                    if isinstance(sender_group_colors, dict) and g_name in sender_group_colors:
                        c = sender_group_colors[g_name]
                    elif isinstance(sender_group_colors, list) and g_i < len(sender_group_colors):
                        c = sender_group_colors[g_i]
                    else:
                        c = default_20[g_i % len(default_20)]
                    vals = counts_df[g_name].to_numpy(dtype=float)
                    ax.barh(y_pos, vals, left=left_acc, color=c, edgecolor="white", linewidth=0.5, label=g_name)
                    left_acc += vals
                ax.set_yticks(y_pos)
                ax.set_yticklabels(counts_df.index, fontsize=8, fontstyle="italic")
                ax.invert_yaxis()
                ax.invert_xaxis()
                ax.set_xlabel("Count", fontsize=9)
                ax.set_title("Ligand Count", fontsize=10, fontweight="bold", pad=8)
                ax.margins(y=0.05)
                if len(grp_names) > 1:
                    ax.legend(loc="lower left", fontsize=8, frameon=False)
                sns.despine(ax=ax, top=True, left=True)

            elif name == "ligands":
                im = _draw_matrix_panel(ax, mat_lig, ligand_cmap, "Ligands", show_yticklabels=not show_ligand_counts)
                cbar_specs.append((col_idx, im, "Ligand Expr."))

            elif name == "receptors":
                im = _draw_matrix_panel(ax, mat_rec, receptor_cmap, "Receptors", show_yticklabels=True)
                cbar_specs.append((col_idx, im, "Receptor Expr."))

            elif name == "tf_expr":
                im = _draw_matrix_panel(
                    ax, mat_tf_expr, tf_expr_cmap, "TF Expression", show_yticklabels=True, ytick_right=True
                )
                cbar_specs.append((col_idx, im, "TF Expr."))

            elif name == "tf_act":
                im = _draw_matrix_panel(
                    ax, mat_tf_act, tf_act_cmap, "TF Activity", show_yticklabels=not has_tf_expr, ytick_right=True
                )
                cbar_specs.append((col_idx, im, "TF Activity"))

            elif name == "centrality":
                ordered_tfs = [t for t in tfs if t in tf_scores_series.index]
                y_pos = np.arange(len(ordered_tfs))
                sc_vals = tf_scores_series.loc[ordered_tfs].to_numpy(dtype=float)
                ax.hlines(y=y_pos, xmin=0.0, xmax=sc_vals, color="#888888", linewidth=2.2)
                ax.scatter(sc_vals, y_pos, color=lollipop_color, edgecolor="white", linewidth=0.6, s=65, zorder=3)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(ordered_tfs if not (has_tf_expr or has_tf_act) else [], fontsize=8)
                ax.invert_yaxis()
                xmax = float(np.max(sc_vals)) if sc_vals.size else 1.0
                ax.set_xlim(0.0, xmax * 1.15 if xmax > 0 else 1.0)
                ax.set_xlabel(score_col.replace("_", " ").title(), fontsize=9)
                ax.set_title("TF Centrality", fontsize=10, fontweight="bold", pad=8)
                sns.despine(ax=ax, offset=4, trim=True)

        # Draw bottom colorbars in dedicated GridSpec cells
        used_bottom_cols = set()
        for col_idx, im, label in cbar_specs:
            cax = fig.add_subplot(gs[1, col_idx])
            used_bottom_cols.add(col_idx)
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.ax.tick_params(labelsize=7)
            cb.set_label(label, fontsize=8)

        # Cross-panel ConnectionPatch arcs: Ligand -> Receptor
        ax_lig = axes_dict["ligands"]
        ax_rec = axes_dict["receptors"]
        lig_idx_map = {g: i for i, g in enumerate(mat_lig.index)}
        rec_idx_map = {g: i for i, g in enumerate(mat_rec.index)}
        x_lig_right = mat_lig.shape[1] - 0.5
        x_rec_left = -0.5

        for _, row in lr_agg.iterrows():
            l_name, r_name = row[ligand_col], row[receptor_col]
            if l_name in lig_idx_map and r_name in rec_idx_map:
                con = ConnectionPatch(
                    xyA=(x_lig_right, lig_idx_map[l_name]),
                    xyB=(x_rec_left, rec_idx_map[r_name]),
                    coordsA="data",
                    coordsB="data",
                    axesA=ax_lig,
                    axesB=ax_rec,
                    arrowstyle="-|>",
                    mutation_scale=9,
                    linewidth=float(row["_lw"]),
                    color=lr_color,
                    alpha=float(row["_alpha"]),
                    connectionstyle="arc3,rad=0.12",
                    zorder=10,
                )
                fig.add_artist(con)

        # Cross-panel ConnectionPatch arcs: Receptor -> TF
        tf_target_ax_name = "tf_expr" if has_tf_expr else ("tf_act" if has_tf_act else None)
        if tf_target_ax_name is not None:
            ax_tf_target = axes_dict[tf_target_ax_name]
            tf_mat = mat_tf_expr if tf_target_ax_name == "tf_expr" else mat_tf_act
            tf_idx_map = {g: i for i, g in enumerate(tf_mat.index)}
            x_rec_right = mat_rec.shape[1] - 0.5
            x_tf_left = -0.5

            for _, row in rtf_agg.iterrows():
                r_name, tf_name = row[receptor_col], row[tf_col]
                if r_name in rec_idx_map and tf_name in tf_idx_map:
                    con = ConnectionPatch(
                        xyA=(x_rec_right, rec_idx_map[r_name]),
                        xyB=(x_tf_left, tf_idx_map[tf_name]),
                        coordsA="data",
                        coordsB="data",
                        axesA=ax_rec,
                        axesB=ax_tf_target,
                        arrowstyle="-|>",
                        mutation_scale=9,
                        linewidth=float(row["_lw"]),
                        color=rtf_color,
                        alpha=float(row["_alpha"]),
                        connectionstyle="arc3,rad=0.12",
                        zorder=10,
                    )
                    fig.add_artist(con)

        # Place connection-type legend in an unused bottom cell
        free_cols = [c for c in range(len(panel_specs)) if c not in used_bottom_cols]
        leg_handles = [
            Line2D([0], [0], color=lr_color, lw=2.2, label="Ligand → Receptor"),
            Line2D([0], [0], color=rtf_color, lw=2.2, label="Receptor → TF"),
        ]
        if free_cols:
            lax = fig.add_subplot(gs[1, free_cols[0]])
            lax.axis("off")
            lax.legend(
                handles=leg_handles, loc="center", fontsize=8, frameon=False, title="Interactions", title_fontsize=8
            )
        else:
            fig.legend(handles=leg_handles, loc="lower center", ncol=2, fontsize=8, frameon=False)

        savefig_or_show("intracciplot", dpi=dpi, save=save, show=show)
        if show is False:
            return fig, axes_dict
