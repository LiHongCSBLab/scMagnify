from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from rich.console import Console
from rich.table import Table

from scmagnify import settings
from scmagnify.utils import _get_data_modal, _str_to_list

if TYPE_CHECKING:
    from typing import Literal

    from anndata import AnnData
    from mudata import MuData

__all__ = ["build_chrom_constraint", "import_chrom_constraint", "chromatin_constraint"]


def _build_gene_tf_edges(
    filtered_motif_score: pd.DataFrame,
    filtered_gene_peak_corrs: pd.DataFrame,
) -> pd.DataFrame:
    """Build binary (TF, Target, Score) edges via sparse peak-to-TF and gene-to-peak multiplication."""
    if filtered_motif_score.empty or filtered_gene_peak_corrs.empty:
        return pd.DataFrame(columns=["TF", "Target", "Score"])

    # Deduplicate motif -> TF list mapping without mutating the input DataFrame
    motif_to_tfs: dict[str, list[str]] = {}
    for motif_id, raw_factors in zip(
        filtered_motif_score["motif_id"],
        filtered_motif_score["motif2factors"],
        strict=False,
    ):
        if motif_id not in motif_to_tfs:
            factors = _str_to_list(raw_factors) if isinstance(raw_factors, str) else list(raw_factors)
            motif_to_tfs[motif_id] = [str(tf).upper() for tf in factors if str(tf)]

    # Build sparse peak x TF binary matrix
    peak_cats = pd.Index(filtered_motif_score["seqname"].unique())
    peak_to_idx = {p: i for i, p in enumerate(peak_cats)}

    tf_to_idx: dict[str, int] = {}
    tf_names: list[str] = []
    peak_rows: list[int] = []
    tf_cols: list[int] = []

    for seqname, motif_id in zip(
        filtered_motif_score["seqname"],
        filtered_motif_score["motif_id"],
        strict=False,
    ):
        p_idx = peak_to_idx[seqname]
        for tf in motif_to_tfs.get(motif_id, ()):
            t_idx = tf_to_idx.get(tf)
            if t_idx is None:
                t_idx = len(tf_names)
                tf_to_idx[tf] = t_idx
                tf_names.append(tf)
            peak_rows.append(p_idx)
            tf_cols.append(t_idx)

    if not peak_rows:
        return pd.DataFrame(columns=["TF", "Target", "Score"])

    peak_tf = sp.csr_matrix(
        (np.ones(len(peak_rows), dtype=np.int8), (peak_rows, tf_cols)),
        shape=(len(peak_cats), len(tf_names)),
    )
    peak_tf.data[:] = 1

    # Subset strictly to (gene, peak) so numeric columns (e.g. cor, pval) never leak as TFs
    gp = filtered_gene_peak_corrs[["gene", "peak"]].dropna()
    gp = gp[gp["peak"].isin(peak_to_idx)]
    if gp.empty:
        return pd.DataFrame(columns=["TF", "Target", "Score"])

    gene_cats = pd.Index(gp["gene"].unique())
    gene_to_idx = {g: i for i, g in enumerate(gene_cats)}
    g_rows = gp["gene"].map(gene_to_idx).to_numpy()
    p_cols = gp["peak"].map(peak_to_idx).to_numpy()

    gene_peak = sp.csr_matrix(
        (np.ones(len(g_rows), dtype=np.int8), (g_rows, p_cols)),
        shape=(len(gene_cats), len(peak_cats)),
    )
    gene_tf = (gene_peak @ peak_tf).tocoo()
    if gene_tf.nnz == 0:
        return pd.DataFrame(columns=["TF", "Target", "Score"])

    tf_arr = np.asarray(tf_names)
    gene_arr = gene_cats.to_numpy()
    return pd.DataFrame(
        {
            "TF": tf_arr[gene_tf.col],
            "Target": gene_arr[gene_tf.row],
            "Score": np.ones(gene_tf.nnz, dtype=np.int8),
        }
    )


def _edges_to_binary_matrix(
    edges_df: pd.DataFrame,
    regulators: pd.Index,
    targets: pd.Index,
) -> np.ndarray:
    """Scatter binary edges into a dense (n_reg, n_target) float64 array."""
    mat = np.zeros((len(regulators), len(targets)), dtype=float)
    if edges_df.empty:
        return mat
    reg_idx = regulators.get_indexer(edges_df["TF"])
    tgt_idx = targets.get_indexer(edges_df["Target"])
    valid = (reg_idx >= 0) & (tgt_idx >= 0)
    mat[reg_idx[valid], tgt_idx[valid]] = 1.0
    return mat


def build_chrom_constraint(filtered_motif_score, filtered_gene_peak_corrs):
    return _build_gene_tf_edges(filtered_motif_score, filtered_gene_peak_corrs)


def import_chrom_constraint(
    basal_grn: pd.DataFrame,
    adata: AnnData,
    gene_selected: pd.Index = None,
    layer: str = "counts",
) -> tuple[AnnData, pd.DataFrame]:
    # Check if the basal_grn is a DataFrame
    if not isinstance(basal_grn, pd.DataFrame):
        raise TypeError("basal_grn must be a pandas DataFrame.")

    # Check the basal_grn columns
    if not {"TF", "Target"}.issubset(basal_grn.columns):
        raise ValueError("basal_grn must contain 'TF' and 'Target' columns.")

    if basal_grn.shape[1] == 3:
        basal_grn.columns = ["TF", "Target", "Score"]
    else:
        basal_grn.columns = ["TF", "Target"]
        basal_grn["Score"] = 1

    all_genes = pd.concat([basal_grn["TF"], basal_grn["Target"]]).unique()
    if gene_selected is None:
        gene_selected = adata.var_names
    elif not isinstance(gene_selected, pd.DataFrame):
        gene_selected = pd.Index(gene_selected)
    gene_selected = gene_selected.intersection(all_genes)

    # Check if the layer is in adata
    if layer not in adata.layers.keys():
        raise ValueError(f"{layer} not found in adata.layers.")

    adata.X = adata.layers[layer].copy()
    adata_fil = adata[:, adata.var_names.intersection(gene_selected)]

    sc.pp.normalize_total(adata_fil, target_sum=1e4)
    sc.pp.log1p(adata_fil)
    sc.pp.neighbors(adata_fil)

    regs = adata_fil[:, adata_fil.var["is_reg"]].var_names.intersection(basal_grn["TF"].unique())
    Target = adata_fil[:, adata_fil.var["is_target"]].var_names.intersection(basal_grn["Target"].unique())

    print(len(regs), len(Target))

    adata_fil.var["is_reg"] = False
    adata_fil.var["is_target"] = False
    adata_fil.var.loc[regs, "is_reg"] = True
    adata_fil.var.loc[Target, "is_target"] = True

    basal_grn_filtered = basal_grn.loc[basal_grn["TF"].isin(regs) & basal_grn["Target"].isin(Target), :].reset_index(
        drop=True
    )

    basal_grn_filtered["Score"] = 1

    print(
        "Statistics: \n",
        f"n_cells: {adata.n_obs} \n",
        f"n_genes: {adata.n_vars} \n",
        f"n_regulators_in_basal_GRN: {len(set(basal_grn.TF))} \n",
        f"n_targets_in_basal_GRN: {len(set(basal_grn.Target))} \n",
        f"n_regulators_in_both: {adata_fil.var['is_reg'].sum()} \n",
        f"n_targets_in_both: {adata_fil.var['is_target'].sum()} \n",
    )

    reg_names = adata_fil[:, adata_fil.var["is_reg"]].var_names
    tgt_names = adata_fil[:, adata_fil.var["is_target"]].var_names
    basal_grn = _edges_to_binary_matrix(basal_grn_filtered, reg_names, tgt_names)

    return adata_fil, basal_grn


def chromatin_constraint(
    data: AnnData | MuData,
    modal: Literal["ATAC", "RNA"] = "RNA",
    layer: str = "counts",
    gene_selected: pd.Index = None,
    tf_list: list[str] | None = None,
) -> tuple[AnnData, pd.DataFrame]:
    """
    Build chromatin constraints and import them into the analysis.

    Parameters
    ----------
    data : AnnData | MuData
        Annotated data matrix with gene expression values.
    modal : str, optional, default: "RNA"
        The modality of the data. It can be either "RNA" or "ATAC".
    layer : str, optional, default: "counts"
        The layer of the data matrix to be used for analysis.

    Returns
    -------
    adata_fil : AnnData
        Filtered and normalized annotated data matrix.
    basal_grn : pd.DataFrame
        Basal gene regulatory network (GRN) matrix.
    """
    # ----------------------------------
    # Step 1: Build chromatin constraint
    # ----------------------------------

    filtered_motif_score = data.uns["motif_scan"]["motif_score"]
    filtered_peak_gene_corrs = data.uns["peak_gene_corrs"]["filtered_corrs"]
    basal_grn = _build_gene_tf_edges(filtered_motif_score, filtered_peak_gene_corrs)

    # -----------------------------------------------------
    # Step 2: Import chromatin constraint into the model
    # -----------------------------------------------------
    # Load data and filter genes
    adata = _get_data_modal(data, modal)
    all_genes = pd.concat([basal_grn["TF"], basal_grn["Target"]]).unique()
    gene_selected = adata.var_names if gene_selected is None else pd.Index(gene_selected)
    gene_selected = gene_selected.intersection(all_genes)

    # Validate layer in adata
    if layer not in adata.layers.keys():
        raise ValueError(f"{layer} not found in adata.layers.")

    # Filter and normalize adata
    adata.X = adata.layers[layer].copy()
    adata_fil = adata[:, gene_selected]
    sc.pp.normalize_total(adata_fil, target_sum=1e4)
    sc.pp.log1p(adata_fil)
    sc.pp.neighbors(adata_fil)

    # Load TF list if not provided
    if tf_list is None:
        tf_list = pd.read_csv(settings.tf_file, header=None)[0].values

    # Identify regulators and targets
    regulators = adata_fil.var_names[adata_fil.var_names.isin(tf_list)].intersection(basal_grn["TF"].unique())
    targets = adata_fil.var_names.intersection(basal_grn["Target"].unique())

    # Update regulator and target annotations
    adata_fil.var["is_reg"] = adata_fil.var_names.isin(regulators)
    adata_fil.var["is_target"] = adata_fil.var_names.isin(targets)

    # Filter basal GRN based on regulators and targets
    basal_grn_filtered = basal_grn.loc[
        basal_grn["TF"].isin(regulators) & basal_grn["Target"].isin(targets), :
    ].reset_index(drop=True)
    basal_grn_filtered["Score"] = 1

    # Create a rich table
    table = Table(title="Chromatin Constraint Statistic", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan", justify="left")
    table.add_column("Value", style="green", justify="right")

    # Add rows to the table
    table.add_row("n_cells", str(adata.n_obs))
    table.add_row("n_genes", str(adata.n_vars))
    table.add_row("n_regulators_in_basal_GRN", str(len(set(basal_grn.TF))))
    table.add_row("n_targets_in_basal_GRN", str(len(set(basal_grn.Target))))
    table.add_row("n_regulators_in_both", str(adata_fil.var["is_reg"].sum()))
    table.add_row("n_targets_in_both", str(adata_fil.var["is_target"].sum()))

    # Print the table
    console = Console()
    console.print(table)

    # Create a matrix for the chromatin constraint
    reg_names = adata_fil[:, adata_fil.var["is_reg"]].var_names
    tgt_names = adata_fil[:, adata_fil.var["is_target"]].var_names
    chrom_constraint = _edges_to_binary_matrix(basal_grn_filtered, reg_names, tgt_names)

    return adata_fil, chrom_constraint
