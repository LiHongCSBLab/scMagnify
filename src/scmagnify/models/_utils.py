from __future__ import annotations

from typing import TYPE_CHECKING

import cellrank as cr
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
from rich.console import Console
from rich.table import Table

from scmagnify import logging as logg
from scmagnify.settings import settings
from scmagnify.tools._basal_grn import _build_gene_tf_edges, _edges_to_binary_matrix
from scmagnify.utils import _get_data_modal, _to_dense, d

if TYPE_CHECKING:
    from typing import Literal

    from anndata import AnnData
    from mudata import MuData

__all__ = [
    "normalize_data",
    "partial_ordering",
    "chromatin_constraint",
    "import_basalGRN",
    "get_edgedf",
    "to_tensor",
    "to_nx",
]


def normalize_data(X: torch.FloatTensor) -> torch.FloatTensor:
    """
    Normalizes the data to have 0 mean and 1 standard deviation (SD).

    Parameters
    ----------
    X
        Data matrix to be normalized.

    Returns
    -------
    torch.FloatTensor
        Normalized data matrix.
    """
    X = torch.FloatTensor(X)
    X = torch.clip(X, -5, 5)

    std = X.std(0)
    std[std == 0] = 1

    X = torch.FloatTensor(X - X.mean(0)) / std

    return X


@d.dedent
def partial_ordering(
    adata: AnnData, dyn: Literal["velocity", "pseudotime"] = "velocity", lag: int = 5
) -> torch.FloatTensor:
    """
    Computes the partial ordering of cells using diffusion operators from RNA velocity or pseudotime kernels.

    Parameters
    ----------
    %(adata)s
    dyn
        Dynamics used to orient and/or weight edges in the DAG of cells. Default is 'velocity'.
    lag
        Number of diffusion lags to use when computing partial ordering of cells. Default is 5.

    Returns
    -------
    torch.FloatTensor
        Diffusion operator tensor aggregating lagged transitions.
    """
    logg.info("Normalizing data: 0 mean, 1 SD")
    X_orig = _to_dense(adata.X).copy()
    std = X_orig.std(0)
    std[std == 0] = 1

    X = torch.FloatTensor(X_orig - X_orig.mean(0)) / std
    X = torch.clip(X, -5, 5)
    X = X.float()

    logg.info("Constructing DAG...")

    sc.pp.scale(adata)
    sc.tl.pca(adata)
    adata.obsm["X_rep"] = adata.obsm["X_pca"]

    if dyn == "velocity":
        vk = cr.kernels.VelocityKernel(adata).compute_transition_matrix(show_progress_bar=False)
        A = vk.transition_matrix
    else:
        pk = cr.kernels.PseudotimeKernel(adata, time_key=dyn).compute_transition_matrix(show_progress_bar=False)
        A = pk.transition_matrix

    A = sp.csr_matrix(A, dtype=np.float32)
    A_T = A.T.tocsr()
    mask_drop = (A > 0).multiply(A_T > 0).multiply(A < A_T)
    A = A - A.multiply(mask_drop)
    A.eliminate_zeros()

    logg.info("Constructing S matrix...")
    col_sum = np.asarray(A.sum(axis=0)).ravel()
    col_sum[col_sum == 0] = 1.0
    S = (A @ sp.diags(1.0 / col_sum, format="csr")).T.tocsr()

    logg.info("Calculating diffusion lags...")

    X_np = X.numpy()
    ax = []
    cur = S.copy()

    for _ in range(lag):
        ax.append(torch.from_numpy(np.asarray(cur @ X_np, dtype=np.float32)))
        cur = (S @ cur).tocsr()
        cur.setdiag(0)
        cur.eliminate_zeros()

    AX = torch.stack(ax)

    return AX


@d.dedent
def chromatin_constraint(
    data: AnnData | MuData,
    modal: Literal["ATAC", "RNA"] = "RNA",
    layer: str = "counts",
    gene_selected: pd.Index = None,
    tf_list: list[str] | None = None,
    save: bool = True,
    verbose: bool = True,
) -> tuple[AnnData, pd.DataFrame]:
    """
    Build chromatin constraints and import them into the analysis.

    Parameters
    ----------
    %(data)s
    %(modal)s
    %(layer)s
    gene_selected
        Genes to include; defaults to intersection with basal GRN genes.
    tf_list
        List of TFs. If None, uses the default TF list from settings.
    save
        Whether to save filtered basal GRN into adata.uns.
    verbose
        Whether to print summary statistics.

    Returns
    -------
    - adata_fil : AnnData
        Filtered and normalized annotated data matrix.
    - basal_grn : pd.DataFrame
        Basal gene regulatory network (GRN) matrix.
    """
    # ----------------------------------
    # Step 1: Build chromatin constraint
    # ----------------------------------
    filtered_motif_score = data.uns["motif_scan"]["motif_score"]
    filtered_peak_gene_corrs = data.uns["peak_gene_corrs"]["filtered_corrs"]
    basal_grn = _build_gene_tf_edges(filtered_motif_score, filtered_peak_gene_corrs)

    logg.debug(basal_grn.head())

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
    adata_fil = adata[:, gene_selected].copy()
    adata_fil.X = adata_fil.layers[layer].copy()
    adata_fil.uns.pop("log1p", None)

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
    adata_fil.var["is_target"] = True

    logg.debug(np.sum(adata_fil.var["is_reg"]))

    # Filter basal GRN based on regulators and targets
    basal_grn_filtered = basal_grn.loc[
        basal_grn["TF"].isin(regulators) & basal_grn["Target"].isin(targets), :
    ].reset_index(drop=True)
    basal_grn_filtered["score"] = 1

    if verbose:
        # Create a rich table
        table = Table(title="Chromatin Constraint Statistics", show_header=True, header_style="bold white")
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

    if save:
        # Save the filtered basal GRN to the AnnData object
        adata_fil.uns["basal_grn"] = basal_grn_filtered

    # Create a matrix for the chromatin constraint
    reg_names = adata_fil[:, adata_fil.var["is_reg"]].var_names
    tgt_names = adata_fil[:, adata_fil.var["is_target"]].var_names
    chrom_constraint = _edges_to_binary_matrix(basal_grn_filtered, reg_names, tgt_names)

    return adata_fil, chrom_constraint


@d.dedent
def import_basalGRN(
    basal_grn: pd.DataFrame, adata: AnnData, gene_selected: pd.Index = None, layer: str = "counts", verbose: bool = True
) -> tuple[AnnData, pd.DataFrame]:
    """
    Import a provided basal GRN and align it to the given AnnData.

    Parameters
    ----------
    basal_grn
        DataFrame with columns ['TF', 'Target'] (and optional 'Score').
    %(adata)s
    gene_selected
        Genes to include; if None, uses intersection with basal GRN genes.
    %(layer)s
    verbose
        Whether to print summary statistics.

    Returns
    -------
    adata_filtered : AnnData
        Filtered and normalized annotated data matrix.
    basal_grn : np.ndarray
        Binary prior network matrix aligned to (regulators x targets).
    """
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

    adata_filtered = adata[:, adata.var_names.intersection(gene_selected)].copy()
    adata_filtered.X = adata_filtered.layers[layer].copy()

    adata_filtered.uns.pop("log1p", None)
    sc.pp.normalize_total(adata_filtered, target_sum=1e4)
    sc.pp.log1p(adata_filtered)
    sc.pp.neighbors(adata_filtered)

    regs = adata_filtered.var_names.intersection(basal_grn["TF"].unique())
    Target = adata_filtered.var_names.intersection(basal_grn["Target"].unique())

    adata_filtered.var["is_reg"] = False
    adata_filtered.var["is_target"] = False
    adata_filtered.var.loc[regs, "is_reg"] = True
    adata_filtered.var.loc[Target, "is_target"] = True

    basal_grn_filtered = basal_grn.loc[basal_grn["TF"].isin(regs) & basal_grn["Target"].isin(Target), :].reset_index(
        drop=True
    )

    basal_grn_filtered["Score"] = 1

    if verbose:
        console = Console()
        table = Table(title="Basal GRN Statistics", show_header=True, header_style="bold white")
        table.add_column("Metric", style="cyan", justify="left")
        table.add_column("Value", style="green", justify="right")

        table.add_row("n_cells", str(adata.n_obs))
        table.add_row("n_genes", str(adata.n_vars))
        table.add_row("n_regulators_in_basal_GRN", str(len(set(basal_grn.TF))))
        table.add_row("n_targets_in_basal_GRN", str(len(set(basal_grn.Target))))
        table.add_row("n_regulators_in_both", str(adata_filtered.var["is_reg"].sum()))
        table.add_row("n_targets_in_both", str(adata_filtered.var["is_target"].sum()))

        console.print(table)

    reg_names = adata_filtered[:, adata_filtered.var["is_reg"]].var_names
    tgt_names = adata_filtered[:, adata_filtered.var["is_target"]].var_names
    basal_grn = _edges_to_binary_matrix(basal_grn_filtered, reg_names, tgt_names)

    return adata_filtered, basal_grn


def get_edgedf(
    ensemble_network_strength: np.ndarray,
    ensemble_network_activation: np.ndarray,
    multiscale_network: np.ndarray,
    norm_lags: np.ndarray,
    tf_names: list[str],
    tg_names: list[str],
) -> pd.DataFrame:
    """
    Convert matrices to an edges list DataFrame.

    Parameters
    ----------
    ensemble_network_strength
        Overall edge strength matrix.
    ensemble_network_activation
        Signed edge activation matrix.
    multiscale_network
        Signed coefficient tensor across lags.
    norm_lags
        Normalized lag matrix.
    tf_names
        List of regulator names.
    tg_names
        List of target names.

    Returns
    -------
    pd.DataFrame
        Edge list DataFrame with columns ['TF', 'Target', 'score', 'lag_n'].
    """
    mat_strength = np.asarray(ensemble_network_strength)
    mat_activation = np.asarray(ensemble_network_activation)
    mat_lag = np.asarray(multiscale_network)

    tf_names = np.asarray(tf_names)
    tg_names = np.asarray(tg_names)

    idx_reg, idx_target = np.nonzero(mat_strength)

    data_dict = {
        "TF": tf_names[idx_reg],
        "Target": tg_names[idx_target],
        "score": mat_strength[idx_reg, idx_target],
        "signed_score": mat_activation[idx_reg, idx_target],
    }

    for l in range(mat_lag.shape[0]):
        data_dict[f"lag_{l+1}"] = mat_lag[l, idx_reg, idx_target]

    data_dict["norm_lags"] = norm_lags[idx_reg, idx_target]

    edges = pd.DataFrame(data_dict).sort_values("score", ascending=False).reset_index(drop=True)

    return edges


def to_tensor(
    edges_df: pd.DataFrame, tf_names: list[str], tg_names: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert an edges list DataFrame back to the original matrices.

    Parameters
    ----------
    edges_df
        Edge list DataFrame with columns ['TF', 'Target', 'score', 'lag_n', 'norm_lags'].
    tf_names
        List of regulator names.
    tg_names
        List of target names.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        A tuple containing:
        - ensemble_network: Overall coefficient matrix.
        - multiscale_network: Signed coefficient matrix.
        - norm_lags: Normalized lag matrix.
    """
    # Get the number of regulators and targets
    num_regs = len(tf_names)
    num_targets = len(tg_names)

    # Initialize the matrices
    ensemble_network = np.zeros((num_regs, num_targets))
    norm_lags = np.zeros((num_regs, num_targets))

    # Determine the number of lag columns
    num_lags = len([col for col in edges_df.columns if col.startswith("lag_")])
    multiscale_network = np.zeros((num_lags, num_regs, num_targets))

    # Create a mapping from tf_names and tg_names to indices
    reg_index = {reg: idx for idx, reg in enumerate(tf_names)}
    target_index = {target: idx for idx, target in enumerate(tg_names)}

    # Populate the matrices using the edges_df
    for _, row in edges_df.iterrows():
        reg = row["TF"]
        target = row["Target"]
        score = row["score"]
        norm_lag = row["norm_lags"]

        reg_idx = reg_index[reg]
        target_idx = target_index[target]

        ensemble_network[reg_idx, target_idx] = score
        norm_lags[reg_idx, target_idx] = norm_lag

        for l in range(num_lags):
            lag_col = f"lag_{l+1}"
            multiscale_network[l, reg_idx, target_idx] = row[lag_col]

    return ensemble_network, multiscale_network


def to_nx(df: pd.DataFrame, attri: list[str] | None = None) -> nx.DiGraph:
    """
    Generate a directed graph (network) from a DataFrame.

    Parameters
    ----------
    df
        DataFrame containing edges information. The DataFrame should have at least
        three columns: 'TF' (regulator), 'Target', and one or more attribute columns.
    attri
        List of attribute names to include in the graph. If None, all attributes
        will be included. Default is None.

    Returns
    -------
    nx.DiGraph
        A directed graph (network) created from the DataFrame.

    Raises
    ------
    ValueError
        If the DataFrame has fewer than three columns.
    """
    # Validate the DataFrame
    if df.shape[1] < 3:
        raise ValueError("Invalid DataFrame: must have at least three columns.")

    # Copy the DataFrame to avoid modifying the original
    edges = df.copy()

    # Create a directed graph
    G = nx.DiGraph()

    for _, row in edges.iterrows():
        regulator = row["TF"]
        target = row["Target"]
        attributes = {key: row[key] for key in row.index if key not in ["TF", "Target"]}
        G.add_edge(regulator, target, **attributes)

    return G
