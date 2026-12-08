"""Unit tests for core scmagnify.tools functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scmagnify as scm


def test_lineage_mask_from_dict_anndata(small_adata):
    lineage_dict = {
        "LinA": ["Progenitor", "LineageA"],
        "LinB": ["Progenitor", "LineageB"],
    }
    res = scm.tl.lineage_mask_from_dict(
        small_adata.copy(),
        lineage_dict=lineage_dict,
        celltype_key="celltype",
        key_added="cell_state_masks",
        strict=True,
        save_tmp=False,
    )
    assert "cell_state_masks" in res.obsm
    masks = res.obsm["cell_state_masks"]
    assert list(masks.columns) == ["LinA", "LinB"]
    assert masks["LinA"].sum() == 28
    assert masks["LinB"].sum() == 27


def test_lineage_mask_from_dict_errors(small_adata):
    with pytest.raises(KeyError):
        scm.tl.lineage_mask_from_dict(small_adata, {"LinA": ["Progenitor"]}, celltype_key="missing")

    with pytest.raises(ValueError, match="non-empty"):
        scm.tl.lineage_mask_from_dict(small_adata, {})

    with pytest.raises(ValueError, match="unknown"):
        scm.tl.lineage_mask_from_dict(small_adata, {"LinA": ["UnknownType"]}, strict=True)


def test_get_network_score(small_gdata):
    out = scm.tl.get_network_score(small_gdata, modal="GRN", key_added="network_score", source_only=True)
    assert "network_score" in out["GRN"].varm
    score_df = out["GRN"].varm["network_score"]
    expected_cols = {
        "degree_centrality",
        "degree_centrality(in)",
        "degree_centrality(out)",
        "betweenness_centrality",
        "closeness_centrality",
        "pagerank",
        "n_targets",
    }
    assert expected_cols.issubset(score_df.columns)
    assert (score_df["n_targets"] == 8).all()


def test_regdecomp_tucker_and_extract_genes(small_gdata):
    rd = scm.tl.RegDecomp(small_gdata, net_key="network", tensor_mode="multiscale")
    assert rd.get_tensor.shape == (3, 4, 8)

    rd.tucker_decomposition(rank=(2, 2, 2), non_negative=True, regfactor_key="regfactors")
    assert "regfactors" in small_gdata.uns
    assert set(small_gdata.uns["regfactors"].keys()) == {"Lag", "TF", "TG"}
    assert small_gdata.uns["regfactors"]["Lag"].shape == (3, 2)

    top_tfs = scm.tl.extract_regfactor_genes(
        small_gdata,
        regfactor_key="regfactors",
        mode="TF",
        n_top=2,
        plot=False,
    )
    assert len(top_tfs) == 2
    for df in top_tfs.values():
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    pct_tgs = scm.tl.extract_regfactor_genes(
        small_gdata,
        regfactor_key="regfactors",
        mode="TG",
        percentile=50,
        plot=False,
    )
    assert len(pct_tgs) == 2


def test_regdecomp_invalid_inputs_raise(small_gdata):
    with pytest.raises(ValueError, match="not found"):
        scm.tl.RegDecomp(small_gdata, net_key="missing_net")

    with pytest.raises(ValueError, match="Invalid tensor_mode"):
        scm.tl.RegDecomp(small_gdata, net_key="network", tensor_mode="invalid")

    with pytest.raises(ValueError, match="not found"):
        scm.tl.extract_regfactor_genes(small_gdata, regfactor_key="missing_regfactors")


def test_test_association_f_test_and_bh_fdr():
    rng = np.random.default_rng(7)
    n_cells = 60
    t = np.linspace(0.0, 1.0, n_cells)
    g0 = np.sin(2.0 * np.pi * t) + 0.05 * rng.normal(size=n_cells)
    g1 = np.ones(n_cells)
    g2 = 0.05 * rng.normal(size=n_cells)
    X = np.column_stack([g0, g1, g2]).astype(np.float32)

    adata = AnnData(
        X=X,
        obs=pd.DataFrame({"palantir_pseudotime": t}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=["gene0", "gene1", "gene2"]),
    )

    out = scm.tl.test_association(adata, modal=None, layer=None, n_splines=5, n_jobs=1, recompute=True)
    res = out.varm["test_assoc_res"]
    assert res.loc["gene0", "p_val"] < 1e-4
    assert res.loc["gene1", "p_val"] == 1.0
    assert res.loc["gene0", "fdr"] < 1e-3
    assert np.isfinite(res["p_val"]).all()


def test_build_chrom_constraint_no_cor_pval_leak_and_no_mutation():
    motif_df = pd.DataFrame(
        {
            "seqname": ["chr1:1-100", "chr1:200-300"],
            "motif_id": ["M1", "M2"],
            "motif2factors": ["tf1, tf2", "TF3"],
        }
    )
    gp_df = pd.DataFrame(
        {
            "gene": ["TG0", "TG1"],
            "peak": ["chr1:1-100", "chr1:200-300"],
            "cor": [0.75, 0.82],
            "pval": [0.001, 0.002],
        }
    )

    edges = scm.tl.build_chrom_constraint(motif_df, gp_df)
    assert set(edges["TF"]) == {"TF1", "TF2", "TF3"}
    assert "COR" not in set(edges["TF"])
    assert "PVAL" not in set(edges["TF"])
    assert all(isinstance(v, str) for v in motif_df["motif2factors"])


def test_regdecomp_rename_regfactors_updates_varm(small_gdata):
    rd = scm.tl.RegDecomp(small_gdata, net_key="network", tensor_mode="multiscale")
    rd.tucker_decomposition(rank=2, non_negative=True, regfactor_key="regfactors")
    rd.compute_activity()
    rd.rename_regfactors({"RegFactor_1": "RF_B", "RegFactor_2": "RF_A"}, sort=True)

    assert list(small_gdata["RegFactor"].var_names) == ["RF_A", "RF_B"]
    assert list(small_gdata["RegFactor"].varm["TF_loadings"].index) == ["RF_A", "RF_B"]


def test_network_to_tensor_vectorized_modes(small_network_df):
    from scmagnify.tools._tensor_decomp import _network_to_tensor

    tfs = sorted(small_network_df["TF"].unique())
    tgs = sorted(small_network_df["Target"].unique())

    ms = _network_to_tensor(small_network_df, tf_names=tfs, tg_names=tgs, mode="multiscale")
    assert ms.shape == (3, len(tfs), len(tgs))
    row0 = small_network_df.iloc[0]
    i0, j0 = tfs.index(row0["TF"]), tgs.index(row0["Target"])
    assert ms[0, i0, j0] == pytest.approx(row0["lag_1"])
    assert ms[2, i0, j0] == pytest.approx(row0["lag_3"])

    ens = _network_to_tensor(small_network_df, tf_names=tfs, tg_names=tgs, mode="ensemble")
    assert ens.shape == (len(tfs), len(tgs))
    assert ens[i0, j0] == pytest.approx(row0["score"])


def test_rank_and_zscore_rows_matches_spearmanr_and_filter_empty():
    from scipy.stats import spearmanr

    from scmagnify.tools._peak_gene_corr import _filter_peak_gene_corrs, _rank_and_zscore_rows

    rng = np.random.default_rng(11)
    X = rng.normal(size=(4, 25)).astype(np.float32)
    X[3, :] = 2.0  # constant row should yield 0 correlation without NaN
    y = rng.normal(size=(1, 25)).astype(np.float32)

    rz_x = _rank_and_zscore_rows(X)
    rz_y = _rank_and_zscore_rows(y)[0]
    dots = rz_x @ rz_y
    for i in range(3):
        expected, _ = spearmanr(X[i], y[0])
        assert dots[i] == pytest.approx(expected, abs=1e-5)
    assert dots[3] == 0.0

    empty_filtered = _filter_peak_gene_corrs({"G0": 0, "G1": pd.DataFrame(columns=["cor", "pval"])})
    assert empty_filtered.empty
    assert list(empty_filtered.columns) == ["gene", "cor", "pval"]
