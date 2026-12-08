"""Smoke tests for scmagnify.plotting functions using non-interactive Agg backend."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scmagnify as scm


def test_barplot_smoke(small_gdata):
    scm.tl.get_network_score(small_gdata, modal="GRN", key_added="network_score", source_only=True)
    scm.pl.barplot(small_gdata, modal="GRN", key="network_score", n_top=3, ncols=2, show=False)
    plt.close("all")


def test_rankplot_smoke(small_gdata):
    scm.tl.get_network_score(small_gdata, modal="GRN", key_added="network_score", source_only=True)
    scm.pl.rankplot(small_gdata, modal="GRN", key="network_score", n_top=2, ncols=2, show=False)
    plt.close("all")


def test_distplot_smoke():
    rng = np.random.default_rng(0)
    data_dict = {
        "ScoreA": pd.Series(rng.normal(size=50)),
        "ScoreB": pd.Series(rng.uniform(0, 1, size=50)),
    }
    thresholds = {"ScoreA": 0.5, "ScoreB": 0.7}
    scm.pl.distplot(data_dict=data_dict, thresholds=thresholds, ncols=2, show=False)
    plt.close("all")


def test_intervals_to_coverage_exact():
    from scmagnify.plotting._genome_viewer import _intervals_to_coverage

    starts = np.array([95, 102, 108], dtype=np.int64)
    ends = np.array([104, 106, 115], dtype=np.int64)
    cov = _intervals_to_coverage(starts, ends, region_start=100, region_end=110)
    # 100..101 -> 1 (from [95,104))
    # 102..103 -> 2 (from [95,104) and [102,106))
    # 104..105 -> 1 (from [102,106))
    # 106..107 -> 0
    # 108..109 -> 1 (from [108,115))
    expected = np.array([1, 1, 2, 2, 1, 1, 0, 0, 1, 1], dtype=np.float64)
    np.testing.assert_array_equal(cov, expected)


def test_barplot_single_subplot_and_kwargs(small_gdata):
    scm.tl.get_network_score(small_gdata, modal="GRN", key_added="network_score", source_only=True)
    small_gdata["GRN"].varm["single_score"] = small_gdata["GRN"].varm["network_score"][["degree_centrality"]].copy()
    res = scm.pl.barplot(
        small_gdata,
        modal="GRN",
        key="single_score",
        n_top=3,
        bar_edgecolor="black",
        bar_linewidth=0.5,
        show=False,
    )
    assert res is not None
    fig, axes = res
    assert len(axes) == 1
    plt.close(fig)


def test_distplot_respects_save_and_show_false(tmp_path):
    rng = np.random.default_rng(1)
    data_dict = {"OnlyMetric": pd.Series(rng.normal(size=30))}
    out_file = tmp_path / "dist_test.png"
    res = scm.pl.distplot(data_dict=data_dict, thresholds={}, show=False)
    assert res is not None
    fig, axes = res
    plt.close(fig)

    scm.pl.distplot(data_dict=data_dict, thresholds={"OnlyMetric": 0.0}, save=str(out_file), show=False)
    assert out_file.exists()
    plt.close("all")


def test_dumbbellplot_namespace_and_selected_genes(small_gdata):
    assert "plt" not in dir(scm.pl)
    assert hasattr(scm.pl, "seqlogo")

    scm.tl.get_network_score(small_gdata, modal="GRN", key_added="network_score", source_only=True)
    res = scm.pl.dumbbellplot(
        small_gdata,
        modal="GRN",
        varm_key="network_score",
        col1="degree_centrality",
        col2="pagerank",
        selected_genes=["TF0", "TF1"],
        label_anchor="max",
        show=False,
    )
    assert res is not None
    plt.close("all")


def test_test_association_plot_empty_sig(small_adata):
    n_genes = small_adata.n_vars
    small_adata.varm["test_assoc_res"] = pd.DataFrame(
        {
            "p_val": np.ones(n_genes),
            "A": np.linspace(0.01, 0.2, n_genes),
            "fdr": np.ones(n_genes),
        },
        index=small_adata.var_names,
    )
    small_adata.var["significant_genes"] = False
    fig = scm.pl.test_association(small_adata, modal=None, layer="log1p_norm", tf_list=[], show=False)
    assert fig is not None
    plt.close(fig)


def test_genome_viewer_gene_lane_packing_and_seqlogo():
    import pyranges as pr

    from scmagnify.plotting._genome_viewer import GenomeViewer

    genes_pr = pr.from_dict(
        {
            "Chromosome": ["chr1", "chr1", "chr1"],
            "Start": [1000, 1200, 5000],
            "End": [2500, 2800, 6000],
            "Feature": ["exon", "exon", "exon"],
            "gene_name": ["GeneA", "GeneB", "GeneC"],
        }
    )
    fig, ax = plt.subplots()
    ax.set_xlim(0, 7000)
    GenomeViewer._plot_track_genes(None, genes_pr, ax)
    # GeneA and GeneB overlap horizontally so they should be packed into >= 2 lanes (ylim bottom < -1.5)
    assert ax.get_ylim()[0] < -1.5
    plt.close(fig)

    pfm_df = pd.DataFrame({"A": [0.7, 0.1], "C": [0.1, 0.7], "G": [0.1, 0.1], "T": [0.1, 0.1]})
    fig2, ax2 = plt.subplots()
    scm.pl.seqlogo(pfm_df, ax=ax2)
    assert len(ax2.patches) > 0
    plt.close(fig2)


def test_grn_visualizer_empty_continuous_mapping(small_gdata):
    vis = scm.pl.GRNVisualizer(small_gdata)
    mapping, vmin, vmax = vis._create_continuous_mapping([], "_TF", modal="RNA", layer="log1p_norm")
    assert mapping == {}
    assert vmin is None and vmax is None


def test_intracciplot_composite_and_save(small_gdata, tmp_path):
    from anndata import AnnData

    scm.tl.get_network_score(small_gdata, modal="GRN", key_added="network_score", source_only=True)
    rng = np.random.default_rng(99)
    lr_genes = ["LIG0", "LIG1", "LIG2", "REC0", "REC1"]
    n_cells = small_gdata["RNA"].n_obs
    adata_cci = AnnData(
        X=rng.uniform(0, 3, size=(n_cells, len(lr_genes))).astype(np.float32),
        obs=small_gdata["RNA"].obs.copy(),
        var=pd.DataFrame(index=lr_genes),
    )
    cci_df = pd.DataFrame(
        {
            "source": ["Progenitor", "LineageA", "LineageB", "Progenitor"],
            "target": ["LineageA", "LineageA", "LineageB", "LineageB"],
            "ligand": ["LIG0", "LIG1", "LIG2", "LIG0"],
            "receptor": ["REC0", "REC1", "REC0", "REC1"],
            "TF": ["TF0", "TF1", "TF2", "TF3"],
            "lr_probs": [0.8, 0.5, 0.3, 0.6],
            "covariance": [0.4, 0.7, 0.2, 0.5],
        }
    )

    res = scm.pl.intracciplot(
        small_gdata,
        adata_cci,
        cci_df,
        sender_celltypes=["Progenitor", "LineageA", "LineageB"],
        receiver_celltypes=["LineageA", "LineageB"],
        sender_group_map={"Group1": ["Progenitor"], "Group2": ["LineageA", "LineageB"]},
        show=False,
    )
    assert res is not None
    fig, axes_dict = res
    assert set(axes_dict.keys()) == {"ligand_counts", "ligands", "receptors", "tf_expr", "tf_act", "centrality"}
    assert len(fig.artists) > 0  # ConnectionPatch arcs
    plt.close(fig)

    out_png = tmp_path / "intracci_test.png"
    scm.pl.intracciplot(small_gdata, adata_cci, cci_df, show=False, save=str(out_png))
    assert out_png.exists()
    plt.close("all")


def test_regfactor_overview_3panel_and_2panel(small_gdata, tmp_path):
    rd = scm.tl.RegDecomp(small_gdata, net_key="network", tensor_mode="multiscale")
    rd.tucker_decomposition(rank=2, non_negative=True, regfactor_key="regfactors")
    rd.compute_activity()

    res3 = scm.pl.regfactor_overview(small_gdata, n_top_tfs=2, show=False)
    assert res3 is not None
    fig3, axes3 = res3
    assert set(axes3.keys()) == {"lag", "tf", "ridgeline"}
    plt.close(fig3)

    res2 = scm.pl.regfactor_overview(small_gdata, mod_key="missing", n_top_tfs=2, show=False)
    assert res2 is not None
    fig2, axes2 = res2
    assert set(axes2.keys()) == {"lag", "tf"}
    plt.close(fig2)


def test_enrichment_dotplot_single_and_multi(tmp_path):
    df1 = pd.DataFrame(
        {
            "Term": ["GOBP_CELL_CYCLE", "GOBP_DNA_REPLICATION", "KEGG_APOPTOSIS"],
            "FDR p-value": [1e-4, 2e-3, 0.2],
            "Combined score": [45.0, 22.0, 5.0],
            "Odds ratio": [6.5, 4.1, 1.5],
        }
    )
    df2 = pd.DataFrame(
        {
            "Term": ["GOBP_B_CELL_ACTIVATION", "GOBP_CELL_CYCLE", "REACTOME_SIGNALING"],
            "FDR p-value": [1e-5, 0.03, 0.01],
            "Combined score": [60.0, 12.0, 18.0],
            "Odds ratio": [8.0, 2.5, 3.2],
        }
    )

    fig1, ax1 = scm.pl.enrichment_dotplot(df1, top_n=3, show=False)
    assert fig1 is not None
    plt.close(fig1)

    out_png = tmp_path / "enrich_multi.png"
    res2 = scm.pl.enrichment_dotplot({"RegFactor_1": df1, "RegFactor_2": df2}, top_n=2, show=False, save=str(out_png))
    assert res2 is not None
    assert out_png.exists()
    plt.close("all")
