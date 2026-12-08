"""Unit tests for scmagnify.models (MSNGC and model utilities)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy.sparse import csr_matrix

from scmagnify.GRNMuData import GRNMuData
from scmagnify.models import MAGNI, MSNGC, get_edgedf, normalize_data


def test_normalize_data_zero_mean_unit_std():
    raw = np.array([[1.0, 5.0, 2.0], [2.0, 5.0, 4.0], [3.0, 5.0, 6.0]], dtype=np.float32)
    normed = normalize_data(raw)
    assert isinstance(normed, torch.Tensor)
    assert normed.shape == (3, 3)
    assert not torch.isnan(normed).any()
    # Constant middle column should remain 0 without division-by-zero NaN
    assert torch.allclose(normed[:, 1], torch.zeros(3))


def test_msngc_forward_and_backward_cpu():
    torch.manual_seed(0)
    batch_size, lag, n_reg, n_target = 8, 3, 4, 6
    model = MSNGC(n_reg=n_reg, n_target=n_target, hidden=[16], lag=lag, device="cpu")
    model.init_weights()

    X = torch.randn(batch_size, lag, n_reg)
    coeffs, y_pred, attn = model(X)

    assert coeffs.shape == (batch_size, lag, n_target, n_reg)
    assert y_pred.shape == (batch_size, n_target)
    assert attn.shape == (1, lag)

    loss = y_pred.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)


def test_msngc_respects_chromatin_constraint():
    torch.manual_seed(0)
    batch_size, lag, n_reg, n_target = 4, 2, 3, 5
    constraint = np.ones((n_reg, n_target), dtype=np.float32)
    constraint[0, 0] = 0.0
    constraint[2, 4] = 0.0

    model = MSNGC(
        n_reg=n_reg,
        n_target=n_target,
        chrom_constraint=constraint,
        hidden=[8],
        lag=lag,
        device="cpu",
    )
    X = torch.randn(batch_size, lag, n_reg)
    coeffs, _, _ = model(X)

    # coeffs shape is (batch, lag, n_target, n_reg)
    assert torch.all(coeffs[:, :, 0, 0] == 0.0)
    assert torch.all(coeffs[:, :, 4, 2] == 0.0)


def test_msngc_sparse_edge_mode_reduces_params_and_matches_mask():
    torch.manual_seed(0)
    batch_size, lag, n_reg, n_target = 6, 3, 10, 20
    constraint = np.zeros((n_reg, n_target), dtype=np.float32)
    # 15 active edges out of 200
    for i in range(15):
        constraint[i % n_reg, (i * 3) % n_target] = 1.0

    model_sparse = MSNGC(
        n_reg=n_reg,
        n_target=n_target,
        chrom_constraint=constraint,
        hidden=[8],
        lag=lag,
        device="cpu",
        sparse_edges=True,
    )
    model_dense = MSNGC(
        n_reg=n_reg,
        n_target=n_target,
        chrom_constraint=constraint,
        hidden=[8],
        lag=lag,
        device="cpu",
        sparse_edges=False,
    )
    assert model_sparse.use_sparse_edges is True
    assert model_dense.use_sparse_edges is False

    n_params_sparse = sum(p.numel() for p in model_sparse.parameters())
    n_params_dense = sum(p.numel() for p in model_dense.parameters())
    assert n_params_sparse < n_params_dense

    X = torch.randn(batch_size, lag, n_reg)
    coeffs_edges, y_pred_s, attn_s = model_sparse(X, return_sparse=True)
    assert coeffs_edges.shape == (batch_size, lag, 15)
    assert y_pred_s.shape == (batch_size, n_target)
    assert attn_s.shape == (1, lag)

    coeffs_full, y_pred_f, _ = model_sparse(X, return_sparse=False)
    assert coeffs_full.shape == (batch_size, lag, n_target, n_reg)
    assert torch.allclose(y_pred_s, y_pred_f)
    # Constrained (zero) entries stay exactly zero
    zero_mask = torch.from_numpy(constraint.T == 0)
    assert torch.all(coeffs_full[:, :, zero_mask] == 0.0)

    loss = y_pred_s.pow(2).mean() + coeffs_edges.abs().mean()
    loss.backward()
    assert all(p.grad is not None for p in model_sparse.parameters() if p.requires_grad)


def test_get_edgedf_vectorized():
    tf_names = ["TF0", "TF1", "TF2"]
    tg_names = ["TG0", "TG1", "TG2", "TG3"]
    strength = np.zeros((3, 4), dtype=np.float32)
    strength[0, 1] = 0.8
    strength[2, 3] = 0.4
    activation = np.array(
        [[0.0, 0.8, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -0.4]],
        dtype=np.float32,
    )
    multiscale = np.zeros((2, 3, 4), dtype=np.float32)
    multiscale[0, 0, 1] = 0.5
    multiscale[1, 0, 1] = 0.3
    multiscale[1, 2, 3] = -0.4
    norm_lags = np.zeros((3, 4), dtype=np.float32)
    norm_lags[0, 1] = 1.375
    norm_lags[2, 3] = 2.0

    df = get_edgedf(strength, activation, multiscale, norm_lags, tf_names, tg_names)
    assert list(df.columns) == ["TF", "Target", "score", "signed_score", "lag_1", "lag_2", "norm_lags"]
    assert len(df) == 2
    assert df.iloc[0]["TF"] == "TF0" and df.iloc[0]["Target"] == "TG1"
    assert np.isclose(df.iloc[0]["score"], 0.8)
    assert df.iloc[1]["TF"] == "TF2" and df.iloc[1]["Target"] == "TG3"
    assert np.isclose(df.iloc[1]["signed_score"], -0.4)


def test_magni_train_and_inference_cpu():
    rng = np.random.default_rng(123)
    n_cells = 30
    genes = ["TF0", "TF1", "TF2"] + [f"TG{i}" for i in range(8)]
    X = rng.poisson(lam=5.0, size=(n_cells, len(genes))).astype(np.float32)
    obs = pd.DataFrame(
        {"palantir_pseudotime": np.linspace(0.0, 1.0, n_cells)},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    adata = AnnData(X=csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
    adata.layers["counts"] = csr_matrix(X)

    # Sparse prior: 10 active edges out of 24 TF-TG pairs, >= 5 targets per TF for decoupler
    basal_grn = pd.DataFrame(
        {
            "TF": ["TF0"] * 5 + ["TF1"] * 5,
            "Target": [f"TG{i}" for i in range(5)] + [f"TG{i}" for i in range(3, 8)],
            "Score": [1] * 10,
        }
    )

    magni = MAGNI(
        adata,
        modal=None,
        layer="counts",
        gene_selected=genes,
        basal_grn=basal_grn,
        hidden=[8],
        lag=2,
        max_iter=3,
        batch_size=10,
        patience=2,
        device="cpu",
    )
    assert magni.model.use_sparse_edges is True

    model = magni.train()
    assert len(model.history["train_loss"]) == 3
    assert all(np.isfinite(v) for v in model.history["train_loss"])

    gdata = magni.regulation_inference(cv_thres=None, filter=None)
    assert isinstance(gdata, GRNMuData)
    assert "network" in gdata.uns
    net = gdata.uns["network"]
    assert not net.empty
    assert np.isfinite(net["score"]).all()
