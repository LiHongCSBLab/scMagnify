"""Modules for self-explaining neural networks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

if TYPE_CHECKING:
    pass


class MSNGC(nn.Module):
    """
    Generalised VAR (GVAR) model based on self-explaining neural networks,
    primarily based on the concepts described in [1]_.

    Parameters
    ----------
    n_reg
        Number of regulators.
    n_target
        Number of targets.
    chrom_constraint
        Prior network matrix. If None, a default matrix will be used.
    hidden
        Number of hidden units per layer.
    lag
        Number of time lags.
    device
        Device to run model on.

    sparse_edges
        Whether to use sparse-edge parameterization when ``chrom_constraint`` has zero entries.
        Default is True.

    References
    ----------
    .. [1] Fan, C., Wang, Y., Zhang, Y., & Ouyang, W. (2023).
       Interpretable Multi-Scale Neural Network for Granger Causality Discovery.
       ICASSP 2023 - 2023 IEEE International Conference on Acoustics,
       Speech and Signal Processing (ICASSP), 1-5.
       https://doi.org/10.1109/ICASSP49357.2023.10096964

    """

    def __init__(
        self,
        n_reg: int,
        n_target: int,
        chrom_constraint: np.ndarray | None = None,
        hidden: list[int] = [32],
        lag: int = 5,
        device: str = "cuda",
        sparse_edges: bool = True,
    ):
        super().__init__()
        self.n_reg = n_reg
        self.n_target = n_target
        self.hidden = hidden
        self.lag = lag
        self.device = device

        # Register chrom_constraint as a buffer so .to(device) / state_dict handle it cleanly
        if chrom_constraint is not None:
            constraint_tensor = torch.as_tensor(chrom_constraint, dtype=torch.float32)
        else:
            constraint_tensor = torch.ones(n_reg, n_target, dtype=torch.float32)
        self.register_buffer("chrom_constraint", constraint_tensor)

        chrom_t = constraint_tensor.T
        edge_target_idx, edge_reg_idx = torch.nonzero(chrom_t != 0, as_tuple=True)
        self.n_edges = int(edge_target_idx.numel())
        self.use_sparse_edges = bool(sparse_edges and 0 < self.n_edges < n_reg * n_target)

        self.register_buffer("edge_target_idx", edge_target_idx)
        self.register_buffer("edge_reg_idx", edge_reg_idx)
        self.register_buffer("edge_weights", chrom_t[edge_target_idx, edge_reg_idx])

        out_dim = self.n_edges if self.use_sparse_edges else n_reg * n_target

        # Networks for amortising generalised coefficient matrices
        self.coeff_nets = nn.ModuleList()
        self.attention = torch.nn.Embedding(1, self.lag)

        # Instantiate coefficient networks
        for _ in range(lag):
            modules = [nn.Sequential(nn.Linear(n_reg, hidden[0]), nn.ReLU())]
            if len(hidden) > 1:
                for i in range(len(hidden) - 1):
                    modules.append(nn.Sequential(nn.Linear(hidden[i], hidden[i + 1]), nn.ReLU()))
            modules.append(nn.Linear(hidden[-1], out_dim))
            self.coeff_nets.append(nn.Sequential(*modules))

    def init_weights(self):
        """
        Initialize weights of coefficient networks using Xavier normal initialization.
        """
        for coeff_net in self.coeff_nets:
            for m in coeff_net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight.data)
                    m.bias.data.fill_(0.1)

    def forward(self, X: torch.Tensor, return_sparse: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass of the model.

        Parameters
        ----------
        X
            Regulator expression tensor of shape (batch_size, lag, n_reg).
        return_sparse
            If True and sparse-edge mode is active, return compact edge coefficients of shape
            (batch_size, lag, n_edges) instead of scattering into (batch_size, lag, n_target, n_reg).

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Coefficients tensor, predicted target expression tensor of shape (batch_size, n_target),
            and attention weights of shape (1, lag).
        """
        batch_size = X.shape[0]
        Y_pred = X.new_zeros((batch_size, self.n_target))

        if self.use_sparse_edges:
            coeffs_edges = None
            for l in range(self.lag):
                x_slice = X[:, l:, :]
                coeffs_l = self.coeff_nets[l](x_slice) * self.edge_weights
                w_l = self.attention.weight[0, l]

                coeffs_l_padded = F.pad(coeffs_l, (0, 0, l, 0)) if l > 0 else coeffs_l
                term = coeffs_l_padded * w_l
                coeffs_edges = term if coeffs_edges is None else coeffs_edges + term

                x_reg = x_slice[:, :, self.edge_reg_idx]
                contrib = (coeffs_l * x_reg).sum(dim=1)
                Y_pred = Y_pred.index_add(1, self.edge_target_idx, w_l * contrib)

            if return_sparse:
                return coeffs_edges, Y_pred, self.attention.weight

            coeffs = X.new_zeros((batch_size, self.lag, self.n_target, self.n_reg))
            coeffs[:, :, self.edge_target_idx, self.edge_reg_idx] = coeffs_edges
            return coeffs, Y_pred, self.attention.weight

        coeffs = None
        chrom_t = self.chrom_constraint.T
        for l in range(self.lag):
            x_slice = X[:, l:, :]
            coeffs_l = self.coeff_nets[l](x_slice).reshape(batch_size, self.lag - l, self.n_target, self.n_reg)
            coeffs_l = coeffs_l * chrom_t
            w_l = self.attention.weight[0, l]

            coeffs_l_padded = F.pad(coeffs_l, (0, 0, 0, 0, l, 0)) if l > 0 else coeffs_l
            term = coeffs_l_padded * w_l
            coeffs = term if coeffs is None else coeffs + term

            Y_pred = Y_pred + w_l * torch.einsum("bltr,blr->bt", coeffs_l, x_slice)

        return coeffs, Y_pred, self.attention.weight
