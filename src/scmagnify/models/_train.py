from __future__ import annotations

from typing import TYPE_CHECKING

import decoupler as dc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.modules.loss as loss
import torch.optim as optim
from anndata import AnnData
from rich.progress import Progress
from torch.utils.data import DataLoader, TensorDataset

from scmagnify import logging as logg
from scmagnify.GRNMuData import GRNMuData
from scmagnify.models._modules import MSNGC
from scmagnify.models._utils import *
from scmagnify.utils import _get_data_modal, _to_dense, d, filter_network

if TYPE_CHECKING:
    from anndata import AnnData
    from mudata import MuData
    from numpy.typing import NDArray


@d.dedent
class MAGNI:
    """
    Class implementing Multi-Scale Gene Regulation Inference (MAGNI).

    This model integrates single-cell multi-omic data and pseudotemporal information
    through a nonlinear Granger causality model to infer multi-scale GRNs.

    .. seealso::
    - See :doc:`` on how to
        compute the

    Parameters
    ----------
    %(data)s
    %(modal)s
    %(layer)s
    %(time_key)s
    func: nn.Module, optional
        Neural network model to use, by default MSNGC.
    chrom_constraint
        Prior network matrix, by default None.
    hidden
        Number of hidden units per layer, by default [50].
    lag
        Number of time lags, by default 5.
    max_iter
        Maximum number of iterations, by default 1000.
    batch_size
        Batch size for training, by default 32.
    lr
        Learning rate, by default 1e-3.
    weight_decay
        Weight decay for optimizer, by default 0.0.
    lmbd
        Regularization parameter, by default 3.
    gamma
        Smoothness penalty parameter, by default 0.02.
    alpha
        Sparsity-inducing penalty parameter, by default 0.5.
    patience
        Patience for early stopping, by default 20.
    %(seed)s
    %(device)s

    """

    def __init__(
        self,
        data: AnnData | MuData,
        modal: str = "RNA",
        layer: str | None = None,
        time_key: str = "palantir_pseudotime",
        gene_selected: list[str] | None = None,
        basal_grn: NDArray | None = None,
        use_rep: str = "X_pca",
        func: nn.Module = MSNGC,
        hidden: list[int] = [50],
        lag: int = 5,
        max_iter: int = 1000,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        lmbd: float = 3,
        gamma: float = 0.02,
        alpha: float = 0.5,
        seed: int = 42,
        early_stopping: bool = True,
        patience: int = 20,
        use_amp: bool = False,
        device: str = "cuda",
    ):
        """
        Initialize the MAGNI model.
        """
        self.data = data
        self.func = func
        self.hidden = hidden
        self.time_key = time_key
        self.lag = lag
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.lmbd = lmbd
        self.gamma = gamma
        self.alpha = alpha
        self.seed = seed
        self.early_stopping = early_stopping
        self.patience = patience
        self.use_amp = use_amp
        self.device = device

        # Set random generator seed
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        # Check if GPU is available.
        # Prepare the device string
        device_str = self.device
        if isinstance(device, int):
            device_str = f"cuda:{device}"

        # Check for CUDA availability and set the device.
        if "cuda" in str(device_str) and torch.cuda.is_available():
            self.device = torch.device(device_str)
        else:
            self.device = torch.device("cpu")

        # Build Chromatin Constraint Matrix
        if gene_selected is None:
            adata = _get_data_modal(data, modal)
            adata.X = adata.layers[layer].copy() if layer is not None else adata.X
            if "significant_genes" in adata.var.keys():
                gene_selected = adata[:, adata.var.significant_genes].var_names
            else:
                raise ValueError("Please provide a list of genes or run the gene selection step.")

        if basal_grn is None:
            self.adata_fil, self.chrom_constraint = chromatin_constraint(self.data, gene_selected=gene_selected)
        else:
            self.adata_fil, self.chrom_constraint = import_basalGRN(
                basal_grn=basal_grn, adata=self.data, gene_selected=gene_selected
            )

        # Preprocess data.
        self.AX, self.Y, self.T = self._preprocess_data(use_rep=use_rep)

        self.n_reg = self.adata_fil[:, self.adata_fil.var["is_reg"]].shape[1]
        self.n_target = self.adata_fil[:, self.adata_fil.var["is_target"]].shape[1]
        self.reg_names = self.adata_fil[:, self.adata_fil.var["is_reg"]].var_names
        self.target_names = self.adata_fil[:, self.adata_fil.var["is_target"]].var_names

        # Create model.
        self.model = self.func(
            n_reg=self.n_reg,
            n_target=self.n_target,
            chrom_constraint=self.chrom_constraint,
            hidden=self.hidden,
            lag=self.lag,
            device=self.device,
        ).to(self.device)

        # Model summary
        logg.info(self.model)

        # Create optimizer, scheduler, and loss function.
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=max(1, int(patience // 2))
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=bool(self.use_amp and self.device.type == "cuda"))

        self.criterion = loss.MSELoss()

    def _preprocess_data(self, use_rep="X_pca") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Preprocess data for training.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Preprocessed data tensors (AX, Y, T).
        """
        # Preprocess data.
        # sc.pp.neighbors(self.adata_fil, n_neighbors=30, use_rep=use_rep)
        AX = partial_ordering(self.adata_fil[:, self.adata_fil.var["is_reg"]], dyn=self.time_key, lag=self.lag)
        Y = normalize_data(_to_dense(self.adata_fil[:, self.adata_fil.var["is_target"]].X))
        T = self.adata_fil.obs[self.time_key].values

        # Sort AX, Y, V by T
        sort_idx = np.argsort(T)
        AX = AX[:, sort_idx, :]
        AX = AX.permute(1, 0, 2)  # K x BS x p -> BS x K x p
        Y = Y[sort_idx, :]  # BS x q
        T = T[sort_idx]

        return AX.float(), Y.float(), torch.from_numpy(T).float()

    def _data_loader(self, AX: torch.Tensor, Y: torch.Tensor, T: torch.Tensor, shuffle: bool = True) -> DataLoader:
        """
        Create data loader.

        Parameters
        ----------
        AX
            Input data tensor.
        Y
            Target data tensor.
        T
            Time data tensor.
        shuffle : bool, optional
            Whether to shuffle the data, by default True.

        Returns
        -------
        DataLoader
            Data loader for the input data.
        """
        dataset = TensorDataset(AX, Y, T)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)

    def _train_epoch(
        self,
        model: nn.Module,
        AX: torch.Tensor,
        Y: torch.Tensor,
        T: torch.Tensor,
        train_loader: DataLoader | None = None,
    ) -> tuple[float, float, float, float]:
        """
        Train model for one epoch.

        Parameters
        ----------
        model
            Neural network model.
        AX
            Input data tensor.
        Y
            Target data tensor.
        T
            Time data tensor.
        train_loader
            Optional pre-built DataLoader to reuse across epochs.

        Returns
        -------
        Tuple[float, float, float, float]
            Total loss, MSE loss, regularization loss, and smoothness loss.
        """
        model.train()

        train_loss = 0.0
        train_loss_mse = 0.0
        train_loss_reg = 0.0
        train_loss_smooth = 0.0

        if train_loader is None:
            train_loader = self._data_loader(AX, Y, T)

        use_sparse = bool(getattr(model, "use_sparse_edges", False))
        amp_enabled = bool(self.use_amp and self.device.type == "cuda")
        n_pairs = max(1, self.n_reg * self.n_target)

        batch_idx = 0
        for batch_idx, (AX_batch, Y_batch, T_batch) in enumerate(train_loader):
            AX_b = AX_batch.to(self.device, non_blocking=True)
            Y_b = Y_batch.to(self.device, non_blocking=True)
            T_b = T_batch.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                if use_sparse:
                    coeffs, Y_pred, _ = model(AX_b, return_sparse=True)
                else:
                    coeffs, Y_pred, _ = model(AX_b)

                loss_mse = self.criterion(Y_pred, Y_b)

                # Sparsity-inducing penalty term
                if use_sparse:
                    l2_sum = torch.norm(coeffs, dim=1, p=2).mean(dim=0).sum()
                    l1_sum = torch.norm(coeffs, dim=1, p=1).mean(dim=0).sum()
                    loss_reg = (1 - self.alpha) * (l2_sum / n_pairs) + self.alpha * (l1_sum / n_pairs)
                else:
                    loss_reg = (1 - self.alpha) * torch.mean(
                        torch.mean(torch.norm(coeffs, dim=1, p=2), dim=0)
                    ) + self.alpha * torch.mean(torch.mean(torch.norm(coeffs, dim=1, p=1), dim=0))

                # Temporal smoothness penalty term (reuse batch coeffs directly on device)
                if AX_b.shape[0] > 1:
                    order = torch.argsort(T_b)
                    coeffs_sorted = coeffs[order]
                    loss_smooth = torch.norm(coeffs_sorted[1:] - coeffs_sorted[:-1], p=2)
                else:
                    loss_smooth = coeffs.new_tensor(0.0)

                total_loss = loss_mse + self.lmbd * loss_reg + self.gamma * loss_smooth

            train_loss += total_loss.item()
            train_loss_mse += loss_mse.item()
            train_loss_reg += self.lmbd * loss_reg.item()
            train_loss_smooth += self.gamma * loss_smooth.item()

            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

        return (
            train_loss / (batch_idx + 1),
            train_loss_mse / (batch_idx + 1),
            train_loss_reg / (batch_idx + 1),
            train_loss_smooth / (batch_idx + 1),
        )

    def train(self) -> nn.Module:
        """
        Train the model.

        Returns
        -------
        nn.Module
            Trained neural network model.
        """
        self.model.init_weights()
        best_loss = np.inf
        best_epoch = 0
        best_model = None
        history = {"train_loss": [], "train_loss_mse": [], "train_loss_reg": [], "train_loss_smooth": []}
        train_loader = self._data_loader(self.AX, self.Y, self.T, shuffle=True)

        with Progress() as progress:
            task = progress.add_task("[cyan]Training...", total=self.max_iter)

            for epoch in range(self.max_iter):
                train_loss, train_loss_mse, train_loss_reg, train_loss_smooth = self._train_epoch(
                    self.model, self.AX, self.Y, self.T, train_loader=train_loader
                )
                self.scheduler.step(train_loss)

                progress.update(
                    task,
                    advance=1,
                    description=f"[bold black]Epoch {epoch+1}[/] | "
                    f"[bold red]Loss: {train_loss:.4f}[/] "
                    f"([black]MSE: {train_loss_mse:.4f}[/], "
                    f"[black]Reg: {train_loss_reg:.4f}[/], "
                    f"[black]Smooth: {train_loss_smooth:.4f}[/])",
                )

                history["train_loss"].append(train_loss)
                history["train_loss_mse"].append(train_loss_mse)
                history["train_loss_reg"].append(train_loss_reg)
                history["train_loss_smooth"].append(train_loss_smooth)

                if train_loss < best_loss:
                    best_loss = train_loss
                    best_epoch = epoch
                    best_model = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

                if (self.early_stopping) and (epoch - best_epoch >= self.patience):
                    logg.info("Early stopping at epoch " + str(epoch))
                    break

        if best_model is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_model.items()})
        self.model.history = history

        return self.model

    def regulation_inference(
        self,
        cv_thres: float = 0.2,
        filter: list = ["quantile", 0.90, True],
        acts_method: str = "mlm",
        save_atten: bool = True,
    ) -> GRNMuData:
        """
        Estimate causal structure.

        Parameters
        ----------
        signed
            Whether to use signed coefficients, by default True.
        Q
            Number of quantiles, by default 20.
        batch_size
            Batch size for inference, by default 32.
        cv_thres
            Coefficient of variation threshold, by default 0.2.

        Returns
        -------
        GRNMuData
            Gene regulatory network object.
        """
        logg.info("Starting regulation inference...")
        self.model.eval()
        use_sparse = bool(getattr(self.model, "use_sparse_edges", False))
        n_cells, n_lags = self.AX.shape[0], self.AX.shape[1]
        n_regs, n_targets = self.AX.shape[2], self.Y.shape[1]
        atten_w = None

        if use_sparse:
            n_edges = self.model.n_edges
            coeffs_edges = np.zeros((n_cells, n_lags, n_edges), dtype=np.float32)
            with torch.no_grad():
                for batch_idx, (AX_batch, _, _) in enumerate(self._data_loader(self.AX, self.Y, self.T, shuffle=False)):
                    AX_b = AX_batch.to(self.device)
                    coeffs, _, atten_w = self.model(AX_b, return_sparse=True)
                    start = batch_idx * self.batch_size
                    end = start + AX_batch.shape[0]
                    coeffs_edges[start:end] = coeffs.detach().cpu().numpy()

            if cv_thres is not None:
                logg.info(f"Computing CV of the coefficients with {cv_thres}...")
                std_e = np.std(coeffs_edges, axis=0)
                abs_mean_e = np.abs(np.mean(coeffs_edges, axis=0))
                cv_e = np.divide(std_e, abs_mean_e, out=np.full_like(std_e, np.inf), where=abs_mean_e > 0)
                coeffs_edges *= (cv_e < cv_thres)[np.newaxis, :, :]

            median_signed_edges = np.median(coeffs_edges, axis=0)
            median_abs_edges = np.median(np.abs(coeffs_edges), axis=0)

            reg_idx = self.model.edge_reg_idx.detach().cpu().numpy()
            tgt_idx = self.model.edge_target_idx.detach().cpu().numpy()
            median_signed_coeffs = np.zeros((n_lags, n_regs, n_targets), dtype=np.float32)
            median_abs_coeffs = np.zeros((n_lags, n_regs, n_targets), dtype=np.float32)
            median_signed_coeffs[:, reg_idx, tgt_idx] = median_signed_edges
            median_abs_coeffs[:, reg_idx, tgt_idx] = median_abs_edges
        else:
            # shape of coeffs_total: N x K x p x q
            coeffs_total = np.zeros((n_cells, n_lags, n_regs, n_targets), dtype=np.float32)
            with torch.no_grad():
                for batch_idx, (AX_batch, _, _) in enumerate(self._data_loader(self.AX, self.Y, self.T, shuffle=False)):
                    AX_b = AX_batch.to(self.device)
                    coeffs, _, atten_w = self.model(AX_b)
                    coeffs = coeffs.permute(0, 1, 3, 2)
                    start = batch_idx * self.batch_size
                    end = start + AX_batch.shape[0]
                    coeffs_total[start:end] = coeffs.detach().cpu().numpy()

            # Compute CV of the coefficients
            if cv_thres is not None:
                logg.info(f"Computing CV of the coefficients with {cv_thres}...")
                std_c = np.std(coeffs_total, axis=0)
                abs_mean_c = np.abs(np.mean(coeffs_total, axis=0))
                cv_coeffs = np.divide(std_c, abs_mean_c, out=np.full_like(std_c, np.inf), where=abs_mean_c > 0)
                coeffs_total *= (cv_coeffs < cv_thres)[np.newaxis, :, :, :]

            median_signed_coeffs = np.median(coeffs_total, axis=0)  # Shape: (K, p, q)
            median_abs_coeffs = np.median(np.abs(coeffs_total), axis=0)  # Shape: (K, p, q)

        multiscale_network = median_signed_coeffs
        ensemble_network_strength = np.max(median_abs_coeffs, axis=0)
        ensemble_network_activation = np.max(median_signed_coeffs, axis=0)

        # multiscale_network = np.squeeze(np.median(coeffs_final, axis=0)) # K x p x q
        # ensemble_network = np.max(np.median(np.abs(coeffs_final), axis=0), axis=0) # p x q
        # ensemble_network = np.max(np.median(coeffs_final, axis=0), axis=0)

        logg.info("Estimating time lags...")
        norm_lags = self.estimate_lags(multiscale_network)
        logg.debug(f"Time lags shape: {norm_lags.shape}")

        logg.info("Formulating network edges...")
        edges = get_edgedf(
            ensemble_network_strength,
            ensemble_network_activation,
            multiscale_network,
            norm_lags,
            self.reg_names,
            self.target_names,
        )

        # compute TF activity
        logg.info("Computing TF activity...")
        net_df = pd.DataFrame({"source": edges["TF"], "target": edges["Target"], "weight": edges["signed_score"]})

        dc.mt.decouple(
            self.adata_fil,
            net=net_df,
            methods=acts_method,
            raw=False,
            verbose=False,
        )
        acts = dc.pp.get_obsm(self.adata_fil, key=f"score_{acts_method}")

        logg.info("Creating GRNMuData object...")
        # create GRNMuData Object
        gdata = GRNMuData(data=self.data.copy(), network=edges, tf_act=acts)

        gdata["GRN"].var["mean_activity"] = np.asarray(gdata["GRN"].X.mean(axis=0)).ravel()

        logg.debug(f"GRNMuData object: {gdata}")

        # filter the network
        if filter is not None:
            logg.info(f"Filtering network by {filter[0]} with params {filter[1]}...")
            filtered_edges = filter_network(edges, method=filter[0], param=filter[1], binarize=filter[2], attri="score")

            gdata.uns["filtered_network"] = filtered_edges

        if save_atten:
            logg.info("Saving attention weights...")
            gdata.uns["attention_weights"] = atten_w.detach().cpu().numpy()

        return gdata

    def estimate_lags(self, multiscale_network: NDArray) -> NDArray:
        """
        Estimate optimal lags.

        Parameters
        ----------
        GC_est
            Causal matrix.

        Returns
        -------
        NDArray
            Normalized lags.
        """
        est_lags = F.normalize(torch.Tensor(multiscale_network).permute(1, 2, 0), p=1, dim=-1).detach().cpu().numpy()
        norm_lags = np.abs((est_lags * (np.arange(self.lag) + 1)).sum(-1))

        return norm_lags

    def save(self, filename: str):
        """
        Save the trained model's state dictionary.

        Parameters
        ----------
        filename
            Path to the file where the model state will be saved.
        """
        logg.info(f"Saving model state to {filename}...")
        torch.save(self.model.state_dict(), filename)
        logg.info("Model saved successfully.")

    def load(self, filename: str):
        """
        Load a trained model's state dictionary from a file.

        You must initialize the MAGNI class with the same parameters
        as the saved model before calling this method.

        Parameters
        ----------
        filename
            Path to the file where the model state is saved.
        """
        logg.info(f"Loading model state from {filename}...")
        # Load the state dictionary and map it to the correct device
        state_dict = torch.load(filename, map_location=self.device)
        self.model.load_state_dict(state_dict)
        # Set the model to evaluation mode, as it's typically used for inference after loading
        self.model.eval()
        logg.info("Model loaded successfully.")
