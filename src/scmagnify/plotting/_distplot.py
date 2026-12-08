"""Distribution plot for multiple parameters with thresholds."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scmagnify.plotting._utils import _setup_rc_params, savefig_or_show
from scmagnify.utils import d

if TYPE_CHECKING:
    pass

__all__ = ["distplot"]


@d.dedent
def distplot(
    data_dict: dict[str, pd.Series],
    thresholds: dict[str, float],
    figsize: tuple | None = None,
    dpi: int = 300,
    nrows: int | None = None,
    ncols: int | None = 3,
    wspace: float | None = 0.1,
    hspace: float | None = None,
    sharex: bool | None = False,
    sharey: bool | None = False,
    bins: int = 30,
    kde: bool = True,
    palette: str = "tab10",
    context: str | None = None,
    font_scale: float | None = 1,
    default_context: dict | None = None,
    theme: str | None = "whitegrid",
    show: bool | None = None,
    save: bool | str | None = None,
):
    """
    Plot the distribution of multiple parameters with thresholds on separate subplots.

    Parameters
    ----------
    data_dict
        A dictionary where keys are parameter names and values are pandas Series containing the data.
    thresholds
        A dictionary where keys are parameter names and values are the threshold values to be marked on the plots.
    %(subplots_params)s
    bins
        Number of bins for the histogram.
    kde
        Whether to include a kernel density estimate (KDE) in the plot.
    %(palette)s
    %(plotting_theme)s

    Returns
    -------
    None
    """
    # Setup rcParams
    if default_context is None:
        default_context = {
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.titleweight": "bold",
        }

    # Apply seaborn theme and rcParams
    # sns.set_theme(style=theme)

    rc_params = _setup_rc_params(context, default_context, font_scale, theme)

    with mpl.rc_context(rc_params):
        # Determine the number of rows and columns for subplots
        n_plots = len(data_dict)
        if n_plots == 0:
            return None
        ncols = min(ncols, n_plots)
        nrows = (n_plots - 1) // ncols + 1

        # Create the figure and axes
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=figsize,
            dpi=dpi,
            sharex=sharex,
            sharey=sharey,
            constrained_layout=not bool(wspace or hspace),
        )
        if wspace or hspace:
            fig.subplots_adjust(wspace=wspace, hspace=hspace)
        axes = np.atleast_1d(axes).flatten()

        # Iterate over each parameter and plot its distribution
        for i, (param, values) in enumerate(data_dict.items()):
            ax = axes[i]
            sns.histplot(
                values,
                bins=bins,
                kde=kde,
                color=sns.color_palette(palette)[i % len(sns.color_palette(palette))],
                ax=ax,
                alpha=0.7,
            )
            # Add threshold line
            if param in thresholds:
                ax.axvline(thresholds[param], color="red", linestyle="--", label=f"Threshold = {thresholds[param]:.2f}")
                ax.legend(frameon=False)

            # Set titles and labels
            ax.set_title(f"Distribution of {param}")
            ax.set_xlabel(param)
            ax.set_ylabel("Frequency")

        # Hide unused subplots
        for j in range(n_plots, len(axes)):
            axes[j].axis("off")

        # Save or show the plot
        savefig_or_show("distplot", dpi=dpi, save=save, show=show)
        if show is False:
            return fig, axes
