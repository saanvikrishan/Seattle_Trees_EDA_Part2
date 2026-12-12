"""Statistical analysis for the Seattle tree-canopy project."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, shapiro
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

BASE = Path(__file__).resolve().parents[1]
FIGURES = BASE / "outputs" / "figures"


def run_statistical_analysis(
    unit_table: pd.DataFrame
) -> tuple[pd.DataFrame, Any]:
    """Analyze housing density and relative canopy change."""
    data = unit_table[
        [
            "net_units_per_sq_mile",
            "canopy_relative_change",
            "canopy_2016_percent",
        ]
    ].dropna()

    x = data["net_units_per_sq_mile"].to_numpy()
    y = data["canopy_relative_change"].to_numpy()

    observed_r = pearsonr(x, y).statistic

    rng = np.random.default_rng(42)
    permutations = 10000
    permuted_correlations = []

    for _ in range(permutations):
        shuffled_y = rng.permutation(y)
        permuted_correlations.append(
            pearsonr(x, shuffled_y).statistic
        )

    permutation_p = (
        np.sum(np.abs(permuted_correlations) >= abs(observed_r)) + 1
    ) / (permutations + 1)

    predictors = data[
        ["net_units_per_sq_mile", "canopy_2016_percent"]
    ]
    predictors = sm.add_constant(predictors)
    model = sm.OLS(y, predictors).fit(cov_type="HC3")

    residual_check = data.copy()
    residual_check["residual"] = model.resid
    residual_check["absolute_residual"] = (
        residual_check["residual"].abs()
    )

    print("\nManagement units with largest residuals:")
    print(
        residual_check.nlargest(5, "absolute_residual")[
            ["residual", "absolute_residual"]
        ]
    )

    predictor_correlation = data[
        ["net_units_per_sq_mile", "canopy_2016_percent"]
    ].corr().iloc[0, 1]

    vif_values = [
        variance_inflation_factor(predictors.to_numpy(), index)
        for index in range(1, predictors.shape[1])
    ]

    residuals = model.resid
    shapiro_stat, shapiro_p = shapiro(residuals)

    bp_test = het_breuschpagan(
        residuals, model.model.exog
    )
    bp_p = bp_test[1]

    # Plot residuals against fitted values.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(model.fittedvalues, residuals)
    ax.axhline(0, linestyle="--", color="black")
    ax.set_title("Regression Residuals vs. Fitted Values")
    ax.set_xlabel("Fitted relative canopy change")
    ax.set_ylabel("Residuals")
    fig.tight_layout()
    fig.savefig(
        FIGURES / "regression_residuals.png", dpi=160
    )
    plt.close(fig)

    # Create a Q-Q plot of regression residuals.
    fig = sm.qqplot(residuals, line="45", fit=True)
    fig.suptitle("Q-Q Plot of Regression Residuals")
    fig.tight_layout()
    fig.savefig(
        FIGURES / "regression_qq_plot.png", dpi=160
    )
    plt.close(fig)

    # Bootstrap confidence interval for the housing-density coefficient.
    bootstrap_coefficients = []

    for _ in range(5000):
        sample_indices = rng.integers(0, len(data), len(data))
        sample = data.iloc[sample_indices]

        sample_x = sm.add_constant(
            sample[
                ["net_units_per_sq_mile", "canopy_2016_percent"]
            ]
        )

        try:
            bootstrap_model = sm.OLS(
                sample["canopy_relative_change"], sample_x
            ).fit()
            bootstrap_coefficients.append(
                bootstrap_model.params["net_units_per_sq_mile"]
            )
        except (ValueError, np.linalg.LinAlgError):
            continue

    bootstrap_ci = np.percentile(
        bootstrap_coefficients, [2.5, 97.5]
    )

    loo_coefficients = []

    for index in data.index:
        reduced_data = data.drop(index)
        reduced_x = sm.add_constant(
            reduced_data[
                ["net_units_per_sq_mile", "canopy_2016_percent"]
            ]
        )
        reduced_model = sm.OLS(
            reduced_data["canopy_relative_change"], reduced_x
        ).fit()

        loo_coefficients.append(
            reduced_model.params["net_units_per_sq_mile"]
        )

    results = [
        {
            "analysis": "Predictor correlation",
            "statistic": predictor_correlation,
            "p_value": None,
            "lower_ci": None,
            "upper_ci": None,
        },
        {
            "analysis": "Housing density VIF",
            "statistic": vif_values[0],
            "p_value": None,
            "lower_ci": None,
            "upper_ci": None,
        },
        {
            "analysis": "Residual Shapiro-Wilk test",
            "statistic": shapiro_stat,
            "p_value": shapiro_p,
            "lower_ci": None,
            "upper_ci": None,
        },
        {
            "analysis": "Breusch-Pagan heteroskedasticity test",
            "statistic": bp_test[0],
            "p_value": bp_p,
            "lower_ci": None,
            "upper_ci": None,
        },
        {
            "analysis": "Pearson correlation",
            "statistic": observed_r,
            "p_value": pearsonr(x, y).pvalue,
            "lower_ci": None,
            "upper_ci": None,
        },
        {
            "analysis": "Permutation test",
            "statistic": observed_r,
            "p_value": permutation_p,
            "lower_ci": None,
            "upper_ci": None,
        },
        {
            "analysis": "Regression: housing density",
            "statistic": model.params["net_units_per_sq_mile"],
            "p_value": model.pvalues["net_units_per_sq_mile"],
            "lower_ci": model.conf_int().loc[
                "net_units_per_sq_mile", 0
            ],
            "upper_ci": model.conf_int().loc[
                "net_units_per_sq_mile", 1
            ],
        },
        {
            "analysis": "Bootstrap housing-density coefficient",
            "statistic": np.mean(bootstrap_coefficients),
            "p_value": None,
            "lower_ci": bootstrap_ci[0],
            "upper_ci": bootstrap_ci[1],
        },
        {
            "analysis": "Leave-one-out housing coefficient range",
            "statistic": np.mean(loo_coefficients),
            "p_value": None,
            "lower_ci": min(loo_coefficients),
            "upper_ci": max(loo_coefficients),
        },
    ]

    return pd.DataFrame(results), model

