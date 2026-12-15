"""
House Price Prediction using Simple and Multiple Linear Regression.

This script implements an end-to-end beginner-friendly Machine Learning pipeline
on the California Housing dataset:
1. Data loading and preprocessing (missing value imputation, duplicate check, encoding)
2. Exploratory Data Analysis (summary statistics and visualizations)
3. Simple Linear Regression (median_income -> median_house_value)
4. Multiple Linear Regression (all selected numerical & encoded features)
5. Model evaluation (MAE, MSE, RMSE, R^2)
6. Model visualization (actual vs predicted, residuals, feature coefficients)
7. Multicollinearity check (correlation and Variance Inflation Factor - VIF)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Resolve project paths relative to this script so it works from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "house_prices.csv"
VIZ_DIR = PROJECT_ROOT / "outputs" / "visualizations"
METRICS_PATH = PROJECT_ROOT / "outputs" / "model_metrics.csv"


def configure_plotting() -> None:
    """Configure clean, consistent Matplotlib/Seaborn styling for saved figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11


def load_and_inspect_data(filepath: Path) -> pd.DataFrame:
    """Load the CSV dataset and print basic inspection details."""
    print("=" * 70)
    print("1. DATA LOADING & INSPECTION")
    print("=" * 70)

    df = pd.read_csv(filepath)
    print(f"Dataset loaded from: {filepath}")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nColumns: {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData Types & Non-Null Counts:")
    df.info()

    print("\nMissing Values per Column:")
    print(df.isnull().sum())

    print(f"\nDuplicate Rows: {df.duplicated().sum()}")
    return df


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clean and encode the dataset.

    Returns:
        df_clean: Cleaned DataFrame before one-hot encoding (useful for EDA).
        df_encoded: Cleaned and one-hot encoded DataFrame ready for modeling.
    """
    print("\n" + "=" * 70)
    print("2. DATA PREPROCESSING")
    print("=" * 70)

    df_clean = df.copy()

    # Remove duplicate rows if any exist
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    removed_dups = initial_rows - len(df_clean)
    print(f"Duplicates removed: {removed_dups}")

    # Handle missing values in 'total_bedrooms' using median imputation
    # Median is preferred over mean because housing room counts are right-skewed
    if df_clean["total_bedrooms"].isnull().any():
        median_bedrooms = df_clean["total_bedrooms"].median()
        missing_count = int(df_clean["total_bedrooms"].isnull().sum())
        df_clean["total_bedrooms"] = df_clean["total_bedrooms"].fillna(median_bedrooms)
        print(
            f"Imputed {missing_count} missing values in 'total_bedrooms' "
            f"with median = {median_bedrooms:.1f}"
        )

    print(f"Remaining missing values: {int(df_clean.isnull().sum().sum())}")

    # One-Hot Encode the categorical column 'ocean_proximity'
    # drop_first=True avoids the dummy variable trap (perfect multicollinearity)
    print("\nCategories in 'ocean_proximity':")
    print(df_clean["ocean_proximity"].value_counts())

    df_encoded = pd.get_dummies(
        df_clean,
        columns=["ocean_proximity"],
        drop_first=True,
        dtype=int,
    )
    print(f"\nEncoded dataset shape: {df_encoded.shape}")
    print(f"Encoded feature columns: {[c for c in df_encoded.columns if c != 'median_house_value']}")

    return df_clean, df_encoded


def perform_eda(df_clean: pd.DataFrame, viz_dir: Path) -> None:
    """Print descriptive statistics and save EDA visualizations."""
    print("\n" + "=" * 70)
    print("3. EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)

    print("\nDescriptive Statistics (Numerical Features):")
    print(df_clean.describe().round(2).T)

    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()

    # 3.1 Feature Distributions
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    axes = axes.flatten()
    for idx, col in enumerate(numeric_cols):
        sns.histplot(df_clean[col], bins=40, kde=True, ax=axes[idx], color="#2a6f97")
        axes[idx].set_title(f"Distribution of {col}")
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel("Count")

    plt.suptitle("Numerical Feature Distributions (California Housing)", fontsize=15, y=1.01)
    plt.tight_layout()
    dist_path = viz_dir / "01_feature_distributions.png"
    plt.savefig(dist_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {dist_path.name}")

    # 3.2 House Value across Ocean Proximity Categories
    plt.figure(figsize=(10, 5.5))
    order = (
        df_clean.groupby("ocean_proximity")["median_house_value"]
        .median()
        .sort_values()
        .index
    )
    sns.boxplot(
        data=df_clean,
        x="ocean_proximity",
        y="median_house_value",
        order=order,
        hue="ocean_proximity",
        palette="viridis",
        legend=False,
    )
    plt.title("Median House Value by Ocean Proximity")
    plt.xlabel("Ocean Proximity")
    plt.ylabel("Median House Value (USD)")
    plt.tight_layout()
    cat_path = viz_dir / "02_price_by_ocean_proximity.png"
    plt.savefig(cat_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {cat_path.name}")

    # 3.3 Correlation Heatmap
    corr_matrix = df_clean[numeric_cols].corr()
    print("\nCorrelation with Target (median_house_value):")
    print(corr_matrix["median_house_value"].sort_values(ascending=False).round(4))

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
    )
    plt.title("Correlation Heatmap of Numerical Features")
    plt.tight_layout()
    heatmap_path = viz_dir / "03_correlation_heatmap.png"
    plt.savefig(heatmap_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {heatmap_path.name}")


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": rmse,
        "R2": float(r2),
    }


def run_simple_linear_regression(
    X_train_full: pd.DataFrame,
    X_test_full: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    viz_dir: Path,
) -> tuple[LinearRegression, dict[str, float]]:
    """Train and visualize Simple Linear Regression using 'median_income'."""
    print("\n" + "=" * 70)
    print("4. SIMPLE LINEAR REGRESSION (median_income -> median_house_value)")
    print("=" * 70)

    feature = "median_income"
    X_train_simple = X_train_full[[feature]]
    X_test_simple = X_test_full[[feature]]

    model = LinearRegression()
    model.fit(X_train_simple, y_train)
    y_pred = model.predict(X_test_simple)

    metrics = evaluate_predictions(y_test, y_pred)
    intercept = float(model.intercept_)
    coef = float(model.coef_[0])

    print(f"Intercept (b0): ${intercept:,.2f}")
    print(f"Coefficient (b1) for '{feature}': ${coef:,.2f}")
    print(
        f"Interpretation: Each 1-unit ($10,000) increase in median income is associated "
        f"with an average increase of ${coef:,.2f} in median house value."
    )
    print("\nSimple Linear Regression Test Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:,.4f}" if k == "R2" else f"  {k}: {v:,.2f}")

    # Plot actual test data points and regression line
    plt.figure(figsize=(9, 6))
    plt.scatter(
        X_test_simple[feature],
        y_test,
        alpha=0.25,
        s=15,
        color="#2a6f97",
        label="Actual Test Data",
    )

    x_line = np.linspace(
        X_test_simple[feature].min(),
        X_test_simple[feature].max(),
        200,
    ).reshape(-1, 1)
    y_line = model.predict(pd.DataFrame(x_line, columns=[feature]))
    plt.plot(
        x_line,
        y_line,
        color="#d62828",
        linewidth=2.5,
        label=f"Regression Line (y = {coef:,.0f}x + {intercept:,.0f})",
    )

    plt.title("Simple Linear Regression: Median Income vs Median House Value")
    plt.xlabel("Median Income (in $10,000s)")
    plt.ylabel("Median House Value (USD)")
    plt.legend()
    plt.tight_layout()
    simple_path = viz_dir / "04_simple_linear_regression.png"
    plt.savefig(simple_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {simple_path.name}")

    return model, metrics


def calculate_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Variance Inflation Factor (VIF) for each predictor feature.

    VIF_j = 1 / (1 - R^2_j), where R^2_j is obtained by regressing feature j
    against all other predictor features using OLS LinearRegression.
    """
    vif_rows = []
    for col in X.columns:
        other_cols = [c for c in X.columns if c != col]
        reg = LinearRegression()
        reg.fit(X[other_cols], X[col])
        r2_j = reg.score(X[other_cols], X[col])
        vif_val = np.inf if r2_j >= 1.0 else 1.0 / (1.0 - r2_j)
        vif_rows.append({"Feature": col, "R2_with_others": r2_j, "VIF": vif_val})

    return pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def run_multiple_linear_regression(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    viz_dir: Path,
) -> tuple[LinearRegression, dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Train, evaluate, visualize, and interpret Multiple Linear Regression."""
    print("\n" + "=" * 70)
    print("5. MULTIPLE LINEAR REGRESSION (All Selected Features)")
    print("=" * 70)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = evaluate_predictions(y_test, y_pred)

    print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")
    print(f"Intercept (b0): ${float(model.intercept_):,.2f}")
    print("\nMultiple Linear Regression Test Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:,.4f}" if k == "R2" else f"  {k}: {v:,.2f}")

    # Also compute standardized coefficients so features on different scales
    # can be compared fairly for relative influence.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    std_model = LinearRegression()
    std_model.fit(X_train_scaled, y_train)

    coef_df = pd.DataFrame(
        {
            "Feature": X_train.columns,
            "Raw_Coefficient": model.coef_,
            "Standardized_Coefficient": std_model.coef_,
            "Abs_Standardized": np.abs(std_model.coef_),
        }
    ).sort_values("Abs_Standardized", ascending=False).reset_index(drop=True)

    print("\nModel Coefficients (Sorted by Standardized Magnitude):")
    print(coef_df.drop(columns=["Abs_Standardized"]).to_string(index=False))

    # Plot 5.1: Actual vs Predicted House Prices
    plt.figure(figsize=(8, 6.5))
    plt.scatter(y_test, y_pred, alpha=0.25, s=15, color="#1d3557", label="Predictions")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        color="#d62828",
        linestyle="--",
        linewidth=2,
        label="Perfect Prediction (y = x)",
    )
    plt.title(f"Actual vs Predicted House Prices (Multiple Linear Regression, R² = {metrics['R2']:.3f})")
    plt.xlabel("Actual Median House Value (USD)")
    plt.ylabel("Predicted Median House Value (USD)")
    plt.legend()
    plt.tight_layout()
    avp_path = viz_dir / "05_actual_vs_predicted.png"
    plt.savefig(avp_path, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {avp_path.name}")

    # Plot 5.2: Residual Analysis (Distribution + Residuals vs Predicted)
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.histplot(residuals, bins=50, kde=True, ax=axes[0], color="#457b9d")
    axes[0].axvline(0, color="#d62828", linestyle="--", linewidth=1.8)
    axes[0].set_title("Residual Distribution (Actual - Predicted)")
    axes[0].set_xlabel("Residual Error (USD)")
    axes[0].set_ylabel("Frequency")

    axes[1].scatter(y_pred, residuals, alpha=0.25, s=15, color="#2a9d8f")
    axes[1].axhline(0, color="#d62828", linestyle="--", linewidth=1.8)
    axes[1].set_title("Residuals vs Predicted Values (Homoscedasticity Check)")
    axes[1].set_xlabel("Predicted Median House Value (USD)")
    axes[1].set_ylabel("Residual Error (USD)")

    plt.tight_layout()
    res_path = viz_dir / "06_residual_distribution.png"
    plt.savefig(res_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {res_path.name}")

    # Plot 5.3: Feature Coefficient Visualization (Standardized Coefficients)
    coef_plot_df = coef_df.sort_values("Standardized_Coefficient")
    colors = ["#d62828" if val < 0 else "#2a9d8f" for val in coef_plot_df["Standardized_Coefficient"]]

    plt.figure(figsize=(10, 6))
    bars = plt.barh(
        coef_plot_df["Feature"],
        coef_plot_df["Standardized_Coefficient"],
        color=colors,
    )
    plt.axvline(0, color="black", linewidth=1)
    plt.title("Standardized Feature Coefficients (Multiple Linear Regression)")
    plt.xlabel("Change in House Value (USD) per 1 Standard Deviation Increase")
    plt.ylabel("Feature")

    for bar in bars:
        width = bar.get_width()
        offset = 2500 if width >= 0 else -2500
        ha = "left" if width >= 0 else "right"
        plt.text(
            width + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{width:,.0f}",
            va="center",
            ha=ha,
            fontsize=9,
        )

    plt.xlim(
        coef_plot_df["Standardized_Coefficient"].min() - 25000,
        coef_plot_df["Standardized_Coefficient"].max() + 25000,
    )
    plt.tight_layout()
    coef_path = viz_dir / "07_feature_coefficients.png"
    plt.savefig(coef_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {coef_path.name}")

    # 5.4 Multicollinearity check using VIF on training predictors
    print("\n" + "=" * 70)
    print("6. MULTICOLLINEARITY CHECK (Variance Inflation Factor - VIF)")
    print("=" * 70)
    vif_df = calculate_vif(X_train)
    print(vif_df.round(3).to_string(index=False))

    return model, metrics, coef_df, vif_df


def main() -> None:
    """Run the full House Price Prediction pipeline."""
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    configure_plotting()

    df_raw = load_and_inspect_data(DATASET_PATH)
    df_clean, df_encoded = preprocess_data(df_raw)
    perform_eda(df_clean, VIZ_DIR)

    # Separate features and target variable, then split 80% train / 20% test
    target_col = "median_house_value"
    X = df_encoded.drop(columns=[target_col])
    y = df_encoded[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    _, simple_metrics = run_simple_linear_regression(
        X_train, X_test, y_train, y_test, VIZ_DIR
    )
    _, multi_metrics, _, _ = run_multiple_linear_regression(
        X_train, X_test, y_train, y_test, VIZ_DIR
    )

    # Save and print side-by-side model comparison
    comparison_df = pd.DataFrame(
        [
            {"Model": "Simple Linear Regression (median_income)", **simple_metrics},
            {"Model": "Multiple Linear Regression (12 features)", **multi_metrics},
        ]
    )
    comparison_df.to_csv(METRICS_PATH, index=False)

    print("\n" + "=" * 70)
    print("7. MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
    print(f"\nMetrics saved to: {METRICS_PATH}")
    print(f"All visualizations saved to: {VIZ_DIR}")


if __name__ == "__main__":
    main()
