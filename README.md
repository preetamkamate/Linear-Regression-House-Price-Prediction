# Linear Regression – House Price Prediction

**Internship Task 3: Simple and Multiple Linear Regression using Scikit-learn**

---

## Objective
To implement, evaluate, and interpret **Simple Linear Regression** and **Multiple Linear Regression** in Python using Scikit-learn on a genuine, publicly available housing dataset, while gaining hands-on understanding of data preprocessing, exploratory data analysis, regression metrics, multicollinearity (VIF), regression assumptions, and model limitations.

---

## Dataset Information and Source
- **File:** `dataset/house_prices.csv`
- **Dataset:** California Housing Prices (originally Pace & Barry, 1997, *Sparse Spatial Autoregressions*, built from 1990 U.S. Census data; redistributed under Apache-2.0 via [ageron/handson-ml2](https://github.com/ageron/handson-ml2/tree/master/datasets/housing)).
- **Size:** `20,640` rows (census block groups) and `10` columns
- **Target Variable:** `median_house_value` (in USD, capped at `$500,001`)
- **Features:**
  - `longitude`, `latitude`: Geographic coordinates of the block group
  - `housing_median_age`: Median age of houses in the block group (years)
  - `total_rooms`, `total_bedrooms`: Total rooms and bedrooms in the block group (`total_bedrooms` has `207` missing values)
  - `population`, `households`: Total population and households in the block group
  - `median_income`: Median household income (measured in tens of thousands of USD, e.g., `3.5` = `$35,000`)
  - `ocean_proximity`: Categorical location label (`<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`)

---

## Technologies Used
- **Python 3**
- **Pandas & NumPy** – Data loading, cleaning, imputation, one-hot encoding, and numerical computation
- **Scikit-learn** – Train-test splitting, `LinearRegression`, `StandardScaler`, and regression metrics
- **Matplotlib & Seaborn** – Exploratory charts, regression line plots, residual diagnostics, and feature importance charts
- **Jupyter Notebook** – Interactive analysis, explanations, and embedded outputs

---

## Project Structure
```text
Linear-Regression-House-Price-Prediction/
├── dataset/
│   └── house_prices.csv
├── notebooks/
│   └── linear_regression.ipynb
├── outputs/
│   ├── model_metrics.csv
│   └── visualizations/
│       ├── 01_feature_distributions.png
│       ├── 02_price_by_ocean_proximity.png
│       ├── 03_correlation_heatmap.png
│       ├── 04_simple_linear_regression.png
│       ├── 05_actual_vs_predicted.png
│       ├── 06_residual_distribution.png
│       └── 07_feature_coefficients.png
├── src/
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd Linear-Regression-House-Price-Prediction
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # On macOS/Linux
   # .venv\Scripts\activate    # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Project

### Option 1: Run the Python Script
```bash
python3 src/train.py
```
This runs the full pipeline, prints all inspection, regression, VIF, and evaluation summaries to the terminal, saves `outputs/model_metrics.csv`, and generates all 7 plots in `outputs/visualizations/`.

### Option 2: Open and Run the Jupyter Notebook
```bash
jupyter notebook notebooks/linear_regression.ipynb
```

---

## Methodology
1. **Data Loading & Preprocessing:**
   - Inspected shape (`20,640 × 10`), column types, missing values (`207` in `total_bedrooms`), and duplicate rows (`0`).
   - Imputed missing `total_bedrooms` values using the **median (`435.0`)** because room counts are right-skewed.
   - Applied **One-Hot Encoding** (`drop_first=True`) to `ocean_proximity` (reference category: `<1H OCEAN`), producing `12` predictor features.
2. **Exploratory Data Analysis (EDA):**
   - Generated descriptive statistics, feature histograms with KDE, a boxplot by `ocean_proximity`, and a correlation heatmap.
3. **Train-Test Split:**
   - Split data **80:20** (`16,512` training samples, `4,128` testing samples, `random_state=42`).
4. **Simple Linear Regression:**
   - Trained `LinearRegression` using `median_income` (strongest linear predictor, $r = 0.6881$).
5. **Multiple Linear Regression:**
   - Trained `LinearRegression` using all `12` numerical and encoded features.
6. **Evaluation & Diagnostics:**
   - Computed **MAE**, **MSE**, **RMSE**, and **$R^2$ Score** on the test set.
   - Checked **standardized coefficients**, **residual normality & homoscedasticity**, and **multicollinearity via Variance Inflation Factor (VIF)**.

---

## Evaluation Metrics and Actual Results

| Model | MAE (USD) | MSE (USD²) | RMSE (USD) | R² Score |
| :--- | :---: | :---: | :---: | :---: |
| **Simple Linear Regression** (`median_income`) | `$62,990.87` | `7,091,157,771.77` | `$84,209.01` | `0.4589` |
| **Multiple Linear Regression** (`12` features) | `$50,670.74` | `4,908,476,721.16` | `$70,060.52` | `0.6254` |

### What Each Metric Means
- **MAE (Mean Absolute Error):** On average, the Multiple Linear Regression model's prediction is off by **`$50,670.74`**.
- **MSE (Mean Squared Error):** Average squared error (`4.91 × 10⁹ USD²`), which heavily penalizes large errors.
- **RMSE (Root Mean Squared Error):** **`$70,060.52`** — typical prediction error in USD, giving higher weight to large misses than MAE.
- **R² Score:** **`0.6254`** — the Multiple Linear Regression model explains **62.54%** of the variance in unseen California house prices (up from **45.89%** with `median_income` alone).

### Simple Linear Regression Equation
$$\widehat{\text{median\_house\_value}} = 44,459.73 + 41,933.85 \times \text{median\_income}$$
- Each `1`-unit (`$10,000`) increase in neighborhood median income corresponds to an average **`$41,933.85`** increase in median house value.

---

## Visualizations

| EDA: Feature Distributions | EDA: Price by Ocean Proximity |
| :---: | :---: |
| ![Feature Distributions](outputs/visualizations/01_feature_distributions.png) | ![Price by Ocean Proximity](outputs/visualizations/02_price_by_ocean_proximity.png) |

| EDA: Correlation Heatmap | Simple Linear Regression |
| :---: | :---: |
| ![Correlation Heatmap](outputs/visualizations/03_correlation_heatmap.png) | ![Simple Linear Regression](outputs/visualizations/04_simple_linear_regression.png) |

| Actual vs Predicted Prices | Residual Distribution & Homoscedasticity |
| :---: | :---: |
| ![Actual vs Predicted](outputs/visualizations/05_actual_vs_predicted.png) | ![Residual Distribution](outputs/visualizations/06_residual_distribution.png) |

### Standardized Feature Coefficients
![Feature Coefficients](outputs/visualizations/07_feature_coefficients.png)

---

## Key Learnings
- **`median_income` is the strongest reliable predictor:** It has the highest correlation with house price ($r = 0.6881$), the largest standardized effect (`+$75,168` per 1 SD), and low multicollinearity ($\text{VIF} = 1.80$).
- **Multicollinearity affects coefficient signs:** `total_bedrooms` ($\text{VIF} = 36.64$), `households` ($\text{VIF} = 35.87$), and `total_rooms` ($\text{VIF} = 13.08$) all measure block-group size. Because they are highly correlated, `total_rooms` flips to a small negative raw coefficient (`-$6.02`) even though its standalone correlation with price is positive (`+0.1342`).
- **Location matters:** Being `INLAND` reduces predicted house value by **`-$39,787`** relative to `<1H OCEAN`.
- **Dataset limitations explain residual patterns:** Values above `$500,000` are capped at `$500,001`, creating the diagonal edge in the *Residuals vs Predicted* plot and capping linear model accuracy around $R^2 \approx 0.63$. Non-linear spatial models (e.g., Random Forest or Gradient Boosting) or ratio features (`rooms_per_household`) would capture these patterns better.

---

## Interview Questions

### 1. What assumptions does Linear Regression make?
Linear Regression makes five key assumptions:
1. **Linearity:** The relationship between independent features and the target is linear.
2. **Independence of Errors:** Residuals/observations are independent of each other.
3. **Normality of Residuals:** Errors follow an approximately normal distribution with mean zero.
4. **Homoscedasticity:** Residuals have constant variance across all predicted values.
5. **No (or Low) Multicollinearity:** Predictors are not strongly correlated with one another.

### 2. How do you interpret the coefficients?
- **Intercept ($\beta_0$):** Predicted target value when all predictors are `0`.
- **Feature Coefficient ($\beta_j$):** Expected change in the target for a **1-unit increase** in feature $x_j$, **holding all other features constant**. For one-hot encoded dummies (with `drop_first=True`), it measures the average difference compared to the reference category.

### 3. What is R² score and its significance?
**$R^2$ (Coefficient of Determination)** measures the fraction of target variance explained by the model (`0` = no better than predicting the mean, `1` = perfect fit). It gives a scale-free measure of overall fit, though on training data it never decreases when adding extra features—so **test-set $R^2$** or **Adjusted $R^2$** should always be checked.

### 4. When would you prefer MSE over MAE?
Prefer **MSE (or RMSE)** when **large prediction errors are disproportionately costly** (squaring penalizes outliers heavily) or when a smooth differentiable loss is needed. Prefer **MAE** when extreme outliers should not dominate the metric and every unit of error has equal linear cost.

### 5. How do you detect multicollinearity?
1. Inspect the **correlation matrix / heatmap** for pairs with $|r| > 0.8$.
2. Compute **Variance Inflation Factor (VIF)**: $\text{VIF}_j = \frac{1}{1 - R_j^2}$ ($\text{VIF} > 5$ is moderate concern; $\text{VIF} > 10$ is severe).
3. Watch for **unstable coefficients or unexpected sign flips** when features are added or removed.

### 6. What is the difference between Simple and Multiple Linear Regression?
- **Simple Linear Regression** uses **one** independent variable ($\hat{y} = \beta_0 + \beta_1 x$) to fit a 2D line.
- **Multiple Linear Regression** uses **two or more** independent variables ($\hat{y} = \beta_0 + \beta_1 x_1 + \dots + \beta_p x_p$) to fit a multi-dimensional hyperplane, capturing combined effects and usually improving accuracy.

### 7. Can Linear Regression be used for classification?
No, it is not suitable for classification. It can output unbounded values (`< 0` or `> 1`) that are invalid probabilities, and outliers can heavily distort the decision boundary. **Logistic Regression** (using the Sigmoid function and Log-Loss) is used instead.

### 8. What happens if you violate regression assumptions?
- **Non-linearity:** Underfitting and biased predictions.
- **Heteroscedasticity:** Unbiased coefficients, but invalid standard errors, p-values, and confidence intervals.
- **Correlated errors:** Underestimated standard errors and overconfident inference.
- **Non-normal residuals:** Unreliable confidence/prediction intervals on small samples.
- **High multicollinearity:** Unstable, noisy coefficients and misleading feature signs, making interpretation unreliable.
