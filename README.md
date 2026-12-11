# Predicting Forest Fire Size: Regression and Classification

Can weather and fuel-moisture readings tell a fire crew how big a fire will get?
This project uses the **UCI Forest Fires** dataset (517 fires in Montesinho Natural Park, Portugal, 2000–2003) to answer that with linear regression, regularized regression (Ridge and Lasso) and logistic regression, following the **CRISP-DM** process.

📓 **[Notebook](forest_fires_regression_lab.ipynb)** · 🌐 **[HTML report](forest_fires_regression_lab.html)** (download and open in a browser to see every chart)

## Highlights

- **Exact fire size is hard to predict from weather alone.** Under 5-fold cross-validation every regression model is within noise of predicting the average (CV R² ≈ 0), and the CV-tuned Lasso drops every feature. That is an honest, useful finding in itself.
- **The log1p transform matters.** Modelling `log(area + 1)` instead of raw hectares cut residual skew from 11.5 to 1.1, raised adjusted R² from 0.002 to 0.023 and lowered test MAE from 14.3 to 8.5 ha.
- **Small vs large fires is more predictable.** A logistic model (threshold: training median, 0.53 ha) reaches test accuracy **0.60**, F1 **0.61**, about 10 points above the majority-class baseline. A recall-oriented threshold of ~0.45 catches about 83% of fires that grow beyond the median.
- **Consistent drivers:** rain (strongly protective), wind (each km/h ≈ +9% in area + 1), drier fuels (DMC/FFMC), a U-shaped temperature effect, and larger fires in autumn and winter than in summer under the same weather.

## Dataset

| | |
|---|---|
| Source | [UCI Machine Learning Repository, Forest Fires (id 162)](https://archive.ics.uci.edu/dataset/162/forest+fires) |
| Records | 517 fires (513 after removing 4 duplicates), 12 predictors + target |
| Predictors | X/Y grid location, month, day, FWI indices (FFMC, DMC, DC, ISI), temperature, relative humidity, wind, rain |
| Target | `area`, burned area in hectares (47.8% are 0, max 1,090 ha) |
| License | CC BY 4.0 |

> P. Cortez and A. Morais. *A Data Mining Approach to Predict Forest Fires using Meteorological Data.* In J. Neves, M. F. Santos and J. Machado (Eds.), New Trends in Artificial Intelligence, Proceedings of the 13th EPIA 2007, Portuguese Conference on Artificial Intelligence, Guimarães, Portugal, pp. 512–523, 2007.

The notebook loads the data with `ucimlrepo` and falls back to the bundled `forestfires.csv` if the UCI site is unreachable.

## Methods

1. **Business understanding:** framed for a forestry management company deciding where and when to deploy crews.
2. **Data understanding:** distributions, correlations, seasonality, park geography and burned vs not-burned comparisons.
3. **Data preparation:** dropped duplicates, `log1p` target, rain flag, winsorized FFMC/ISI outliers, months grouped into seasons, weekend flag, VIF check.
4. **Regression (Task A):**
   - Baseline OLS on raw `area`, then on `log1p(area)`
   - Extended OLS with quadratic and interaction terms (temp², temp×RH, wind×FFMC, DMC²)
   - Parsimonious weather-only OLS
   - Compared with R², adjusted R², AIC, BIC, nested F-test, test RMSE/MAE and 5-fold CV
   - Diagnostics: residuals vs fitted, Q–Q plots, Shapiro–Wilk, Breusch–Pagan, Cook's distance
5. **Regularization:** Ridge and Lasso with standardized features and CV-chosen α, plus a Lasso path to rank features.
6. **Classification (Task B):** logistic regression for low vs high burned area, with confusion matrix, precision/recall/F1, ROC AUC, odds ratios and threshold tuning.
7. **Multicollinearity:** VIF on linear, extended and centered designs.

## Model comparison

| Model | Predictors | Result |
|---|---|---|
| OLS, raw area | 14 | Adj R² 0.002, residuals dominated by a few huge fires |
| OLS, log1p area | 14 | Adj R² 0.023, test MSE 1.74 (null 1.75), wind significant |
| Extended OLS | 18 | Best single-split test MSE (1.59) but CV RMSE ≈ null; added terms not significant (p = 0.17) |
| Weather-only OLS | 6 | Lowest AIC/BIC and best CV RMSE, easiest to explain |
| Ridge | 18 (shrunk) | Test MSE 1.71 |
| Lasso | 0 at CV α | Equals the null model |
| Logistic (low/high) | 14 | Accuracy 0.60, F1 0.61, ROC AUC 0.62 |

## Recommendations

1. Pre-position crews for August–September, which hold about 69% of fire records and 81% of burned area.
2. Issue alerts on dry, windy, rain-free days, combining the logistic risk score with simple weather triggers.
3. Use a recall-oriented threshold (~0.45), since a missed large fire costs more than an extra patrol.
4. Keep minimum response capacity outside peak season, as autumn and winter fires ran larger under the same weather.

**Next steps:** add terrain, vegetation and response-time data; try tree-based models or a two-part (hurdle) model for the zero-area spike.

## How to run

```bash
git clone https://github.com/<your-username>/forest-fires-regression.git
cd forest-fires-regression
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook forest_fires_regression_lab.ipynb
```

## Repository contents

| File | Description |
|---|---|
| `forest_fires_regression_lab.ipynb` | Full analysis notebook with outputs |
| `forest_fires_regression_lab.html` | Static HTML export of the notebook |
| `forestfires.csv` | Local copy of the UCI dataset |
| `requirements.txt` | Python dependencies |

## Author

**Bashir Nuru**

## License

Code and analysis: [MIT](LICENSE). Dataset: CC BY 4.0, © P. Cortez and A. Morais, via the UCI Machine Learning Repository.
