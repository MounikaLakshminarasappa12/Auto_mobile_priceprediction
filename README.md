# Automobile Price Prediction

This project predicts automobile prices from vehicle specifications and manufacturer using the [UCI Automobile dataset](https://archive.ics.uci.edu/dataset/10/automobile). The public CSV is included at `data/Automobile.csv`.

## Workflow

- Replaced `"?"` missing-value markers with `NaN` and converted numeric columns to numeric types.
- Removed rows with missing prices. Remaining predictor values are imputed within the pipeline using the training fold's median for numeric columns and most frequent value for categorical columns.
- One-hot encoded categorical predictors. Preprocessing stays inside cross-validation to avoid leakage.
- Split the data into training and held-out test sets; tuned an XGBoost regressor using training-only cross-validation.
- Trained on `log(price)` and exponentiated predictions back to price units.

## Held-out results

The original dataset has 205 vehicles; 201 with valid prices were retained. On the held-out test set:

| Metric | Result |
| --- | ---: |
| R-squared | 0.95 |
| MAPE | 9.5% |
| Median absolute error | 964 |

## Visualizations

**Predicted vs. actual prices**

![Predicted prices compared with actual prices](images/predicted_vs_actual.png)

**Top feature importances**

![Top 10 XGBoost feature importances](images/feature_importance.png)

## Limitations

The dataset is small, with relatively few examples of luxury makes. Four of the five largest test errors are BMW, Mercedes-Benz, or Porsche, and those cars are under-predicted. More examples of these vehicles would help the model learn the high-price range more reliably.

## Run the notebook

Install dependencies with `pip install -r requirements.txt`, then open `clean_manipulattion_data.ipynb` and run all cells.

## Train and test the model

Install dependencies with `pip install -r requirements.txt`, then run:

```bash
python app.py
```

The script reads `data/Automobile.csv`, cleans and prepares the data, tunes an
XGBoost model using 5-fold cross-validation on the training split, and reports
training and held-out test metrics. After evaluation, it refits the selected
model on all cleaned data and saves it to
`models/automobile_price_model.joblib`.