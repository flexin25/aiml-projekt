# Income Classification Using Demographic Data

Binary classification project predicting whether an individual's annual income exceeds `$50,000` (`<=50K` vs `>50K`) using the official **Adult (Census Income)** dataset (UCI Machine Learning Repository ID: 2) and **Logistic Regression**.

## Project Structure

```text
├── dataset/
│   └── adult.csv                     # Official UCI Adult dataset (48,842 rows)
├── notebooks/
│   └── income_classification.ipynb   # EDA, preprocessing, training & evaluation
├── models/
│   └── logistic_regression_model.pkl # Saved Scikit-learn pipeline (preprocessor + model)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py              # Data cleaning & ColumnTransformer pipeline
│   ├── train.py                      # Model training, evaluation & serialization
│   └── predict.py                    # Inference script using saved pipeline
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. **Train and evaluate the model** (fetches dataset ID 2 from UCI if `dataset/adult.csv` is not already present, trains the Logistic Regression pipeline, prints evaluation metrics, and saves `models/logistic_regression_model.pkl`):
   ```bash
   python -m src.train
   ```

2. **Run predictions on sample or custom demographic records**:
   ```bash
   python -m src.predict
   ```

3. **Explore the Jupyter Notebook**:
   Open `notebooks/income_classification.ipynb` in VS Code or JupyterLab to view exploratory data analysis, visualizations, preprocessing steps, and evaluation plots.

## Ethical Considerations & Limitations

- The dataset reflects historical US census data (1994) and does not represent current economic conditions.
- Demographic features such as `race` and `sex` can encode historical and societal biases.
- This project is strictly for educational purposes and must not be used for real-world employment, lending, or financial decisions.
