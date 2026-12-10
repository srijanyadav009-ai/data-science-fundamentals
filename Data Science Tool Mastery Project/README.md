# Data Science Tool Mastery Project

A beginner-friendly, end-to-end data science workflow using the core Python tools:
**NumPy, Pandas, Matplotlib, Seaborn and Scikit-learn**.

## Dataset
Wine dataset (178 samples, 13 chemical features, 3 wine classes) - built into scikit-learn, no download needed.

## What the project does
1. Loads and inspects the data with Pandas (shape, missing values, summary statistics)
2. Explores it with Matplotlib and Seaborn (class balance, correlation heatmap, box plot)
3. Trains Logistic Regression (with scaling) and Random Forest classifiers
4. Evaluates with 5-fold cross-validation, test accuracy, confusion matrix and feature importance

## Run it
```bash
pip install -r requirements.txt
python analysis.py
```
Charts are saved in `images/`, summary statistics in `summary_statistics.csv`, metrics in `results.json`.

## Results
| Model | CV accuracy (5-fold) | Test accuracy |
|---|---|---|
| Logistic Regression | 98.5% | 100% |
| Random Forest | 97.0% | 100% |

Most important features: color_intensity, flavanoids, proline, alcohol, hue.
