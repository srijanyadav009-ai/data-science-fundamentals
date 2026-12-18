# Analytics Report & Insights Documentation

Retail sales analysis (2025) that turns raw order data into KPIs, charts, insights and business recommendations.

## Files
- `analysis.py` - generates the dataset, runs the analysis and saves charts
- `sales_data.csv` - 6,000 simulated orders (month, region, category, channel, discount, units, revenue, profit)
- `images/` - charts used in the report
- `results.json` - computed metrics

## Run
```bash
pip install -r requirements.txt
python analysis.py
```
To use real data, replace the dataset-building section with `df = pd.read_csv("your_file.csv")` using the same column names.

## Key findings
- Revenue Rs 52.15M, profit Rs 12.49M, margin 23.9%
- Electronics = 58.6% of revenue but only 14.5% margin; Beauty margin 50.7%
- 30% discounts earn ~1% margin vs 30.7% at full price
- Q4 produces 35.6% of annual revenue
