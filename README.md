# Freight Rate Prediction

Predicts `posted_rate` for 12,000 loads (Nov-Dec 2025) using LightGBM trained on Jan-Oct 2025 loads.

## Run
```bash
python -m pip install -r requirements.txt
# put the 4 CSVs in data/: train_test.csv, validation.csv,
# validation_predictions_template.csv, december_chart_inputs.csv
python solution.py          # writes validation_predictions.csv and data/december_chart_inputs_completed.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs_completed.csv
```
Outputs: `validation_predictions.csv`, `scorer_results/candidate_december.png`.

## Approach
- Cleaning: negative weights -> absolute value; missing weight flagged; impossible distances (road/air ratio > 1.5) repaired from coordinates; corrupted training labels (rate per mile < 0.5x or > 2x the equipment median) dropped from training only.
- Target: log(rate per mile), converted back to dollars by multiplying by distance.
- Model: LightGBM with L1 loss.
- Validation: time-based. Train Jan-Aug, hold out Sep-Oct (validation set is the future: Nov-Dec).
- `market_index` is excluded: it drifts across months and hurt out-of-time accuracy.
- December chart: `quote_signal` per day is taken from the daily mean in `validation.csv`.
