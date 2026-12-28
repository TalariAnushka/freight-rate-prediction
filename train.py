"""Validate on October (future holdout), retrain on all data, predict."""
import json
from pathlib import Path
import pandas as pd
from src.model import FreightModel, metrics

ROOT = Path(__file__).parent
train = pd.read_csv(ROOT / "data/train_test.csv", parse_dates=["date"])
val = pd.read_csv(ROOT / "data/validation.csv", parse_dates=["date"])
dec = pd.read_csv(ROOT / "data/december_chart_inputs.csv", parse_dates=["date"])

# Honest time-based validation: train Jan-Sep, test October.
tr = train[train.date < "2025-10-01"]
te = train[train.date >= "2025-10-01"]
model = FreightModel().fit(tr)
pred = model.predict(te)
result = {"october_holdout_rows": int(len(te)), **metrics(te.posted_rate, pred)}

# Baselines for comparison.
rpm = tr.posted_rate / tr.distance
base = rpm.median() * te.distance
result["baseline_median_rpm"] = metrics(te.posted_rate, base)
eq = (tr.posted_rate / tr.distance).groupby(tr.equipment).median()
result["baseline_equipment_rpm"] = metrics(te.posted_rate, te.equipment.map(eq) * te.distance)

# Final model on all labelled data.
final = FreightModel().fit(train)
out = pd.DataFrame({"load_id": val.load_id, "predicted_rate": final.predict(val).round(2)})
out.to_csv(ROOT / "validation_predictions.csv", index=False)

# December fixed lane: only date changes. Market/quote are absent in the
# chart inputs, so the model uses training medians for them.
dec_out = dec.copy()
dec_out["predicted_rate"] = final.predict(dec_out).round(2)
dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
dec_out.to_csv(ROOT / "data/december_chart_inputs.csv", index=False)

(ROOT / "reports/metrics.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
print(out.head())
print(dec_out.head())
