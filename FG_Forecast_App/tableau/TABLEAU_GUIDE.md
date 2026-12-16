# Tableau dashboard – build guide

Data source: `fg_dn_predictions.csv` (30% test set, 84,667 DNs, created by `train_model.py`).
Fields: DeliveryNo, ShipTo_IFX_Location, Quantity, ImportTime, Weekday, WeekdayNum, backlog,
aged_open_12h, Actual_Result, Predicted_Result, Prob_FAIL.

## 1. Connect
Tableau Desktop → **Connect › Text file** → `fg_dn_predictions.csv`. Set `ImportTime` to *Date & Time*.

## 2. Calculated fields
| Name | Formula |
|------|---------|
| Count DN | `COUNTD([DeliveryNo])` |
| Correct | `IF [Actual_Result] = [Predicted_Result] THEN 1 ELSE 0 END` |
| Accuracy | `SUM([Correct]) / COUNT([DeliveryNo])` |
| Precision (PASS) | `SUM(IF [Actual_Result]="PASS" AND [Predicted_Result]="PASS" THEN 1 ELSE 0 END) / SUM(IF [Predicted_Result]="PASS" THEN 1 ELSE 0 END)` |
| Recall (PASS) | `SUM(IF [Actual_Result]="PASS" AND [Predicted_Result]="PASS" THEN 1 ELSE 0 END) / SUM(IF [Actual_Result]="PASS" THEN 1 ELSE 0 END)` |
| Recall (FAIL) | `SUM(IF [Actual_Result]="FAIL" AND [Predicted_Result]="FAIL" THEN 1 ELSE 0 END) / SUM(IF [Actual_Result]="FAIL" THEN 1 ELSE 0 END)` |
| Expected FAIL | `SUM([Prob_FAIL])` |

## 3. Worksheets
1. **Confusion Matrix** – Rows: `Actual_Result`; Columns: `Predicted_Result`; Marks = Square;
   Color & Label = `Count DN`. Analysis › Totals › Show row & column grand totals. Sort PASS before FAIL.
2. **Details** – Measure Names on Rows, Measure Values on Text; keep Accuracy, Precision (PASS),
   Recall (PASS), Recall (FAIL); format as percentage (2 dp).
3. **Daily DN Forecast** – Columns: `Weekday` (sort by `WeekdayNum`); Rows: `Count DN`;
   Color: `Predicted_Result` (FAIL red, PASS green); Label: `Count DN`.
4. **Daily DN Actual** – same as 3 but Color: `Actual_Result` (FAIL orange, PASS teal).
5. (optional) **Daily FAIL trend** – Columns: DAY(`ImportTime`); Rows: `Expected FAIL` and
   `SUM(IF [Actual_Result]="FAIL" THEN 1 ELSE 0 END)` dual axis.

## 4. Dashboard
New dashboard (1200 × 650). Title: *Real-Time Logistics Finished Goods DN Forecast Dashboard*.
Left: Confusion Matrix over Details. Right: Daily DN Forecast over Daily DN Actual.
Add filters **ShipTo_IFX_Location** (single value radio, include *All*) and **Week of ImportTime**
(range slider) and *Apply to worksheets › All using this data source*.
Add a text box: *NOTE: FAIL = Total Process Time ≥ 24 h; PyTorch DNN on 30% test set.*

Save as `FG_DN_Forecast.twbx` and export **Dashboard › Export Image** for the presentation
(replace `figures/dashboard_tableau_style.png` on slide 8 with the exported image).
