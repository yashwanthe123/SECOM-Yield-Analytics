# Power BI dashboard

Open `SecomYield.pbip` in Power BI Desktop. The model, DAX measures and report are stored as
text files, so changes show up properly in git.

## First time

1. If Power BI asks, turn on **File > Options > Preview features > Power BI Project (.pbip)** and
   **Store reports using enhanced metadata format (PBIR)**.
2. Open `SecomYield.pbip`.
3. **Home > Transform data > Edit parameters** and set `DataFolder` to the full path of
   `powerbi\data` on your PC, for example `C:\Users\me\secom-yield-analytics\powerbi\data`
   (no `\` at the end).
4. Apply changes and refresh.

The CSV files are in the repo, so this works without running the pipeline.

## Pages

| Page | What is on it |
|---|---|
| Yield overview | Total runs, yield, fail rate, drift alarm days, anomaly alerts, daily and 7-day yield, fail rate against limits, alerts per day, top sensors |
| Runs and sensors | Runs sorted by anomaly score, sensor ranking, weekly out-of-range trend for a chosen sensor |

## Expected card values (no filters)

Use these to check that the data loaded correctly:
Total Runs 1,567 | Yield 93.4% | Fail Rate 6.6% | Drift Alarm Days 13 | Anomaly Alerts 75

## Model

- `runs_scored[run_date]` -> `daily_yield[run_date]` (many to one)
- `sensor_weekly_trend[sensor]` -> `sensor_ranking[sensor]` (many to one)
- All measures are in the `Key Measures` table

## If the project does not open

Older versions of Power BI Desktop cannot read this format. Load the four CSV files with
**Get data > Text/CSV**, add the two relationships above, and copy the measures from
`SecomYield.SemanticModel/definition/tables/Key Measures.tmdl`.
