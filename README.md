# Semiconductor Yield & Process Anomaly Analytics

An end-to-end pipeline on the UCI SECOM wafer-fab dataset (1,567 production runs, 590 sensors, 104 fails).
It cleans the data in Bronze, Silver and Gold layers, flags days when yield drifts, looks for unusual runs,
ranks the sensors linked to failures, and feeds a Power BI dashboard.

**Stack:** Python, PySpark, SQL, scikit-learn, Power BI

![7-day fail rate against drift limits](reports/figures/yield_drift.png)

## Results

| | |
|---|---|
| Overall yield | 93.4% (104 fails in 1,567 runs) |
| Drift | 13 alarm days, all between 21 July and 23 August. Fail rate was 10.5% up to the end of August and 4.1% after |
| Sensors kept | 446 of 590 (116 constant, 28 more than half empty) |
| Classifier (weighted Random Forest) | precision 0.26, recall 0.35, F1 0.30, ROC-AUC 0.82 on a random 25% test set |
| Isolation Forest | 75 alerts. 13.3% of them failed, against 6.3% of the other runs |
| Sensors most linked to fails | s103, s059, s477, s519, s247 |

**The classifier is not ready for real use.** When it is trained on the first 75% of runs and tested on the last
25%, it catches none of the 24 fails (ROC-AUC 0.44). The likely reason is that the process changed over time,
so what separates fails in July and August does not hold in October. The random-split score is also uncertain, since the test set has only
26 fails: the 95% interval for F1 is 0.14 to 0.44.

## How it works

```mermaid
flowchart LR
    A[uci-secom.csv] --> B[Bronze<br/>raw strings]
    B --> C[Silver<br/>typed, dates fixed,<br/>bad sensors removed]
    C --> D[Gold<br/>SQL tables]
    C --> E[Models]
    D --> F[Power BI]
    E --> F
    Q[Data-quality checks] -.-> B & C & D
```

| Step | Code | What it does |
|---|---|---|
| Bronze | `src/bronze.py` | Loads the CSV unchanged, adds run id, source file and load time |
| Silver | `src/silver.py` | Casts types, repairs dates, removes duplicate runs and constant, duplicate or mostly empty sensors |
| Gold | `sql/*.sql`, `src/gold.py` | Rolling yield, drift limits, sensor excursions, weekly trends, sensor summary |
| Quality | `src/quality.py` | 20 checks on schema, nulls, row counts and dates. A failed check stops the run |
| Models | `src/train.py` | Isolation Forest, pass/fail classifier, sensor ranking |
| Dashboard | `powerbi/` | Power BI project with two pages ([setup](powerbi/README.md)) |

### The date problem

The shared CSV version of SECOM has day and month swapped on every date where the day is 12 or less
(1 August is stored as 8 January), so the data seems to cover a whole year and jumps backwards.
Silver swaps them back, and a quality check confirms that all 1,567 runs are then in order, from
19 July to 17 October 2008. See `notebooks/01_data_check.ipynb`.

### Class imbalance

Only 6.6% of runs fail, so always answering "pass" scores 93% accuracy. I compare models with and without class
weights and report precision, recall and F1. With the default 0.5 cut-off, logistic regression catches 0% of fails
without weights and 58% with them. The final cut-off is chosen by cross-validation on the training set only.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic regression | 0.25 | 0.38 | 0.30 | 0.74 |
| Logistic regression, weighted | 0.26 | 0.38 | 0.31 | 0.77 |
| Random Forest | 0.21 | 0.38 | 0.27 | 0.78 |
| **Random Forest, weighted** | 0.26 | 0.35 | 0.30 | **0.82** |

The weighted forest was picked on its cross-validation score, before looking at the test set.

## Run it

Needs Python 3.10+ and Java 17 or 21.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py           # about 2 minutes
python -m pytest                 # 13 tests
```

`python run_pipeline.py --stage model` skips the Spark part after the first run.

**Windows:** Spark needs `winutils.exe` and `hadoop.dll` (with `HADOOP_HOME` set) to write Parquet files.
Running it inside WSL avoids that. The dashboard works without running anything, because its CSV files are in the repo.

## Limits

- Sensor names are anonymous, so the ranking shows *which* sensors to look at, not *why*. It is a link, not a cause.
- Drift limits use the average of the whole period. A live system would have to use only past data.
- The fail rate and many sensors change over time together, which can make a sensor look more important than it is.

## Data and credits

McCann, M. & Johnston, A. (2008). *SECOM*. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 (CC BY 4.0)

I used an AI assistant (Claude) to help write and debug the code and documentation.
