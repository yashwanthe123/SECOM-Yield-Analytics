# Data

`raw/uci-secom.csv` is the UCI SECOM dataset as a single CSV (1,567 rows: `Time`, sensors `0`-`589`, `Pass/Fail`).

- Source: McCann, M. & Johnston, A. (2008). SECOM. UCI Machine Learning Repository. https://doi.org/10.24432/C54305
- License: CC BY 4.0
- `Pass/Fail`: -1 = pass, 1 = fail (104 fails)

This is the commonly shared CSV version, not the original `secom.data` and `secom_labels.data` files.
Its dates have day and month swapped whenever the day is 12 or less. The file is kept
unchanged here; `src/silver.py` repairs the dates.

`bronze/`, `silver/` and `gold/` are created by `run_pipeline.py` and are not in git.
