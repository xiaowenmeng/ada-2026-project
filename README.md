# Predicting remaining food delivery duration

This project predicts the remaining time from courier acceptance to delivery using Meituan order records. It compares Ridge and LightGBM with distance and contextual features, and evaluates their gains against recorded platform promises and a training-calibrated baseline; see [paper.pdf](paper.pdf).

Use **Python 3.11**. From the project root, install the dependencies and run:

```text
python -m pip install -r requirements.txt
python code/run_all.py
```

The runner downloads and verifies the data, prepares the sample, trains and evaluates the models, and generates figures and tables.

Allow approximately **7 minutes on CPU**, excluding installation and the initial data download. The code was verified on Windows 10 with Python 3.11; allow **2 GiB of RAM** and **1–2 GiB of free disk space**. No GPU or API key is required.

Each run creates a new directory at `data/runs/<timestamp>/`. Within that directory, test metrics are saved to `results/test/overall_metrics_common.csv`, figures to `figures/`, and tables to `figures/tables/`.

Individual stages can also be run from the project root in numerical order, starting with `python code/01_get_data.py`. After a full run, use the copied scripts from the generated run directory to work with that run's outputs. Shared functions are stored in `code/common/`.

- **01** obtain data; **02** prepare data; **03** explore training data.
- **04** fit baselines; **05** select models; **06** run controlled supplementary comparisons.
- **07** evaluate predictions; **08** run context ablation; **09** generate figures; **10** export all twelve tables.

Data come from the [official Meituan–INFORMS TSL Research Challenge repository](https://github.com/meituan/Meituan-INFORMS-TSL-Research-Challenge), covering October 17–24, 2022. Raw and order-level derived data are excluded from this repository. See [data/README.md](data/README.md) for acquisition details and [data/license.txt](data/license.txt) for the licence terms.
