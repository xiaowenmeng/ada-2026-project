# Predicting remaining food delivery duration

This project examines whether nonlinear modelling and basic context improve acceptance-to-arrival delivery-time prediction beyond distance-based models and a calibrated platform-time baseline. It compares distance regression, Ridge, LightGBM, and platform-time baselines using Meituan order records; see [paper.pdf](paper.pdf) and [figures/](figures/).

## Run

Use **Python 3.11**. The pipeline runs on CPU; an isolated Python environment is recommended. From the project root:

```text
python -m pip install -r requirements.txt
python code/run_all.py
```

The runner obtains and verifies the official data, then prepares the sample, trains models, evaluates predictions and produces the paper's figures and tables. For offline use, first run `python code/01_get_data.py --input path/to/official.zip`; the official CSV is also accepted.

Each run writes its outputs to a new directory under `data/runs/<timestamp>/`. Within that directory, overall test metrics are saved to `results/test/overall_metrics_common.csv`, the four paper figures to `figures/`, and the ten tables as CSV files to `figures/tables/`. Use `--output-dir path/to/new_run` to choose another new directory; existing runs are preserved.

The pipeline takes approximately **3–5 minutes** in the tested Windows 10 environment with Python 3.11, excluding dependency installation and data downloading. Allow 2 GiB of available RAM and 1 GiB of free disk space. No GPU, paid service, or API key is required. Runtime and memory use vary by machine.

## Files and data

The numbered scripts `code/01_*.py` through `code/09_*.py` cover data acquisition, preparation, training-set descriptive analysis, baselines, model selection, supplementary experiments, test evaluation, figures, and tables. Shared functions are in `code/common/`. Stages can also run individually in a run directory, in numerical order.

See [data/README.md](data/README.md) for the data source and acquisition instructions, and [data/license.txt](data/license.txt) for the terms. Raw data, order-level derived data, fitted models and run outputs are excluded from Git. This research was supported by data provided by Meituan.

The author designed the research questions and experimental protocol. OpenAI Codex assisted with implementation, debugging, plotting, reproducibility checks, as detailed in the paper's tools declaration. [Meituan_Capstone](https://github.com/singhdeepakkk04/Meituan_Capstone/tree/f6344cf24a2f01377040c391c928be74598d8e5e) is cited as related work; no analysis code was reused from that repository. The paper uses the [SIAM template](https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd).
