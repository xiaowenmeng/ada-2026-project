# Predicting remaining food delivery duration

Predict the minutes from courier acceptance to delivery using Meituan order records. The analysis compares distance regression, Ridge, LightGBM and platform-time baselines; see [paper.pdf](paper.pdf) and [figures/](figures/).

## Run

Use **Python 3.11 and a CPU**. An isolated Python environment is recommended. From the project root:

```text
python -m pip install -r requirements.txt
python code/run_all.py
```

The runner obtains and verifies the official data, then prepares the sample, trains models, evaluates predictions and produces the paper's figures and tables. For offline use, first run `python code/01_get_data.py --input path/to/official.zip`; the official CSV is also accepted.

Each run creates `data/runs/<timestamp>/`. Overall test metrics are in `results/test/overall_metrics_common.csv`, the four paper figures are in `figures/`, and the ten paper tables are in `figures/tables/`. Use `--output-dir path/to/new_run` to choose another new directory; existing runs are preserved.

Allow approximately **3–5 minutes**, excluding installation and downloading, with at least 2 GiB available RAM and 1 GiB free disk space. No GPU, paid service or API key is needed. Runtime and memory measurements vary by machine; Nuvolos execution has not been tested.

## Files and data

The numbered scripts `code/01_*.py` through `code/09_*.py` cover data acquisition, preparation, training descriptions, baselines, model selection, supplementary experiments, test evaluation, figures and tables. Shared functions are in `code/common/`. Stages can also run individually in a run directory, in numerical order.

See [data/README.md](data/README.md) for the data source and acquisition instructions, and [data/license.txt](data/license.txt) for the terms. Raw data, order-level derived data, fitted models and run outputs are excluded from Git. This research was supported by data provided by Meituan.

The author specified the experimental design; OpenAI Codex assisted with implementation and debugging. Its use in code and manuscript preparation is declared in the paper. The author reports no reuse of other projects' analysis code. The paper uses the [SIAM template](https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd); typesetting sources are not needed to run the analysis.

Presentation recording: to be added before submission, as an approximately 15-minute video or a working link.
