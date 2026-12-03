# Predicting remaining food delivery duration

This project examines whether nonlinear modelling and basic context improve acceptance-to-arrival delivery-time prediction beyond distance-based models and a calibrated platform-time baseline. It compares distance regression, Ridge, LightGBM, and platform-time baselines using Meituan order records; see [paper.pdf](paper.pdf) and [figures/](figures/).

## Run

Use **Python 3.11**. The pipeline runs on CPU; an isolated Python environment is recommended. From the project root:

```text
python -m pip install -r requirements.txt
python code/run_all.py
```

The runner obtains and verifies the official data, then prepares the sample, trains models, evaluates predictions, runs the supplementary context ablation, and produces the paper's figures and tables. For offline use, first run `python code/01_get_data.py --input path/to/official.zip`; the official CSV is also accepted.

Each run writes its outputs to a new directory under `data/runs/<timestamp>/`. Within that directory, overall test metrics are saved to `results/test/overall_metrics_common.csv`, the four main paper figures to `figures/`, and tables as CSV files to `figures/tables/`. Context-ablation models, predictions, contribution estimates, bootstrap intervals and diagnostic figures are saved under `results/context_ablation/`; its `results/table_d1.csv` reproduces the Appendix D table and is also copied to `figures/tables/`. Stage 09 also copies the supplementary plots as PDF and PNG files to `figures/context_ablation/`: [context contributions](figures/context_ablation/context_contributions.png) and [all eight input combinations](figures/context_ablation/all_models_mae.png). Use `--output-dir path/to/new_run` to choose another new directory; existing runs are preserved.

Allow approximately **7 minutes** to run the pipeline, including the context ablation and excluding dependency installation and data downloading. Around **2 GiB of available RAM** and **1–2 GiB of free disk space** are recommended. No GPU, paid service, or API key is required. Runtime and resource use vary by machine.

## Files and data

The numbered scripts `code/01_*.py` through `code/10_*.py` cover data acquisition, preparation, training-set descriptive analysis, baselines, model selection, supplementary history and distance comparisons, test evaluation, context ablation, figures, and tables. Shared functions are in `code/common/`. Stages can also run individually in a run directory, in numerical order.

To run only the supplementary context ablation against a completed main run:

```text
python code/08_context_ablation.py --run-dir path/to/completed_run --output-dir path/to/new_ablation
```

This single script contains fitting, evaluation, exact group Shapley allocation, 2,000 paired courier-cluster bootstrap replicates, figures, and table export. It retains both distances across all eight combinations of acceptance time, delivery area and order age, fixes Ridge at alpha 0.01, and reuses M4's tree parameters and 595 rounds without tuning or early stopping. The analysis is supplementary and does not alter main-model selection. Its intervals condition on the fitted models and observed dates. Use `--stage fit`, `--stage evaluate`, and `--stage analyze` in that order to run the steps separately with the same paths. Existing outputs are not overwritten.

See [data/README.md](data/README.md) for the data source and acquisition instructions, and [data/license.txt](data/license.txt) for the terms. Raw data, order-level derived data, fitted models and run outputs are excluded from Git. This research was supported by data provided by Meituan.

The author designed the research questions and experimental protocol. OpenAI Codex assisted with implementation, debugging, plotting, and reproducibility checks, as detailed in the paper's tools declaration. [Meituan_Capstone](https://github.com/singhdeepakkk04/Meituan_Capstone/tree/f6344cf24a2f01377040c391c928be74598d8e5e) is cited as related work; no analysis code was reused from that repository. The paper uses the [SIAM template](https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd).
