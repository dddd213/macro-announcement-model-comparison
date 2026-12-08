# Model Comparison on Macroeconomic Announcement Days

**Do OLS, LightGBM, and Conv1D–Transformer differ significantly in test error on U.S. macroeconomic announcement days when given the same inputs?** The study compares the three models using identical 20-session input windows and paired evaluation dates. It also measures how adding announcement information affects each model's error relative to its own market-only baseline.

## Study design

The next-session SPY log return served as the common evaluation target. We computed it from adjusted closing prices on the forecast date and the next U.S. trading day. The source data cover 2,691 U.S. trading sessions from January 4, 2016, through September 16, 2026. Models were trained through 2022, validated on 2023–2024, and tested on 427 target dates from January 2025 through September 2026. Of those forecasts, 116 started on a session with at least one tracked announcement.

Each model used the same six market variables. The eight release groups covered Federal Open Market Committee (FOMC) policy surprises and first-published macroeconomic figures. A validation search across 256 combinations selected unemployment, industrial production, and retail sales for a follow-up comparison. [Common-input settings](results/common_setup.json) · [Subset search settings](results/subset_setup.json)

## Test results

The table reports RMSE in percentage points for the same 116 announcement sessions. The Conv1D–Transformer column averages RMSE across three training seeds. [Common-input results](results/common_inputs.csv) · [Selected-subset results](results/selected_test.csv)

| Inputs | OLS | LightGBM | Conv1D–Transformer |
| --- | ---: | ---: | ---: |
| Market variables only | 0.8978 | 0.8392 | **0.8223** |
| Market variables and announcement indicators over 20 sessions | 1.0091 | 0.8396 | **0.8330** |
| Market variables and current-session announcements and values | 0.9171 | 0.8438 | **0.8307** |
| Market variables and all announcements and values over 20 sessions | 1.0208 | 0.8436 | **0.8234** |
| Market variables and the validation-selected releases | 0.9650 | 0.8436 | **0.8308** |

## Conclusion

**With the full release history, LightGBM and Conv1D–Transformer both had lower test RMSE than OLS on the same announcement sessions.** The Bonferroni-adjusted p-values against OLS were 0.0114 for LightGBM and 0.0021 for Conv1D–Transformer. The validation-selected subset showed the same pattern. Conv1D–Transformer had the lowest observed RMSE, and its paired difference from LightGBM was inconclusive in both input conditions. [Paired RMSE comparisons](results/paired_tests.csv)

Adding the validation-selected releases to Conv1D–Transformer raised its test RMSE from 0.8223 to 0.8308 percentage points. The paired 95% interval for the difference spanned −0.0081 to +0.0248 percentage points. The earlier comparison on 13 regular FOMC sessions was also inconclusive. The test period had already been used in earlier experiments, so the findings remain exploratory. [Earlier experiments in Korean](spy_fomc/docs/research_summary.md)

## Repository layout

| Location | Contents |
| --- | --- |
| [Modeling and data pipeline](spy_fomc) | Data preparation, model training, release subset search, and paired tests |
| [Results](results) | Summary tables and experiment settings |
| [Rate-change graph](fomc_rate_change_graph), [Ten-head model with historical mean](fomc_multihead_historical_mean), [Announcement-day residual attention](fomc_announcement_residual_attention) | Preliminary FOMC model comparisons |
| [Time and feature attention](spy_time_feature_10head), [Historical mean ablation](spy_time_feature_10head_no_mean), [MP1 and OIS return decomposition](spy_fomc_mp1_ois_overnight_intraday) | Attention architecture comparisons and overnight and intraday return experiments |

## Reproduction

Run the commands below from the repository root with Python 3.12. Place the three archived input CSVs in `spy_fomc/data/`. The local archive contains the vendor price inputs and daily predictions. The repository includes the aggregate results. [Input files and sources](spy_fomc/data/README.md)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r spy_fomc/requirements.txt

cd spy_fomc
python run_model_comparison.py --output-dir runs/reproduction-common
python run_attention_subset_search.py --output-dir runs/reproduction-subsets
python run_model_significance.py \
  runs/reproduction-common runs/reproduction-subsets runs/reproduction-paired-tests.csv
```

On macOS, LightGBM may require an OpenMP runtime. [LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)

To reproduce the paired tests for the earlier FOMC comparison, pass `--early-predictions` to `run_model_significance.py` with the path to that run's `fixed_predictions.csv`. [Earlier experiment instructions](spy_fomc/README.md)
