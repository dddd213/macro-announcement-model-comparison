# Experiment Results

## Matched-input comparison and subset search

| Files | What they contain |
| --- | --- |
| [common_inputs.csv](common_inputs.csv) · [common_setup.json](common_setup.json) | Scores and settings for OLS, LightGBM, and Conv1D–Transformer using the same 20-session windows. The reproduced run writes `comparison.csv`. |
| [validation_256.csv](validation_256.csv) · [validation_finalists.csv](validation_finalists.csv) | Single-seed screening scores for all 256 attention subsets and three-seed validation scores for the nine finalists. The screening table is saved as `validation_combinations.csv` by the script. |
| [selected_test.csv](selected_test.csv) · [subset_setup.json](subset_setup.json) | Test scores for the market baseline, all release groups, the earlier exploratory subset, and the validation-selected subset. The reproduced run writes `test_comparison.csv` and `experiment.json`. |
| [paired_tests.csv](paired_tests.csv) | RMSE differences, confidence intervals, and p-values for the matched-input model comparisons and the attention subset comparison. The final three rows also summarize the early FOMC experiment. |

In the common-input table, filter to `split=test` and `subset=release` for the 116 test forecasts that started on announcement days. In the subset table, `mask=0` is the market-only baseline, `mask=255` includes all eight release groups, and `mask=224` selects unemployment, industrial production, and retail sales. `mask=172` identifies the earlier exploratory combination. Error columns ending in `_pct` report percentage points of the SPY log return. Attention metrics average the per-seed scores.

## Interpreting the paired tests

The test pairs models by forecast date and target date. It resamples the target-date-ordered announcement sessions 20,000 times in circular blocks of four sessions, using the same sampled dates across models and seeds. Each replicate averages the per-seed RMSE for each model and subtracts the second model's result from the first. A negative `delta_rmse_pct` favors the first model.

Each three-model comparison adjusts the interval tails and the two-sided percentile p-values with Bonferroni for the three pairs within that input condition. The `selected_vs_market` row is a single comparison of the attention model with and without the validation-selected releases. The adjustment covers the specified pairs within each condition. The test period was inspected during earlier experiments, so treat the estimates as exploratory. [Test implementation](../spy_fomc/run_model_significance.py)

## Earlier experiments

- The initial regular FOMC comparisons used [attention and LightGBM](early_fomc.csv), [OLS and WLS](ols_wls_baselines.csv), and [Ridge with residual correction](ridge_shocks.csv). [OLS/WLS baseline code](../spy_fomc/compare_baselines.py)
- Earlier release subset searches used same-day inputs for [OLS and LightGBM](ols_lightgbm_subset_setup.json) and [WLS and Ridge](wls_ridge_subset_setup.json). Their follow-ups report [selected test scores](ols_lightgbm_subset_test.csv) and [comparisons across model families](same_day_model_followup.csv).
- A separate 20-session experiment compared PPI, core PCE, unemployment, and retail sales, including single-indicator omissions. [Exploratory scores](exploratory_subset_scores.csv) · [Research history](../spy_fomc/docs/research_summary.md)
