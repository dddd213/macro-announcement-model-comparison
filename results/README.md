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

## Optuna LightGBM follow-up

The tuning run used 60 trials for each input condition and five expanding folds drawn from the original training period. The same three input hashes matched the archived run, and the fixed LightGBM reproduced all 3,716 archived validation and test predictions. The table reports RMSE on the same 116 test announcement sessions, in percentage points. The intervals describe paired differences, tuned minus fixed, with Bonferroni adjustment across the four comparisons. [Reproduction and methods](../spy_fomc/README.md#optuna-tuning-for-lightgbm)

| Inputs | Fixed LightGBM | Optuna LightGBM | Difference | Adjusted 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Market only | 0.8392 | 0.8333 | −0.0059 | [−0.0281, +0.0162] |
| Market and release flags | 0.8396 | 0.8399 | +0.0004 | [−0.0188, +0.0229] |
| Market and current-session releases | 0.8438 | 0.8404 | −0.0034 | [−0.0268, +0.0200] |
| Market and full release history | 0.8436 | 0.8360 | −0.0076 | [−0.0245, +0.0076] |

Tuning lowered cross-validation RMSE in all four conditions and test RMSE in three. All paired test intervals included zero. The market-only condition had the lowest tuned LightGBM test RMSE. The archived Conv1D–Transformer had lower test RMSE in each matched input condition. The test dates had already been examined, so those rankings are exploratory. [Archived comparison](common_inputs.csv)

## Equal-weight ensemble follow-up

Each ensemble forecast averaged Optuna LightGBM and the three-seed mean forecast from Conv1D–Transformer with fixed 50:50 weights. The table reports RMSE in percentage points on the same 116 test announcement sessions. The Transformer column scores the mean forecast per date. The earlier tables average three seed-level RMSEs. [Reproduction and methods](../spy_fomc/README.md#equal-weight-ensemble)

| Inputs | Optuna LightGBM | Conv1D–Transformer | 50:50 ensemble |
| --- | ---: | ---: | ---: |
| Market only | 0.8333 | 0.8204 | 0.8239 |
| Market and release flags | 0.8399 | 0.8269 | 0.8289 |
| Market and current-session releases | 0.8404 | 0.8268 | 0.8288 |
| Market and full release history | 0.8360 | 0.8189 | 0.8232 |

Conv1D–Transformer had the lowest announcement-day RMSE in all four feature conditions on both validation and test. The ensemble had lower announcement-day RMSE than Optuna LightGBM in all four test conditions. The eight adjusted paired 95% intervals for the ensemble versus its components included zero. Across all 427 test sessions with full release history, the ensemble RMSE was 1.0676 percentage points and the Transformer RMSE was 1.0682. The test dates had already been examined.

## Earlier experiments

- The initial regular FOMC comparisons used [attention and LightGBM](early_fomc.csv), [OLS and WLS](ols_wls_baselines.csv), and [Ridge with residual correction](ridge_shocks.csv). [OLS/WLS baseline code](../spy_fomc/compare_baselines.py)
- Earlier release subset searches used same-day inputs for [OLS and LightGBM](ols_lightgbm_subset_setup.json) and [WLS and Ridge](wls_ridge_subset_setup.json). Their follow-ups report [selected test scores](ols_lightgbm_subset_test.csv) and [comparisons across model families](same_day_model_followup.csv).
- A separate 20-session experiment compared PPI, core PCE, unemployment, and retail sales, including single-indicator omissions. [Exploratory scores](exploratory_subset_scores.csv) · [Research history](../spy_fomc/docs/research_summary.md)
