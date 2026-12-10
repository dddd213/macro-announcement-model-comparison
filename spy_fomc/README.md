# Data Pipeline and Experiment Guide

The archived data cover 2,691 U.S. trading sessions and 85 regular Federal Open Market Committee (FOMC) announcements from January 4, 2016, through September 16, 2026. The root README gives the main model comparison, findings, and reproduction commands. This guide records the inputs and the earlier experiments. [Project README](../README.md)

## Matched-input model comparison

Run `run_model_comparison.py` for the four input conditions and `run_attention_subset_search.py` for the validation-selected combination. The models share six market variables, and all three are fit with squared error. LightGBM uses 120 rounds. Conv1D–Transformer selects its epoch on validation announcement-day RMSE and reports the average of three seed-level scores. [Reproduction commands](../README.md#reproduction)

| Input setting | Information available to the model |
| --- | --- |
| `market_only` | Market features for all 20 sessions |
| `release_flags` | Market features and announcement indicators for all 20 sessions |
| `current_release` | Market features for all 20 sessions, plus announcement indicators and values on the forecast date |
| `all_releases` | Market features, announcement indicators, and release values for all 20 sessions |

`comparison.csv` reports RMSE, MAE, Rank IC, and out-of-sample R² for `release`, `non_release`, and `all`, as well as release-specific subsets. On announcement days the report also splits actual return magnitudes below and at or above one percentage point. `predictions.csv` stores date-level forecasts and `experiment.json` records input definitions and fit settings.

## Optuna tuning for LightGBM

From the repository root, run the follow-up with the same three input snapshots and the environment used for the matched comparison. Set `--data-dir` to the archive's data directory if you keep it outside the repository.

```sh
python spy_fomc/run_optuna_lightgbm.py --output-dir runs/optuna-lightgbm
```

The experiment adapts the chronological Optuna searches used in stock prediction by Zhao et al. and in next-session index return regression by Malla et al. It uses five expanding validation folds within the original training period through 2022. Each fold fits scaling and drops constant features using its own training history. The training labels resolve before the first forecast in that fold. Optuna's TPE sampler runs 60 trials per input condition, starting with the fixed settings from the matched comparison. It varies learning rate, tree depth, boosting rounds, leaf count, minimum leaf size, feature sampling, and L2 regularization. It selects the settings with the lowest pooled announcement-day RMSE across folds. [Zhao et al., IEEE Access (2023)](https://doi.org/10.1109/ACCESS.2023.3318478) · [Malla et al., arXiv (2026), §4](https://arxiv.org/html/2601.08896#S4)

Both LightGBM versions fit the same data through 2022 with squared error. The script reports both on the original 2023–2024 validation dates and the previously examined 2025–2026 test dates. It writes the matched predictions and scores, all trial and fold scores in `trials.csv`, and paired block-bootstrap intervals adjusted across the four input conditions in `paired_rmse.csv`. `experiment.json` records the input hashes, fold boundaries, and selected settings. On macOS, this command may need the OpenMP library path described below for the earlier LightGBM experiment.

## Equal-weight ensemble

The ensemble applies the equal-weight forecast combination in Krauss et al. to the two regression models. For each forecast date and input condition, it averages the Conv1D–Transformer predictions across three seeds, then gives that average and Optuna LightGBM a weight of one half each. It uses the saved base-model forecasts on the original validation and test dates. [Krauss et al., European Journal of Operational Research (2017)](https://doi.org/10.1016/j.ejor.2016.10.031)

```sh
python spy_fomc/run_equal_weight_ensemble.py runs/reproduction-common runs/optuna-lightgbm \
  --output-dir runs/equal-weight-ensemble
```

Pass the directory of the archived common comparison in place of `runs/reproduction-common` to use the original Transformer predictions. The script matches forecast and target dates, actual returns, and release indicators across inputs. It writes `predictions.csv`, `comparison.csv`, and `paired_rmse.csv`. The latter compares the ensemble with both components on test announcement days and adjusts across eight comparisons. [Ensemble results](../results/README.md#equal-weight-ensemble-follow-up)

## Archived input files

| File in `data/` | Rows × columns | Role |
| --- | ---: | --- |
| `spy_macro_event_panel.csv` | 2,691 × 37 | Market and announcement inputs for the matched comparison |
| `spy_daily_complete.csv` | 2,691 × 60 | Fully observed source columns used in the shared loader |
| `spy_daily_full.csv` | 2,691 × 178 | Expanded features, including columns with partial coverage and the international asset returns needed by TGNS |
| `spy_daily_base.csv` | 2,691 × 4 | Trading date, adjusted SPY close, VIX close, and regular FOMC indicator |
| `fomc_daily_surprises.csv` | 2,691 × 6 | Adjusted opens and closes, regular FOMC indicator, MP1, and one-year OIS changes |
| `fomc_event_rates.csv` | 85 × 24 | FOMC rate targets, midpoint changes, and meeting-level macro data |

The three daily SPY source tables use the date column `미국 거래일`. The surprises file uses `date` and the meeting file uses `event_date`. Use a left join on dates to retain all trading days when matching meeting records. `target_midpoint_change_bp` is the actual target-rate change. `mp1_bp` and `ois1y_bp` are changes in market rates around the announcement. One basis point is 0.01 percentage points. An empty announcement field indicates an unavailable observation, and zero represents an observed zero change within an announcement record.

Use the feature dictionary to verify each column's definition and availability before adding it to a model. It maps 126 literature items through the original column labels for paper symbol (`논문기호`), dataset column (`데이터열`), and construction and timing (`계산방법과_가용시점`). The 60-column table also contains identifiers, price levels, and overlapping representations of some features. [Feature dictionary](docs/feature_dictionary.csv) · [Public-data updates](docs/public_data_updates.csv) · [Variable construction](docs/feature_calculation_methods.txt) · [Announcement calendar sources](docs/announcement_calendar_sources.csv)

## Earlier daily experiments

Run the commands below from `spy_fomc/` with the project's Python 3.12 environment activated. The example paths under `runs/` are local outputs. Use a fresh output directory for each reproduction or substitute the paths to your archived runs. CLIs with a `--data-dir` argument also accept a separate archive directory.

### Temporal and graph models

`train_tgns.py` uses the previous 60 sessions to evaluate the next-session SPY return. `--model temporal` selects the Conv1D–Transformer baseline with six market inputs and up to three FOMC inputs. The TGNS model uses SPY, Russell 2000, Nikkei 225, Hang Seng, and Shanghai Composite as nodes. It encodes returns and volatility over time, applies attention within U.S. and Asian groups, and applies attention across nodes. An observation mask handles market holidays and missing asset observations. [Training code](train_tgns.py) · [Model definitions](tgns_model.py)

```sh
python train_tgns.py --model both --features all --output-dir runs/legacy-baselines
```

`--features all` compares market inputs, an added FOMC flag, and added MP1 and OIS surprises on the same dates. The default split trains through 2022, validates on 2023–2024, and tests from 2025, using target dates. The Huber loss can weight FOMC forecasts twice with `--fomc-weight 2`. The default width is 64, and `--width 128` selects the larger architecture. The checkpoint is selected by validation MAE over all sessions. Each run saves a checkpoint, predictions, and metrics. `regular_fomc` in the predictions refers to the forecast date.

To compute the zero-return, OLS, and WLS benchmarks against those runs, substitute the timestamped folder printed by training. The baseline script accepts the TGNS model directory and the directory containing all three temporal variants. [Baseline comparison code](compare_baselines.py)

```sh
run_dir=runs/legacy-baselines/YOUR_RUN_TIMESTAMP
python compare_baselines.py "$run_dir/tgns-surprises" \
  --temporal-run "$run_dir" --output-dir runs/legacy-baselines
```

### Market Ridge and FOMC residual correction

`fomc_residual_experiment.py` compares market Ridge, an announcement-day intercept correction, and an MP1 and OIS Ridge correction. Beginning in 2018, the market model refits for each session using returns already realized by the forecast. The corrections use only errors of earlier forecasts, with a Ridge penalty of 10 for both stages. Evaluation starts in 2020 and reports close-to-close, overnight, and next-session intraday returns. `prior_test` denotes the 2025-onward subset of the walk-forward evaluation. [Residual experiment code](fomc_residual_experiment.py)

```sh
python fomc_residual_experiment.py --output-dir runs/legacy-ridge
```

### LightGBM with and without FOMC inputs

The LightGBM experiment compares market, FOMC schedule, and MP1 and OIS inputs. It also tests an intercept and an MP1 and OIS correction fitted to historical market-only LightGBM errors. The model uses an MAE objective, depth 3, up to four leaves, 40 observations per leaf, learning rate 0.03, and 120 rounds. [LightGBM experiment code](lightgbm_experiment.py)

```sh
python lightgbm_experiment.py --ridge-run runs/legacy-ridge \
  --baseline-run runs/legacy-baselines --tgns-run "$run_dir/tgns-surprises" \
  --output-dir runs/legacy-lightgbm
```

`walk_forward` refits from 2020 and compares to market Ridge on the same dates. `fixed` trains through 2022 and compares to the earlier OLS, temporal, and TGNS benchmarks on the 2025-onward test. `mae_delta_pct` gives the difference from the matching market benchmark. For scripts that import LightGBM in the main process on macOS, expose the OpenMP runtime through `DYLD_LIBRARY_PATH` if it was installed separately. [LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)

### FOMC-conditioned attention

The FOMC-conditioned model adds an announcement embedding to the query over 60 sessions of six market features. The input conditions use market data alone, the announcement flag, the actual midpoint change, MP1 and OIS, or all rate inputs. A separate model adds the rate inputs at the readout layer. The flag distinguishes a regular meeting with a zero rate change from a non-announcement day. Loss is Huber with twice the weight on FOMC sessions. Epoch selection uses overall validation MAE, and the comparison scores the average prediction across three seeds. [Training code](train_fomc_attention.py) · [Attention model](fomc_attention_model.py)

```sh
python train_fomc_attention.py --reference-dir runs/legacy-lightgbm
```

The default `--protocol fixed` trains through 2022 and validates on 2023–2024. `--protocol annual` expands the training period and validates on the year before each test year from 2020. `--protocol both` runs both evaluations. The reference flag adds matched historical controls from the earlier LightGBM experiment.

### Macro vintages published before the forecast date

This experiment adds the last ALFRED vintage strictly before each forecast date. Growth rates use the current and comparison observations from the same vintage. The four series are UNRATE (unemployment rate), PAYEMS (monthly payroll growth), CPIAUCNS (annual headline CPI growth), and INDPRO (annual industrial production growth). `--download` obtains missing archives in `data/macro_alfred/`. [Experiment code](macro_experiment.py) · [ALFRED vintage archives](https://alfred.stlouisfed.org/help/downloaddata)

```sh
python macro_experiment.py --download
python macro_experiment.py --engine baselines
```

The first command compares OLS, WLS, Ridge, LightGBM, and neural models with and without macro inputs. The linear and tree models include walk-forward tests from 2020, and the neural models add up to 60 days of macro history to identical initial architectures. Neural models select epochs by validation MAE on 2023–2024. `macro_inputs.csv` records the vintage and observation dates. `--lightgbm-reference runs/legacy-lightgbm` can reuse aligned walk-forward forecasts for the market and FOMC controls. The second command scores zero, OLS, the historical mean, and a FOMC-conditional historical mean in both fixed and walk-forward settings.

### Time-varying regression coefficients

The dynamic linear model uses six attention queries over 59 past sessions to adjust OLS coefficients by at most ±0.10 percentage points per standardized feature unit. The comparison uses market history alone, a tabular macro network, and a graph connecting the five macro inputs to the six coefficient nodes. The macro nodes are the three-month Treasury rate plus the four lagged vintage features above. Validation MAE selects epochs, and the report averages three seeds. `coefficients.csv` stores the fitted coefficients by test date. [Dynamic linear training code](train_dynamic_linear.py)

```sh
python train_dynamic_linear.py
```

## First-release panel and exploratory subsets

`build_macro_event_data.py` joins the market inputs with first-published macro values and same-date release indicators. `macro_release_events.csv` contains first vintages by indicator and observation month. When a vintage first publishes several months on the same date, the panel uses the latest month. Releases on market holidays remain in the ledger. Treasury features use the most recent yield strictly before the forecast date and include three-month, two-year, and ten-year maturities, spreads, and changes. [Panel builder](build_macro_event_data.py) · [Timing and sources](data/README.md)

```sh
python build_macro_event_data.py
python run_macro_event_comparison.py
python run_macro_subset_search.py --output-dir runs/legacy-subsets
python run_macro_subset_search.py --models wls ridge --output-dir runs/legacy-subsets-linear
python run_macro_subset_followup.py --reference-run runs/legacy-subsets
python run_subset_posthoc.py --output-dir runs/legacy-subset-ablation
```

- The indicator-by-indicator comparison adds one release value and its flag to six market features for OLS, Ridge, and LightGBM. It excludes the two CPI monthly changes with announcement-day gaps. It compares tree models with 40 versus 15 minimum leaf observations. The expanding evaluation refits at the first forecast of each target month. The fixed evaluation trains through 2022. `isolated_release` denotes days with that announcement and no other tracked type. [Indicator comparison code](run_macro_event_comparison.py)
- The tabular subset search compares all 256 combinations, always with the same six market features. Payrolls and unemployment share an employment announcement flag. Expanding validation spans 2020–2024. The search selects by MAE and out-of-sample R², with additional one- and two-indicator omission comparisons. The fixed test uses training through 2024. The WLS run weights FOMC days twice, and Ridge uses a penalty of 10. [Subset search code](run_macro_subset_search.py)
- The earlier multi-model follow-up reads the selected candidates and verifies the input panel hash. It reuses a shared split with training through 2022 and validation in 2023–2024. The neural models default to a 20-session lookback, width 16, seed 2026, and at most five epochs. On macOS the LightGBM and PyTorch stages run in separate processes. [Follow-up code](run_macro_subset_followup.py)
- The post-hoc comparison refits OLS, LightGBM, and Conv1D–Transformer on shortlisted combinations and single omissions. Results are exploratory because the test dates had already been examined. [Post-hoc comparison code](run_subset_posthoc.py) · [Research history](docs/research_summary.md)
