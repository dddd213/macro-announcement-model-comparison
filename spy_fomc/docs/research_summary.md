# Research History and Preliminary Results

This document records the experiments leading to the exhaustive attention subset search. The final model comparison and the test results for the validation-selected subset are in the main README. [Final test results](../../README.md#test-results)

Increasing the weight on FOMC sessions or adding policy-rate surprises did not consistently reduce the next-session SPY error. An early attention experiment with PPI, core PCE, unemployment, and retail sales had a 1.6% lower announcement-day RMSE than the market-only model of the same architecture. Its exploratory 95% interval included zero.

## From the initial question to matched inputs

1. **Minute bars to daily observations.** The first experiment held out 22 regular meetings. OLS had higher error than the historical mean for the return over the first nine minutes after an announcement. The proposed daily study asked whether changing the weights on historical returns around FOMC sessions could improve on OLS with the same inputs. The later experiments used the information available by the U.S. market close to evaluate next-session SPY log returns. The data cover 2,691 sessions and 85 regular FOMC announcements from January 4, 2016, through September 16, 2026. [Input data guide](../data/README.md)
2. **FOMC schedule, actual rate changes, and statement-window surprises.** The experiments compared the historical mean and OLS with twice-weighted WLS on FOMC days, Ridge with FOMC residual correction, LightGBM, and announcement-conditioned graph and attention models. After using actual target-rate changes, the work added MP1 and one-year OIS changes. It also decomposed the next-session close-to-close return into overnight and intraday returns. [Experiment guide](../README.md) · [Overnight and intraday experiment](../../spy_fomc_mp1_ois_overnight_intraday/experiment_method_and_results.txt)
3. **Daily macro vintages and release events.** Early models used the latest vintage released before each forecast date. The subsequent panel joined first-published annual headline CPI growth, monthly PPI and core PCE growth, nonfarm payroll changes, unemployment, monthly industrial production growth, monthly retail sales growth, and FOMC surprises. The pooled release evaluation counts overlapping announcements once per trading date. [Panel guide](../data/README.md) · [Source and date-alignment metadata](../data/macro_event_metadata.json)
4. **Subset search and common input windows.** OLS, WLS, Ridge, and LightGBM each explored 256 combinations across eight release groups while retaining six market variables. Expanding validation used 338 announcement sessions in 2020–2024 to choose candidates for the 2025-onward test. After trying the candidates with graph and attention models, the final comparison used identical 20-session windows for OLS, LightGBM, and Conv1D–Transformer. It trained through 2022, validated in 2023–2024, and tested on 427 target dates from January 2, 2025, to September 16, 2026. Among the 116 test announcement sessions were 13 regular FOMC meetings. [OLS and LightGBM search](../../results/ols_lightgbm_subset_setup.json) · [WLS and Ridge search](../../results/wls_ridge_subset_setup.json) · [Final design](../../results/common_setup.json)

## FOMC-only comparisons

For the 13 regular FOMC test sessions, the market-only OLS and WLS RMSEs were 0.7203 and 0.7239 percentage points. With the announcement flag or MP1 and OIS included, WLS also had higher RMSE than OLS using the same inputs. In the separate 52-meeting walk-forward evaluation, adding the MP1 and OIS residual correction to market Ridge reduced MAE from 0.9629 to 0.9620 percentage points and increased RMSE from 1.3815 to 1.3968. In another comparison across 45 meetings, the intervals for the MSE differences from adding MP1 or OIS included zero for close-to-close, overnight, and intraday returns. [OLS and WLS](../../results/ols_wls_baselines.csv) · [Ridge correction](../../results/ridge_shocks.csv) · [Overnight and intraday experiment](../../spy_fomc_mp1_ois_overnight_intraday/experiment_method_and_results.txt)

FOMC surprises and retail sales gave the best OLS validation MAE and out-of-sample R² in the earlier tabular search. After refitting through 2024, adding both reduced the pooled test announcement-day MAE from 0.6483 to 0.6444 percentage points and raised RMSE from 0.8166 to 0.8232. The 95% interval for the MAE difference was [−0.0358, +0.0287] percentage points. The original proposal's hypothesis about resetting five-session windows at FOMC dates remains untested. The same applies to the placebo that shifts meeting dates forward by five sessions. [Earlier subset test](../../results/ols_lightgbm_subset_test.csv)

## Common 20-session inputs

The values are RMSE in percentage points on the same 116 announcement sessions. Conv1D–Transformer averages the RMSEs of three seeds. The historical-mean benchmark had an RMSE of 0.8367 percentage points.

| Release inputs added to market variables | OLS | LightGBM | Conv1D–Transformer |
| --- | ---: | ---: | ---: |
| None | 0.8978 | 0.8392 | 0.8223 |
| Announcement indicators for 20 sessions | 1.0091 | 0.8396 | 0.8330 |
| Announcement indicators and values on the forecast date | 0.9171 | 0.8438 | 0.8307 |
| All indicators and values for 20 sessions | 1.0208 | 0.8436 | 0.8234 |
| PPI, core PCE, unemployment, and retail sales in the earlier exploratory run | 0.9598 | 0.8396 | 0.8091 |

Market-only attention had the lowest RMSE across the four main input conditions. On the 13 regular FOMC dates it scored 0.7087 percentage points, compared with 0.7730 when all release history was included. The four-indicator combination lowered OLS RMSE in an earlier same-day-input experiment and raised it in the 20-session comparison. [Common-input results](../../results/common_inputs.csv) · [Same-day model follow-up](../../results/same_day_model_followup.csv) · [Exploratory scores](../../results/exploratory_subset_scores.csv)

The four-indicator attention model scored 0.8219 percentage points in validation and 0.8091 in the test. The market-only model of the same architecture scored 0.8305 and 0.8223. The paired test difference of −0.0132 percentage points had a 95% interval of [−0.0395, +0.0133], and two of three seeds improved. Omitting PPI lowered validation RMSE to 0.8183 and raised test RMSE to 0.8278. [Exploratory subset and omission results](../../results/exploratory_subset_scores.csv)

The exploratory interval matched actual returns, forecast dates, target dates, release flags, and seeds across the saved predictions. It used 20,000 circular bootstrap draws of four-session blocks, ordered by target date, with seed 2026. Each draw used the same blocks for both models and averaged the three per-seed RMSEs before differencing. The interval used the 2.5th and 97.5th percentiles. The interval concerns this pair on the observed test dates, and the subset was selected during a broader exploration.

## Interpretation

The evaluations start at the U.S. market close and apply to the return through the next trading day's close. The macro variables use the first vintage dates and values. Studying the effect of an intraday release or the deviation from market consensus requires the corresponding timestamps and consensus estimates. Since the earlier runs also examined the 2025-onward test dates, the four-indicator result is an exploratory finding for a later independent test. [Release definitions](../data/macro_event_metadata.json) · [Test reuse record](../../results/common_setup.json)
