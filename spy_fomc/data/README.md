# Input Data and Sources

Place these three CSVs in this directory to reproduce the matched-input comparison and the attention subset search. The course project's archived analysis bundle contains them under its `data/` directory. Both scripts accept `--data-dir` if the archive is stored elsewhere.

| File | Contents |
| --- | --- |
| `spy_macro_event_panel.csv` | Trading-day market features, announcement flags, first-published values, and the next-session SPY log return |
| `spy_daily_complete.csv` | The 60 columns fully observed over the sample, including the trading dates and market features used to check the event panel |
| `fomc_daily_surprises.csv` | Adjusted SPY opens and closes, regular FOMC dates, and MP1 and one-year OIS changes around the statement, in basis points |

The input CSVs contain vendor data and are stored in the local archive. The hash of each snapshot is in the saved experiment settings. The loader checks that the three files agree on trading dates, market inputs, FOMC surprises, and the corresponding target returns. [Input checksums](../../results/subset_setup.json)

## Timing and units

`forecast_date` is the date of the U.S. market close when the prediction starts. `target_date` is the next U.S. trading session. The target is `100 × log(next adjusted close / current adjusted close)`. The final trading date has no target in the snapshot.

The event panel uses first ALFRED vintage dates at daily resolution and the quoted FOMC statement-window changes. The modeling code uses a separate flag for release presence and encodes unavailable non-release values as zeros before scaling. When multiple releases occur on the same trading day, the main evaluation counts one forecast for that session. [Series, calendar rules, and units](macro_event_metadata.json) · [Feature dictionary](../docs/feature_dictionary.csv)

## Sources

- Alpaca SIP supplies adjusted SPY daily bars. [Daily bar API](https://docs.alpaca.markets/reference/stockbars) · [Market data agreement](https://alpaca.markets/disclosures#market-data)
- Cboe supplies VIX and U.S. equity volume. Yahoo Finance supplies the Russell 2000 price history. [VIX history](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) · [Equity volume](https://www.cboe.com/us/equities/market_statistics/historical_market_volume/) · [Russell 2000](https://finance.yahoo.com/quote/%5ERUT/history/)
- Federal Reserve sources supply the regular meeting dates and statements. The San Francisco Fed's U.S. Monetary Policy Event-Study Database supplies MP1 and one-year OIS changes measured over the 30-minute FOMC statement window. [FOMC calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · [USMPD](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/)
- ALFRED supplies first-published macroeconomic vintages. The U.S. Treasury supplies daily yields for the supplemental panel columns. [ALFRED](https://alfred.stlouisfed.org/) · [U.S. Treasury](https://home.treasury.gov/resource-center/data-chart-center/interest-rates) · [Public-data updates](../docs/public_data_updates.csv)

## Rebuilding the release panel

The builder combines the complete-observation and FOMC surprise CSVs with ALFRED vintage archives and Treasury observations. It uses `curl` to download missing source caches. The archived input snapshots are the reference for reproducing the reported results. The historical experiment guide lists extra inputs needed for the earlier models. [Panel builder](../build_macro_event_data.py) · [Historical experiment guide](../README.md)
