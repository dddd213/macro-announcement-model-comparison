# 입력 데이터와 출처

최종 비교와 조합 탐색을 재현할 때 아래 세 파일을 이 폴더에 둔다. 기말 제출 때 별도로 보관한 분석자료의 `data/` 사본을 사용할 수 있다. 파일 해시는 [실험 설정](../../results/subset_setup.json)에서 확인한다.

| 파일 | 용도 |
| --- | --- |
| `spy_macro_event_panel.csv` | 미국 거래일별 시장 변수, 발표 여부, 공표값, 다음 거래일 SPY 로그수익률 |
| `spy_daily_complete.csv` | 날짜를 포함한 완전관측 60열. 시장 변수와 거래일 대조에 사용 |
| `fomc_daily_surprises.csv` | SPY 조정 시가·종가, 정례 발표일, 성명 전후 MP1·1년물 OIS 변화(bp) |

`forecast_date`는 예측을 시작하는 미국 장 마감일, `target_date`는 그다음 미국 거래일이다. 목표값은 `100 × log(다음 거래일 조정 종가 / 당일 조정 종가)`다. 공표일·계열·단위·결합 규칙은 [거시 발표 메타데이터](macro_event_metadata.json)와 [변수 사전](../docs/feature_dictionary.csv)에 기록했다.

## 출처

- SPY 조정 일봉은 Alpaca의 SIP 시장 데이터다. [일봉 API](https://docs.alpaca.markets/reference/stockbars) · [시장 데이터 계약](https://alpaca.markets/disclosures#market-data)
- VIX와 미국 주식시장 거래량은 Cboe에서, 러셀 2000 가격 이력은 Yahoo Finance에서 가져왔다. [Cboe 시계열](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) · [거래량](https://www.cboe.com/us/equities/market_statistics/historical_market_volume/) · [러셀 2000](https://finance.yahoo.com/quote/%5ERUT/history/)
- FOMC 일정과 성명은 연방준비제도 자료를 사용했다. MP1과 1년물 OIS는 샌프란시스코 연은의 USMPD 성명 발표 전후 30분 자료에서 가져왔다. [FOMC 일정](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · [USMPD](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/)
- 거시지표의 최초 공표본은 ALFRED에서, 일별 국채금리 보조열은 미국 재무부에서 가져왔다. [ALFRED](https://alfred.stlouisfed.org/) · [미 재무부](https://home.treasury.gov/resource-center/data-chart-center/interest-rates) · [공개자료 보완 내역](../docs/public_data_updates.csv)

패널을 다시 만드는 코드는 [`build_macro_event_data.py`](../build_macro_event_data.py)에 있다. 이 코드는 완전관측 CSV와 FOMC 일별 자료를 입력으로 받아 ALFRED 최초 공표본과 재무부 금리를 결합한다. 이전 실험에 필요한 전체본, 회의별 금리, 일별 예측은 [실험별 실행 안내](../README.md)를 참고한다.
