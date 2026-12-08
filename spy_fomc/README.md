# SPY · FOMC 데이터셋

2016년 1월 4일부터 2026년 9월 16일까지 미국 거래일 2,691일과 FOMC 정례 발표 85회를 담았다. 공통 입력 연구와 이전 실험의 실행 기록이다. 최종 결과와 새 환경 설정은 [프로젝트 README](../README.md)에 있다.

## 현재 연구 · 회귀, 트리, 어텐션 비교

[데이터 안내](data/README.md)에 따라 보관한 입력을 배치한 뒤 이 폴더에서 [run_model_comparison.py](run_model_comparison.py)를 실행한다. 아래 명령의 `.venv`는 이 폴더의 Python 3.12 환경이다. 이전 실험에서 참조하는 기존 `runs/` 경로에는 해당 로컬 실행 결과를 준비한다.

```sh
.venv/bin/python -u run_model_comparison.py
```

- OLS, LightGBM, Conv1D·Transformer에 같은 최근 20거래일의 정보를 입력한다. OLS와 LightGBM은 날짜별 열로 펼친 배열을 쓰고, Conv1D·Transformer는 같은 배열을 시간 순서대로 읽는다. 모든 모델을 제곱오차로 학습한다.
- 시장 피처 6개를 공통으로 쓰고, 발표 입력을 네 조건에서 비교한다. `market_only`는 시장 피처, `release_flags`는 20거래일 발표 여부 추가, `current_release`는 예측 당일의 발표 여부와 발표값 추가, `all_releases`는 20거래일의 발표 여부와 발표값 추가다. 거시 입력은 기존 탐색의 8개 지표 묶음을 사용한다. 비발표일의 발표값은 입력을 만들 때 0으로 표시하고, 학습 구간의 평균과 표준편차로 입력을 변환한다.
- 목표일 기준 2022년까지 학습하고 2023~2024년을 검증에 쓴다. LightGBM은 기존 120라운드 설정을 사용한다. 어텐션은 검증 발표일 RMSE로 에폭을 고르고 시드 3개의 지표를 평균한다. 2025년 이후는 기존 연구에서 사용했던 시험 구간이며 이번 결과도 탐색 결과로 해석한다.
- `runs/` 아래 이번 실행 폴더의 `comparison.csv`에서 발표일 RMSE와 보조 지표인 MAE·Rank IC·표본외 R²를 비교한다. `subset=release`가 주 평가이며 `all`, `non_release`, 발표 유형별 행과 발표일 실제 변동폭이 1% 미만 또는 이상인 행도 있다. `predictions.csv`는 날짜별·시드별 예측, `experiment.json`은 입력과 적합 설정을 담는다.

## 먼저 열 파일

로컬 보관본을 `data/`에 배치하면 아래 입력을 확인할 수 있다.

| 파일 | 행 × 열 | 용도 |
| --- | ---: | --- |
| `spy_daily_complete.csv` | 2,691 × 60 | 모든 거래일에 값이 있는 열. OLS와 가중 선형모형에 같은 표본을 쓸 때의 출발점 |
| `spy_daily_full.csv` | 2,691 × 178 | 원본과 선행연구 설명변수, 공개 대용지표를 합친 전체본. 일부 기간이나 정례회의일에만 관측되는 열 포함 |
| `spy_daily_base.csv` | 2,691 × 4 | 거래일, SPY 조정 종가, VIX 종가, 정례 FOMC 발표 여부 |
| `fomc_daily_surprises.csv` | 2,691 × 6 | 거래일별 조정 시가·종가, 발표 여부, 발표 직후 MP1·1년물 OIS 변화(bp) |
| `fomc_event_rates.csv` | 85 × 24 | 회의별 정책금리 목표범위와 중간값 변화(bp), 해당 회의의 거시 자료 |

## 열 이름과 단위 찾기

[설명변수 사전](docs/feature_dictionary.csv)의 ‘논문기호’, ‘데이터열’, ‘계산방법과_가용시점’에서 선행연구 126개 항목을 확인할 수 있다. [공개자료 보완내역](docs/public_data_updates.csv)에는 자료를 보완하거나 대용지표를 만든 방법과 출처가 있다. [변수 산출방법](docs/feature_calculation_methods.txt)과 [공개자료 보완 안내](docs/public_data_supplement_guide.txt)에는 기존 프로젝트의 원래 파일명이 나온다. 거래일 및 발표 예정일을 대조할 때는 [일정 출처](docs/announcement_calendar_sources.csv)를 참고한다.

기본·전체·완전관측 파일의 날짜 열은 `미국 거래일`, 발표 충격 파일은 `date`, 회의별 금리 파일은 `event_date`이다. 회의별 파일을 일별 파일에 연결할 때는 날짜를 기준으로 왼쪽 결합하면 2,691거래일을 유지할 수 있다. `target_midpoint_change_bp`는 실제 목표금리 변경폭이며 `mp1_bp`와 `ois1y_bp`는 발표 전후 시장금리 변화다. 1bp는 0.01%포인트다. 발표일 전용 열에서 빈칸은 비발표일 등 관측값이 없는 날을 뜻한다. 수치 0은 관측된 변화가 0인 경우다.

60열에는 날짜, 가격 수준, 발표일 표시와 같은 열도 포함된다. 다음 거래일 수익률을 예측할 때는 모델에 사용할 설명변수를 정하고 사전에서 각 변수의 이용 가능 시점을 확인한다. 두 모형은 동일한 거래일과 동일한 목표수익률로 비교한다.

## 이전 실험 · TGNS로 SPY 수익률 예측

[train_tgns.py](train_tgns.py)는 미국 장 마감 시점까지의 최근 60거래일을 입력으로 받아 다음 거래일 SPY 조정 종가 기준 로그수익률을 예측한다. 보고서의 수익률은 `100 × log(다음 종가 / 당일 종가)` 단위다.

Python 3.12 환경을 준비한다. 이 작업공간에 `.venv`가 있으면 처음 두 줄을 건너뛴다.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train_tgns.py
```

- `--model temporal`은 시장 상태 6개와 FOMC 정보 3개를 쓰는 Conv1D·Transformer 기준모형이다. 기본값인 `--model tgns`는 SPY, 러셀 2000, 닛케이 225, 항셍, 상하이종합을 노드로 사용한다. 노드별 수익률과 변동성을 시간 인코더에 넣고, 미국·아시아 그룹의 CGA와 전 노드 SGA를 거쳐 SPY를 예측한다. 자산별 관측 공백은 어텐션 마스크로 처리한다.
- `--features all`은 시장 정보만 쓰는 모형, 발표 여부까지 쓰는 모형, MP1·1년물 OIS까지 쓰는 모형을 같은 날짜에서 비교한다. 두 구조를 모두 비교하려면 `--model both --features all`을 사용한다.
- 기본 분할은 목표일 기준 학습(~2022년), 검증(2023~2024년), 시험(2025년 이후)이다. 입력 정규화는 학습 구간에서 계산하고, 검증 전체 MAE가 가장 낮았던 모델로 시험을 평가한다.
- 손실은 Huber다. `--fomc-weight 2`는 발표일 장 마감에서 시작하는 예측의 학습 손실에 2배 가중치를 준다. 조감도의 128채널 설정은 `--width 128`로 선택한다. 기본값은 CPU 실행을 고려한 64채널이다.

실행마다 `runs/` 아래에 체크포인트, 검증·시험 예측 CSV, 전체 및 발표일 MAE·RMSE를 담은 JSON을 저장한다. 예측 CSV의 `regular_fomc`는 목표일이 아니라 **예측을 시작한 날**의 발표 여부다.

## 시장 Ridge와 FOMC 보정 비교

[fomc_residual_experiment.py](fomc_residual_experiment.py)는 시장 Ridge, 발표일 상수 보정, 발표일 MP1·1년물 OIS 보정을 같은 날짜에서 비교한다.

```sh
.venv/bin/python fomc_residual_experiment.py
```

- 2018년부터 대상일 이전에 실현된 수익률로 시장 Ridge를 매 거래일 다시 적합한다. 발표일 보정은 그 시점에 생성했던 시장 예측과 이후 실현 수익률의 차이로 학습한다. 시장·발표 보정의 Ridge 계수는 각각 10으로 고정했다.
- 평가는 목표일 기준 2020년부터 시작한다. 종가→종가를 주 타깃으로 두고, 당일 종가→다음 거래일 시가인 야간 수익률과 다음 거래일 시가→종가인 장중 수익률도 계산한다.
- `runs/fomc-ridge-*/`의 `predictions.csv`에 날짜별 예측과 그 시점의 학습 표본 수를 저장한다. `comparison.csv`에는 전체·발표일 MAE와 RMSE, 시장 Ridge 대비 MAE 차이, 연도별 결과가 들어 있다. `prior_test`는 이전 실험과 같은 2025년 이후 날짜에 대한 결과다. 여기에서도 매 거래일 자료가 확정될 때마다 재학습한다.

## LightGBM으로 기존 결과 비교

[lightgbm_experiment.py](lightgbm_experiment.py)는 기존 시장 피처 6개와 종가→종가 SPY 로그수익률을 사용한다. 시장 정보만 사용하는 모델, 발표 여부를 추가한 모델, MP1·OIS까지 추가한 모델을 비교한다. 시장 LightGBM의 과거 워크포워드 잔차에 발표일 상수 보정과 MP1·OIS Ridge 보정을 적용한 결과도 함께 저장한다.

```sh
.venv/bin/python -m pip install -r requirements.txt
if [ -d .venv/lightgbm-runtime ]; then
  export DYLD_LIBRARY_PATH="$PWD/.venv/lightgbm-runtime${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
.venv/bin/python -u lightgbm_experiment.py \
  --ridge-run runs/fomc-ridge.H8plYK \
  --baseline-run runs/baseline-comparison.sxEYsm \
  --tgns-run runs/20261127T033114347183Z/tgns-surprises
```

macOS에서 OpenMP를 별도 경로에 설치했다면 해당 경로를 `DYLD_LIBRARY_PATH`에 추가한다. [LightGBM 설치 안내](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)

- `walk_forward`는 2020년 이후 각 예측 날짜까지 실현된 타깃으로 재학습하고, 기존 시장 Ridge 및 FOMC 보정과 비교한다.
- `fixed`는 목표일 기준 2022년 말까지 학습한 모델로 2025년 이후를 예측하고, 같은 날의 기존 OLS·Transformer·TGNS 결과와 비교한다.
- 두 실험은 MAE 목적함수, 깊이 3, 리프 최대 4개, 리프 최소 40개 관측, 학습률 0.03, 120라운드를 사용한다. `comparison.csv`의 `mae_delta_pct`는 각 실험의 시장 Ridge 또는 시장 OLS 대비 MAE 차이다.

## FOMC 발표 임베딩과 MultiheadAttention

[train_fomc_attention.py](train_fomc_attention.py)는 당일 장 마감에 알고 있는 발표 정보를 임베딩으로 바꿔 [MultiheadAttention 모델](fomc_attention_model.py)의 쿼리에 더한다. 이 쿼리로 최근 60거래일의 시장 피처 6개를 읽어 다음 거래일 SPY 종가→종가 수익률을 예측한다. FOMC 실제 목표금리 중간값 변경폭과 발표 전후 MP1·1년물 OIS 변화량은 각각 bp 단위다. 비발표일에는 이벤트 임베딩이 0이며 발표 여부 입력을 통해 금리 동결과 구분한다.

```sh
.venv/bin/python -u train_fomc_attention.py --reference-dir runs/lightgbm.Krmwy8
```

- 입력 비교는 시장 정보만, 발표 여부, 실제 변경폭, MP1·OIS, 실제 변경폭과 MP1·OIS를 모두 사용하는 다섯 가지다. 발표값을 모두 쓰는 예측층 결합 방식도 학습해 쿼리 조건화와 비교한다.
- 기본 고정 테스트는 2022년까지 학습, 2023~2024년 검증, 2025년 이후 평가다. 시장 Ridge도 같은 학습 구간으로 고정한다. 연도별 확장 테스트는 2020년부터 각 시험연도의 직전 연도로 검증하고 그 이전 자료로 학습한다. 연도별 비교표의 기존 워크포워드 Ridge와 LightGBM은 같은 날짜에서 매일 재학습한 결과다.
- 발표값과 시장 변수는 각 학습 구간의 통계로 스케일링한다. 학습 중 발표일 예측에 Huber 손실 가중치 2를 적용하고, 검증 전체 MAE가 가장 낮은 에폭을 선택한다. 비교표에는 세 시드의 날짜별 예측을 평균한 결과가 들어간다.
- `--protocol annual`은 연도별 확장 테스트, `--protocol both`는 두 테스트를 모두 실행한다. 기본 출력은 `runs/fomc-attention-*/` 아래에 저장되며 `comparison.csv`에는 전체·발표일·비발표일 MAE와 RMSE가, `experiment.json`에는 분할별 표본 수와 시드별 성능이 들어 있다.

## 공표 당시 거시지표 추가 실험

[macro_experiment.py](macro_experiment.py)는 기존 SPY 다음 거래일 종가 수익률 예측에 아래 지표를 추가한다. [ALFRED 공표본 아카이브](https://alfred.stlouisfed.org/help/downloaddata)를 `data/macro_alfred/`에 저장한다. 미국 장 마감 예측 날짜보다 엄격히 이전인 최신 공표본을 쓰며, 변화율의 분자와 분모는 같은 공표본에서 가져온다.

| ALFRED 계열 | 피처 |
|---|---|
| UNRATE | 실업률 수준 |
| PAYEMS | 비농업 고용 전월 대비 증가율 |
| CPIAUCNS | 비계절조정 전체 CPI 전년 동월 대비 상승률 |
| INDPRO | 산업생산 전년 동월 대비 증가율 |

```sh
.venv/bin/python -u macro_experiment.py --download
```

- OLS·WLS·Ridge·LightGBM은 시장 피처만 사용한 모형과 거시지표를 추가한 모형, FOMC 여부·MP1·OIS를 공통으로 사용한 두 모형을 비교한다. OLS는 지표별 추가 실험과 FOMC 여부와의 상호작용도 포함한다. 확장 워크포워드는 목표일 2020년부터 매일 재학습한다.
- Conv1D·Transformer, TGNS, MultiheadAttention은 같은 구조와 초기화에서 FOMC 피처와 60일 시장 이력에 60일 거시 이력을 추가하는 효과를 비교한다. Temporal과 TGNS는 폭 24를 사용한다. 2022년 말까지 학습하고, 2023~2024년 전체 MAE로 에폭을 선택해 2025년 이후를 평가한다. MultiheadAttention은 이전 실험처럼 실제 목표금리 변경폭도 FOMC 쿼리의 입력으로 쓴다.
- 결과 폴더의 `macro_inputs.csv`는 날짜별 관측월과 공표본 날짜, `comparison.csv`는 MAE·RMSE와 SPY 날짜 순위 기준 Rank IC를 담는다. 추론 비교용 발표일 MAE 차이 구간은 연속 4회 발표를 한 블록으로 재표집한 탐색적 구간이다. 기존 macOS LightGBM 런타임 디렉터리가 있으면 전체 실행에서 트리 프로세스에만 적용한다.
- `--lightgbm-reference runs/lightgbm.Krmwy8`을 추가하면 기존 시장 LightGBM과 FOMC LightGBM의 워크포워드 예측을 대조 후 재사용한다. 거시 피처를 추가한 두 LightGBM과 고정 테스트 모형들은 다시 학습한다.

시장 OLS, 0 수익률, 전체 과거평균, 발표일 조건부 과거평균만 비교하려면 아래 명령을 실행한다. 고정 테스트는 2022년 말까지의 평균을 사용하고, 워크포워드는 예측 당일 종가까지 실현된 수익률을 매일 반영한다. 조건부 평균은 FOMC 발표일 예측에 과거 발표일 이후의 수익률을 사용하고, 다른 날에는 전체 과거평균을 사용한다. 결과는 `runs/historical-mean-*/baselines_comparison.csv`에 저장한다.

```sh
.venv/bin/python -u macro_experiment.py --engine baselines
```

## 시간 가변 회귀계수와 그래프 어텐션

[train_dynamic_linear.py](train_dynamic_linear.py)는 과거 59거래일의 시장 이력에서 피처별 어텐션 쿼리 6개로 가변 회귀계수를 구한다. 당일 표준화 시장 피처와 계수의 내적에 고정 OLS 절편을 더해 다음 거래일 종가 수익률을 예측한다. 가변 계수는 학습 구간의 OLS 계수에서 시작하며, 피처당 조정값을 ±0.10%p 이내로 제한한다.

거시 노드는 기존 데이터의 월평균 3개월물 국채금리 `huh_tbl`과 ALFRED 공표본에서 정렬한 실업률·고용·CPI·산업생산이다. 어텐션 그래프는 각 거시 노드를 시장 피처의 계수 노드에 연결한다. 2022년 말까지 학습하고, 2023~2024년 전체 MAE로 에폭을 선택해 2025년 이후에 평가한다. 시장 이력만 입력한 모델, 같은 거시 정보를 일반 신경망으로 연결한 모델, 그래프 모델을 세 시드로 학습한다.

```sh
.venv/bin/python -u train_dynamic_linear.py
```

실행 폴더의 `dynamic_comparison.csv`는 과거평균·OLS·Ridge를 포함한 비교표다. `coefficients.csv`는 테스트 날짜별 표준화 피처 계수이며, 정규화 통계는 `experiment.json`에 저장한다.

## 거시 발표일과 미국 국채금리 패널

`spy_macro_event_panel.csv`는 기존 시장 피처 6개와 FOMC 피처에 CPI·PPI·근원 PCE·고용보고서·산업생산·소매판매의 발표 여부와 첫 공표값을 붙인 거래일별 파일이다. `forecast_date`는 미국 장 마감일, `target_date`는 다음 거래일, `target_spy_logret_pct`는 두 조정 종가 사이의 로그수익률에 100을 곱한 값이다. 마지막 거래일의 타깃은 공란이다.

- `macro_release_events.csv`는 지표와 관측월별 최초 ALFRED 공표본 날짜, 그 공표본의 지수·수준, 같은 공표본에서 계산한 전월비·전년비·고용 증감을 기록한다. SPY 휴장일의 발표는 이 파일에서 날짜와 값을 볼 수 있다. 한 발표에서 여러 관측월의 값이 처음 공개되면 거래일 패널에는 가장 최근 관측월을 쓴다. 발표일 열은 ALFRED 최초 빈티지 날짜이며, 시장 예상치 자료는 별도다.
- 국채금리는 [미 재무부 일별 수익률곡선](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics) 기준 3개월·2년·10년 만기의 연율 수익률과 10년–2년, 10년–3개월 금리차다. 예측일보다 앞선 최신 관측을 연결하고, 변화폭은 직전 두 국채 관측치 차이를 bp로 기록한다. `treasury_observation_date`와 `treasury_age_calendar_days`에서 적용 시점을 확인할 수 있다.
- 비발표일의 수치 피처와 비교 관측이 빠진 공표값은 공란이다. 발표 타입별 표본을 비교할 때는 해당 `*_release` 플래그와 유효한 `target_date`를 사용한다. 서로 다른 발표가 같은 날에 있으면 각 플래그는 1이며, 거래일 행은 한 줄이다. [출처 및 표본 수](data/macro_event_metadata.json)

```sh
.venv/bin/python -u build_macro_event_data.py
```

### 지표별 OLS와 LightGBM 비교

[run_macro_event_comparison.py](run_macro_event_comparison.py)는 시장 피처 6개에 거시 발표 숫자 하나와 해당 발표 플래그를 추가해 OLS·Ridge·LightGBM을 비교한다. 발표일 결측이 있는 헤드라인·근원 CPI 전월비 두 열을 제외한다. 국채금리 실험은 관측값 하나를 추가하고 전체 거래일을 평가한다. FOMC 기준 비교에서는 기존 MP1·OIS를 사용한다.

2020년 이후 확장 평가에서는 목표 수익률의 월이 바뀔 때 첫 예측일 종가까지 확정된 타깃으로 공통 재학습한다. 고정 테스트에서는 2022년 말까지 학습한 뒤 2025년 이후를 평가한다. 기존 LightGBM 설정과 리프 최소 표본을 15로 낮춘 설정을 함께 보고한다.

```sh
if [ -d .venv/lightgbm-runtime ]; then
  export DYLD_LIBRARY_PATH="$PWD/.venv/lightgbm-runtime${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
.venv/bin/python -u run_macro_event_comparison.py
```

`comparison.csv`에는 동일 구간의 과거평균·시장 모델, 지표별 MAE·RMSE·Rank IC, 날짜를 짝지어 계산한 LightGBM과 OLS의 MAE 차이가 있다. `isolated_release`는 패널의 다른 발표가 겹치지 않은 날의 결과다. `experiment.json`에는 두 트리 설정별로 추가 피처나 발표 플래그를 실제 분기에 사용한 학습 횟수가 있다.

### 거시 발표 지표 조합 탐색

[run_macro_subset_search.py](run_macro_subset_search.py)는 시장 피처 6개를 유지하고, 기존 FOMC MP1·OIS 묶음과 결측이 없는 거시 발표 지표 7개의 총 256개 조합을 OLS와 기존 설정의 LightGBM으로 비교한다. 조합마다 동일한 발표일의 SPY 다음 거래일 수익률을 채점한다. 신규고용과 실업률을 함께 넣으면 고용보고서 플래그를 한 번만 사용한다.

2020~2024년은 연도별 첫 예측일 이전에 실현된 수익률로 학습하는 확장 검증이다. 검증 발표일의 최저 MAE·최고 표본외 R² 조합과 한 개·두 개 제외에서 MAE가 가장 낮은 조합을 선택한다. 후보를 고정하고 2024년 말까지 재학습해 2025년 이후에서 평가한다. 표본외 R²의 기준선은 각 학습 구간의 과거평균 예측이다.

```sh
if [ -d .venv/lightgbm-runtime ]; then
  export DYLD_LIBRARY_PATH="$PWD/.venv/lightgbm-runtime${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
.venv/bin/python -u run_macro_subset_search.py
```

`validation_combinations.csv`는 전체 조합 순위, `ablations.csv`는 한 개 및 두 개 제외 비교, `test_comparison.csv`는 선택된 조합과 기준선의 고정 테스트 결과다. `test_predictions.csv`에는 선택 조합의 날짜별 예측과 과거평균을 저장한다.

같은 분할에서 WLS·Ridge 전수 탐색을 실행하려면 위 스크립트에 `--models wls ridge`를 추가한다. WLS의 FOMC 가중치는 2, Ridge의 정규화 계수는 10이다.

[run_macro_subset_followup.py](run_macro_subset_followup.py)는 시장 피처 기준선, 지표 8개 전체, 기존 검증 후보 3개를 OLS·WLS·Ridge·LightGBM, Conv1D·Transformer, TGNS, MultiheadAttention, 가변계수 그래프로 비교한다. 후보는 기존 조합 탐색의 메타데이터에서 읽으며 원본 데이터 해시를 대조한다. 모든 모델을 2022년 말까지 학습한다. 신경망은 2023~2024년 전체 MAE로 에폭을 고르고, 2025년 이후의 동일한 날짜에서 평가한다. 기본 신경망 설정은 20거래일, 폭 16, 시드 2026, 최대 5에폭이다.

```sh
.venv/bin/python -u run_macro_subset_followup.py --reference-run runs/macro-subsets.fVcjP3
```

결과 폴더의 `comparison.csv`는 발표일 및 전체 기간 MAE·RMSE·Rank IC·표본외 R²와 각 모델의 시장 피처 기준선 대비 MAE 차이를 담는다. macOS에서는 LightGBM과 PyTorch를 별도 프로세스에서 실행한다.
