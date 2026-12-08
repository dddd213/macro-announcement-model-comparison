# FOMC와 거시 발표 정보로 SPY 수익률 예측

미국 장 마감까지 관측한 시장 변수와 발표 정보를 이용해 다음 거래일 SPY 조정 종가까지의 로그수익률을 예측했다. 2016년 1월 4일~2026년 9월 16일의 2,691거래일을 분석했다. FOMC 정례회의에서 시작해 거시 발표를 추가하고, 최근 20거래일의 공통 입력을 OLS, LightGBM, Conv1D·Transformer에 제공했다.

## 주요 결과

시험 구간의 전체 427거래일 중 통합 발표일 116개의 RMSE(%p)다. 어텐션의 RMSE는 세 시드에서 각각 계산한 뒤 평균했다. [공통 입력 비교](results/common_inputs.csv) · [선택 조합의 시험 결과](results/selected_test.csv)

| 입력 | OLS | LightGBM | Conv1D·Transformer |
| --- | ---: | ---: | ---: |
| 시장 변수만 | 0.8978 | 0.8392 | 0.8223 |
| 20일의 발표 여부와 값 추가 | 1.0208 | 0.8436 | 0.8234 |
| 실업률·산업생산·소매판매 추가 | 0.9650 | 0.8436 | 0.8308 |

8개 발표 정보 묶음의 256개 조합을 탐색한 뒤, 2023~2024년 검증에서 실업률·산업생산·소매판매 조합을 골랐다. 해당 조합에서 LightGBM과 어텐션의 시험 RMSE는 OLS보다 낮았다. 어텐션에 발표 정보를 추가했을 때 같은 구조의 시장 기준선 대비 시험 RMSE는 0.0085%p 높았고, 짝지은 95% 구간은 [−0.0081, +0.0248]%p였다. 초기 시험의 정례 FOMC 13회 비교에서도 개선 근거를 확보하지 못했다. 2025년 이후 시험 구간은 앞선 실험에서도 사용했으므로 결과는 탐색적으로 해석한다. [짝지은 검정](results/paired_tests.csv) · [연구 흐름과 중간 결과](SPY_FOMC_데이터셋/docs/FOMC_연구_정리.md)

## 저장소 구성

| 위치 | 내용 |
| --- | --- |
| [SPY_FOMC_데이터셋](SPY_FOMC_데이터셋) | 데이터 전처리, 모형 학습, 조합 탐색, 검정 코드 |
| [results](results) | 주요 실험의 집계 결과와 설정 |
| [금리변화폭 그래프](FOMC_금리변화폭_그래프_예비실험), [10헤드 과거평균](FOMC_10헤드_과거평균_실험), [발표일 잔차 어텐션](FOMC_발표일_잔차어텐션_실험) | 실제 목표금리 변경폭과 발표일 잔차 보정 예비실험 |
| [시간축·변수축 10헤드](SPY_시간축_변수축_10헤드_실험), [과거평균 제외](SPY_시간축_변수축_10헤드_과거평균제외), [MP1·OIS 야간·장중](SPY_FOMC_MP1_OIS_야간장중_실험) | 어텐션 구조와 입력 비교, 야간·장중 수익률 분해 |

## 재현

Python 3.12 환경을 만든 뒤, 보관한 입력 CSV 세 개를 [데이터 안내](SPY_FOMC_데이터셋/data/README.md)에 따라 `SPY_FOMC_데이터셋/data/`에 둔다. 집계 결과는 저장소에서 바로 확인할 수 있다. 공급자 시세가 포함된 입력과 일별 예측은 로컬 보관본을 사용한다.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r SPY_FOMC_데이터셋/requirements.txt

cd SPY_FOMC_데이터셋
python run_model_comparison.py --output-dir runs/reproduction-common
python run_attention_subset_search.py --output-dir runs/reproduction-subsets
python run_model_significance.py \
  runs/reproduction-common runs/reproduction-subsets runs/reproduction-paired-tests.csv
```

macOS에서 LightGBM을 실행하려면 OpenMP 런타임이 필요할 수 있다. [LightGBM 설치 안내](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)

초기 FOMC 시험의 검정을 다시 계산하려면 `run_model_significance.py`에 `--early-predictions`와 해당 실행의 `fixed_predictions.csv` 경로를 추가한다. [이전 실험의 실행 방법](SPY_FOMC_데이터셋/README.md)
