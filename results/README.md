# 주요 실험 결과

## 최종 공통 입력 비교와 조합 탐색

| 파일 | 내용 |
| --- | --- |
| [common_inputs.csv](common_inputs.csv) · [common_setup.json](common_setup.json) | OLS, LightGBM, Conv1D·Transformer의 공통 20거래일 입력 비교와 학습 설정 |
| [validation_256.csv](validation_256.csv) · [validation_finalists.csv](validation_finalists.csv) | 어텐션 256개 조합의 최초 검증과 후보 9개의 세 시드 재평가 |
| [selected_test.csv](selected_test.csv) · [subset_setup.json](subset_setup.json) | 검증에서 고른 조합, 시장 기준선, 전체 발표 정보, 앞선 탐색 후보의 시험 평가와 입력 해시 |
| [paired_tests.csv](paired_tests.csv) | 같은 날짜에서 계산한 RMSE 차이, 95% 구간, p값 |

입력 비교표에서는 `split=test`와 `subset=release`로 최종 발표일 평가를 찾을 수 있다. 조합 시험표의 `mask=0`은 시장 기준선, `mask=255`는 8개 발표 정보 전체, `mask=224`는 검증에서 고른 실업률·산업생산·소매판매다. 세 시드 결과는 시드별 지표를 평균했다.

## 이전 실험

- 정례 FOMC 발표를 평가한 [초기 모형 비교](early_fomc.csv), [OLS·WLS 기준선](ols_wls_baselines.csv), [Ridge 잔차 보정](ridge_shocks.csv). 기준선 표는 [비교 코드](../SPY_FOMC_데이터셋/compare_baselines.py)로 계산했다.
- 당일 발표 변수를 사용한 [OLS·LightGBM 조합 설정](ols_lightgbm_subset_setup.json), [WLS·Ridge 조합 설정](wls_ridge_subset_setup.json), [선정 조합 시험](ols_lightgbm_subset_test.csv), [모형별 후속 비교](same_day_model_followup.csv).
- 20거래일 입력에서 PPI·근원 PCE·실업률·소매판매를 다룬 [중간 탐색 결과](exploratory_subset_scores.csv). [연구 기록](../SPY_FOMC_데이터셋/docs/FOMC_연구_정리.md)
