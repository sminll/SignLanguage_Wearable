# subject3 아프다·교통사고 전처리

`training-data-raw`의 고정 커밋 `b041d2506fe339dd12f44ab29428e3e4d56bed6d`에서 subject3의 실제 양손 XIAO 학습 회차를 선택했다. 아프다 3회, 교통사고 40회, 합계 43회이며 기존 코드의 품질 검사 탈락은 0회다. 이전 삼키다·아니다·상처 결과는 수정하지 않았다. 이 스냅샷에는 이후 업로드가 자동으로 반영되지 않는다.

- `sensor-data/processed/`: 회차별 중력 기준 방향 보정 CSV. FSR 및 원본 식별 정보는 유지한다.
- `features/gravity_features.csv`: 왼손 266개 + 오른손 266개 특징. 교차검증에서는 학습 구간에서만 표준화를 학습해야 한다.
- `features/app_standardized_features.csv`: 기존 앱의 725회 전체 학습 기준을 적용한 특징. 배포 앱 기준 재현용이며 독립 검증용이 아니다.
- `data_manifest.csv`: 원본 경로, SHA-256, 세션과 회차.
- `quality_checks.csv`: 손별 샘플·시간 간격·IMU 상태 및 중력 기준.
- `snapshot_info.json`, `verification.json`: 기준 커밋, 설정 및 검사 결과.
- `run_preprocessing.py`: 기존 `preprocessing/sign_gravity_model.py`의 검사와 특징 함수를 사용하는 별도 실행 코드. 원본 결과 덮어쓰기를 막으므로 새 결과 폴더에서 실행한다.

전처리만 수행했고 학습이나 정확도 측정은 하지 않았다. 아프다는 3회여서 다른 수어와 회차 수 차이가 크며, 현재 자료만으로 새 사용자에 대한 성능을 판단할 수 없다.
