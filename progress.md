2026-10-20  1-4 완료. 2005~2020 로딩 성공 (800k rows).
        다음: 2-2 라벨 만들기. Performance 파일 이름 확인 필요.

2026-10-30 부도 라벨 만들기

2027-01-01 Part 1의 변수 점검 노트북을 `notebooks/variable_check.ipynb`로 옮김 (결과: `results/variable_iv.csv`). requirements.txt에 duckdb 추가. 노트북은 다시 실행하지 않음.

        발견한 문제: `src/labelling.py`가 `loan_age <= 12`로 첫해 부도를 찾는데, loan_age는 대출 조건이 변경되면 다시 1부터 시작한다.
        몇 년 뒤의 부도까지 첫해 부도로 세게 된다. Part 1(2005~2024년 대출) 기준으로 5,618건이 8,616건으로 잡혔다.

        다음 (데이터가 있는 컴퓨터에서):
        - [ ] 라벨을 달력 기준(첫 납입월 = 1개월 차)으로 수정. Part 1의 `default_12m`과 같은 정의
        - [ ] labels -> clean -> train -> 월별 모니터링 순서로 다시 실행하고 AUC(현재 0.810)와 예측 부도율 비교
        - [ ] 라벨을 고친 뒤 변수 실험: orig_term 추가, IV가 거의 0인 4개(first_time_homebuyer, occupancy, orig_upb, loan_purpose) 제거
        - [ ] variable_check 노트북 재실행 (Part 1의 `loan_outcomes.parquet` 필요)
        - [ ] README 작성 (지금은 제목뿐)
