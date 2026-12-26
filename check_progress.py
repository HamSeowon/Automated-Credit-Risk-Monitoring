from pathlib import Path

STEPS = [
    ("1-1 데이터 다운로드", "data/raw"),
    ("1-3 컬럼 리스트", "src/columns.py"),
    ("1-4 데이터 불러오기", "data/processed/orig_2005_2020.parquet"),
    ("2단계 라벨/전처리", "data/processed/train.parquet"),
    ("3단계 PD 모델", "models/pd_model.pkl"),
    ("3단계 기준 데이터", "data/processed/baseline.parquet"),
    ("4단계 PSI 함수", "src/psi.py"),
    ("5단계 월별 집계", "results/monthly_bins.json"),
    ("5단계 모니터링 결과", "results/monthly_metrics.csv"),
    ("6단계 거시경제", "results/macro.csv"),
    ("8단계 자동 실행", ".github/workflows/monitor.yml"),
]

for name, path in STEPS:
    p = Path(path)
    done = p.exists() and (p.is_file() or any(p.iterdir()))
    print(f"{'✅' if done else '⬜'} {name}  ({path})")