"""Ground Truth 를 만들고 기본 실험을 실행한다: python main.py  (결과는 results/)"""
from pathlib import Path

import experiments
from dataset import RATINGS_FILE, GroundTruth
from sketches import self_test


def main():
    if not RATINGS_FILE.exists():
        raise SystemExit(f"{RATINGS_FILE} 가 없습니다. README 의 다운로드 명령을 먼저 실행하세요.")
    Path("results").mkdir(exist_ok=True)

    self_test()
    truth = GroundTruth()
    experiments.log(f"Ground Truth 완료: 레코드 {truth.n:,}개")
    experiments.basic_experiment(truth)


if __name__ == "__main__":
    main()
