# 스트리밍 알고리즘 구현 및 정확도·메모리 트레이드오프 분석 (MovieLens 1M)

빅데이터분석 [과제4]. Bloom Filter, Count-Min Sketch, HyperLogLog, Reservoir Sampling 을
표준 라이브러리만으로 직접 구현하고, MovieLens 1M 평점 로그(1,000,209행)를 한 줄씩 스트림으로 읽으며
정확한 방법(set / dict / list)과 정확도·메모리·처리 시간을 비교한다.

## 실행

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && curl -L -o data/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip -q data/ml-1m.zip -d data        # data/ml-1m/ratings.dat (약 25MB)
.venv/bin/python sketches.py           # 알고리즘 자체 검증만 (수 초)
.venv/bin/python main.py               # 전체 실험 → results/*.csv, figures/*.png (약 5분)
.venv/bin/python build_report.py 과제4_2243083_박재현.pdf   # report.md → PDF (Chrome 필요)
```

해시와 난수 시드를 고정했으므로 정확도·메모리 수치는 다시 실행해도 같다. 처리 시간은 실행할 때마다 조금씩 달라진다.
데이터는 GroupLens 의 이용 조건상 재배포하지 않으므로 저장소에 넣지 않았다(`data/` 는 `.gitignore`).

## 구성

| 경로 | 내용 |
|---|---|
| `sketches.py` | 알고리즘 4종 구현(`hashlib`, `array`, `struct`, `random` 만 사용)과 자체 검증 `self_test()` |
| `dataset.py` | `ratings.dat` 를 한 줄씩 읽는 `stream()`, 정답을 만드는 `GroundTruth` |
| `experiments.py` | 알고리즘을 실행해 정답과 비교하는 함수, 기본 실험 |
| `sweeps.py` | 파라미터 비교 실험 |
| `plots.py` | `results/*.csv` 로 그림 6장 그리기 (`python plots.py` 로 그림만 다시 그릴 수 있음) |
| `main.py` | 위 단계를 순서대로 실행 |
| `build_report.py` | `report.md` 를 HTML 로 바꾸고 Chrome 으로 PDF 를 만든다 |
| `report.md` | 보고서 원본. 표와 수치는 `results/*.csv` 의 값을 옮겨 적은 것이다 |
| `results/` | 실험 결과 CSV |
| `figures/` | 그림 6장 |

그림의 한글 폰트는 macOS 의 AppleGothic 을 사용한다(다른 OS 에서는 `plots.py` 의 `font.family` 를 바꿔야 한다).
