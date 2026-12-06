# [과제4] 스트리밍 알고리즘 구현 및 정확도·메모리 트레이드오프 분석

- 과목: 빅데이터분석 (천세진 교수님)
- 학번 / 이름: 2243083 / 박재현
- 소스코드: <https://github.com/proteinJ/streaming-algorithms-comparison>
- 구현 알고리즘: Bloom Filter, Count-Min Sketch, HyperLogLog, Reservoir Sampling
- 데이터셋: MovieLens 1M `ratings.dat` ({{val:dataset|항목=레코드 수 N|값}}행)

## 1. 데이터셋 설명

과제에서 추천한 **MovieLens 1M** (`https://files.grouplens.org/datasets/movielens/ml-1m.zip`)의 평점 로그 `ratings.dat` 를 사용했다. 한 줄이 "어떤 사용자가 어떤 영화에 평점을 줬다"는 사건 하나라서 클릭 로그와 비슷하게 다룰 수 있다.

- 형식: 텍스트 파일, 한 줄에 `UserID::MovieID::Rating::Timestamp` (예: `1::1193::5::978300760`)
- 크기: {{val:dataset|항목=레코드 수 N|값}}행, {{val:dataset|항목=파일 크기(MB)|값}}MB (조건인 100,000개 이상을 충족)
- 고유 사용자 {{val:dataset|항목=고유 사용자 수|값}}명, 고유 영화 {{val:dataset|항목=고유 영화 수|값}}개. 한 사용자는 한 영화에 평점을 한 번만 주기 때문에 (사용자, 영화) 쌍은 {{val:dataset|항목=레코드 수 N|값}}개가 전부 다르다.
- 영화별 평점 수는 한쪽으로 많이 치우쳐 있다. 가장 많은 영화가 {{val:dataset|항목=영화별 평점 수: 최대|값}}회, 중앙값은 {{val:dataset|항목=영화별 평점 수: 중앙값|값}}회이고 상위 10% 영화가 전체 평점의 {{val:dataset|항목=상위 10% 영화가 차지하는 평점 비율(%)|값}}% 를 차지한다.

파일은 한꺼번에 읽지 않고 아래 제너레이터로 한 줄씩 읽어서 알고리즘에 넘겼다. 각 알고리즘은 레코드를 한 번씩만 본다. 파일에 적힌 순서를 그대로 도착 순서로 봤다.

```python
def stream():
    """ratings.dat 를 한 줄씩 읽어 (userId, movieId, rating) 을 내보낸다."""
    with open(RATINGS_FILE, encoding="latin-1") as f:
        for line in f:
            user, movie, rating, _ = line.split("::")
            yield user, movie, int(rating)
```

이 로그에서 알고리즘마다 풀 문제를 하나씩 정했다.

| 알고리즘 | 문제 | 키 |
|---|---|---|
| Bloom Filter | 이 사용자가 이 영화를 이미 평가했는가? | `userId:movieId` 쌍 |
| Count-Min Sketch | 영화별 평점 수는? 가장 인기 있는 영화는? | `movieId` |
| HyperLogLog | 서로 다른 사용자·영화·쌍은 각각 몇 개인가? | `userId`, `movieId`, 쌍 |
| Reservoir Sampling | 표본만으로 평균 평점을 알 수 있는가? | 레코드 |

## 2. 선택한 알고리즘 개요

과제에 제시된 네 가지를 모두 구현했다. 넷 다 스트림이 아무리 길어져도 정해진 크기의 메모리만 쓰고, 그 대신 오차를 어느 정도 허용한다.

| 알고리즘 | 답하는 질문 | 자료구조 | 오차의 성격 | 이론 |
|---|---|---|---|---|
| Bloom Filter | 집합에 있는가 | 비트 m개, 해시 k개 | False Positive 만 있고 False Negative 는 없음 | FPR ≈ (1 − e^(−kn/m))^k, 최적 k = (m/n)·ln 2 |
| Count-Min Sketch | 몇 번 나왔는가 | 카운터 d × w 개 | 항상 실제 이상(과대추정) | 오차 ≤ εN (확률 1−δ), w = ⌈e/ε⌉, d = ⌈ln(1/δ)⌉ |
| HyperLogLog | 서로 다른 것이 몇 개인가 | 레지스터 m = 2^b 개 | 크게도 작게도 틀림 | 표준 오차 ≈ 1.04/√m |
| Reservoir Sampling | 대표 표본 k개 | 레코드 k개 | 표본 오차 | 모든 원소가 확률 k/n 으로 남음 |

- **Bloom Filter**: 원소를 넣을 때 해시 k개가 가리키는 비트를 1로 바꾼다. 조회할 때 k개 중 하나라도 0이면 확실히 없는 것이고, 전부 1이면 "있을 수도 있다"이다. 다른 원소들이 그 비트를 켜 놓았을 수 있어서 False Positive 가 생긴다.
- **Count-Min Sketch(CMS)**: 원소가 올 때마다 d개 행에서 해시가 가리키는 칸을 1씩 올리고, 조회할 때는 d개 칸 중 최솟값을 읽는다. 다른 원소와 칸이 겹치면 값이 커지기만 하므로 제일 작은 값이 실제에 가장 가깝다.
- **HyperLogLog(HLL)**: 해시값의 앞 b비트로 레지스터를 고르고, 나머지 비트에서 ρ = (앞쪽에 연속한 0의 개수 + 1) 을 구해 레지스터에 최댓값만 남긴다. 0이 길게 이어지는 해시는 드물기 때문에, 큰 ρ 를 봤다면 서로 다른 원소가 많이 지나갔다고 볼 수 있다. 추정값은 E = α·m² / Σ 2^(−M[j]) 이다.
- **Reservoir Sampling**: 처음 k개는 그대로 담고, 그 뒤 i번째 원소는 확률 k/i 로 뽑아서 저수지 안의 아무 자리와 바꾼다. 스트림 길이를 몰라도 끝에 가면 모든 원소가 같은 확률로 남는다.

## 3. 구현 방식

Python 3.11 로 구현했다. 알고리즘은 `sketches.py`, 스트림 읽기와 Ground Truth 는 `dataset.py`, 실험은 `experiments.py`(기본 실험)와 `sweeps.py`(파라미터 비교), 그림은 `plots.py` 에 나눠 두었다. 스케치 라이브러리는 쓰지 않았고 표준 라이브러리(`hashlib`, `array`, `struct`, `random`)만 사용했다. pandas 와 matplotlib 은 결과 표와 그림을 만드는 데만 썼다.

해시는 `hashlib` 의 BLAKE2b 를 썼다. 수업 코드처럼 행마다 `sha256(item + seed)` 를 따로 계산하면 원소 하나에 해시를 k번 계산해야 해서 느렸다. 그래서 해시를 한 번만 계산해 긴 다이제스트를 얻고, 32비트씩 잘라 k개의 해시값으로 썼다.

```python
def make_hasher(n, seed=0):
    """문자열을 받아 32비트 해시값 n개를 돌려주는 함수를 만든다.

    해시를 n번 계산하면 느려서, BLAKE2b 를 한 번만 계산하고 결과를 32비트씩 잘라 쓴다.
    """
    assert 1 <= n <= 16, "BLAKE2b 출력은 최대 64바이트라 32비트 해시는 16개까지"
    unpack, size, salt = struct.Struct(f"<{n}I").unpack, 4 * n, struct.pack("<Q", seed)
    return lambda item: unpack(blake2b(item.encode(), digest_size=size, salt=salt).digest())
```

#### Bloom Filter (비트 배열은 `bytearray`)

```python
def add(self, item):
    bits, m = self.bits, self.m
    for h in self._hash(item):
        i = h % m
        bits[i >> 3] |= 1 << (i & 7)

def __contains__(self, item):
    bits, m = self.bits, self.m
    for h in self._hash(item):
        i = h % m
        if not bits[i >> 3] >> (i & 7) & 1:
            return False  # 하나라도 0이면 확실히 없다
    return True
```

#### Count-Min Sketch (4바이트 카운터 d×w 개를 1차원 배열에 저장)

```python
def add(self, item, count=1):
    table, w, base = self.table, self.w, 0
    for h in self._hash(item):
        table[base + h % w] += count
        base += w
    self.n += count

def estimate(self, item):
    # 충돌이 나면 값이 커지기만 하므로 가장 작은 값이 실제에 가장 가깝다
    table, w = self.table, self.w
    return min(table[i * w + h % w] for i, h in enumerate(self._hash(item)))
```

#### HyperLogLog (레지스터 하나에 1바이트)

```python
def add_hash(self, h):
    j = h >> self.rest
    rest = h & ((1 << self.rest) - 1)
    rho = self.rest - rest.bit_length() + 1  # 선행 0 개수 + 1
    if rho > self.M[j]:
        self.M[j] = rho

def raw_estimate(self):
    """보정 전 추정값: alpha * m^2 / sum(2^-M[j])"""
    m = self.m
    alpha = _ALPHA[m] if m < 128 else 0.7213 / (1 + 1.079 / m)
    return alpha * m * m / sum(2.0 ** -x for x in self.M)

def estimate(self):
    E, m, V = self.raw_estimate(), self.m, self.M.count(0)
    if E <= 2.5 * m and V:  # 작은 범위 보정
        return m * math.log(m / V)
    return E
```

`estimate` 에서 추정값이 2.5m 이하이고 값이 0인 레지스터가 V개 남아 있으면 m·ln(m/V) 를 대신 쓴다(작은 범위 보정).

#### Reservoir Sampling

```python
def reservoir_sample(stream, k, rng=random):
    """스트림에서 표본 k개를 뽑는다. 끝났을 때 모든 원소가 같은 확률로 남는다."""
    reservoir = []
    for i, item in enumerate(stream):
        if i < k:
            reservoir.append(item)
        else:
            j = rng.randrange(i + 1)  # j < k 일 확률이 k/(i+1)
            if j < k:
                reservoir[j] = item
    return reservoir
```

구현이 맞는지는 수업 시간에 손으로 풀었던 예제로 확인했다(`python sketches.py`). Bloom Filter 는 m=10, k=2 에 12·23·34 를 넣는 예제에서 켜지는 비트가 {2, 3, 4, 5, 7} 인지, HyperLogLog 는 8비트 해시 실습 예제에서 M=[2, 3, 1, 2], 추정값 7.57 이 나오는지 확인했다. Count-Min Sketch 는 추정값이 실제값보다 작아지는 경우가 없는지, Reservoir 는 k=2, n=4 로 여러 번 돌렸을 때 원소마다 뽑히는 비율이 0.5 인지 봤다.

## 4. 실험 환경

| 항목 | 내용 |
|---|---|
| 하드웨어 | Apple M5 Pro, 메모리 48GB |
| 운영체제 | macOS 27.2 |
| 언어·라이브러리 | Python 3.11.15, pandas 3.1.2, matplotlib 3.11.2 |
| 실행 | `python main.py` 를 실행하면 결과 표(`results/`)와 그림(`figures/`)이 만들어진다. 약 5분 걸린다 |

- **정확도**는 전체 데이터를 저장해서 구한 정답(Ground Truth)과 비교했다.
- **메모리**는 자료구조 정의에서 계산한 크기와 `sys.getsizeof` 로 잰 값을 같이 적었다. 비교 대상인 set / dict / list 는 안에 든 문자열·정수 객체의 크기까지 더했다.
- **시간**은 스트림 전체를 처리하는 데 걸린 시간을 `time.perf_counter` 로 3번 재서 평균을 냈다. 파일을 읽는 시간도 포함된 값이라서, 아무 처리 없이 읽기만 했을 때의 시간도 같이 쟀다.

## 5. 파라미터 설정

### 5.1 Ground Truth

| 알고리즘 | Ground Truth | 비교 방법 |
|---|---|---|
| Bloom Filter | `set` 에 쌍을 저장 | 스트림 앞 절반({{val:basic_params||n_ins|,}}건)을 넣고 전체를 조회했다. 뒤 절반({{val:basic_params||n_neg|,}}건)은 넣은 적이 없는 쌍이므로, 이 중 "있음"으로 나온 비율이 False Positive Rate 다 |
| Count-Min Sketch | `dict` 로 센 영화별 평점 수 | 영화 {{val:dataset|항목=고유 영화 수|값}}개 각각에 대해 추정값 − 실제값 |
| HyperLogLog | `set` 의 크기 | 상대오차 = 추정값 / 실제값 − 1 |
| Reservoir Sampling | 전체를 `list` 에 넣고 `random.sample` 로 뽑은 표본, 전체 평균 평점 | 표본 평균과 전체 평균의 차이 |

### 5.2 기본 실험

이론식에 목표 오차를 넣어 파라미터를 정했다.

| 알고리즘 | 목표 | 파라미터 | 크기 |
|---|---|---|---|
| Bloom Filter | n = {{val:basic_params||n_ins|,}}, FPR 1% | m = {{val:basic_params||bloom_m|,}}비트 (원소당 {{val:basic_params||bloom_bits_per_item|.1f}}비트), k = {{val:basic_params||bloom_k}} | {{val:memory|알고리즘=Bloom Filter|이론_KB|.0f}}KB |
| Count-Min Sketch | ε = 0.001, δ = 0.01 | w = ⌈e/ε⌉ = {{val:basic_params||cms_w|,}}, d = ⌈ln(1/δ)⌉ = {{val:basic_params||cms_d}} | {{val:memory|알고리즘=Count-Min Sketch|이론_KB|.0f}}KB |
| HyperLogLog | 표준 오차 0.81% | b = {{val:basic_params||hll_b}}, m = {{val:basic_params||hll_m|,}} | 16KB |
| Reservoir Sampling | - | k = {{val:basic_params||res_k|,}} | 레코드 1만 개 |

### 5.3 파라미터 비교 실험

- Bloom Filter: 비트 배열 크기를 원소당 4, 8, 12, 16비트로, 해시 함수 개수 k 를 1~16 으로 바꿨다.
- Count-Min Sketch: width w 를 64 부터 16,384 까지 2배씩, depth d 를 1~8 로 바꿨다.
- HyperLogLog: 레지스터 개수 m 을 2^4 부터 2^16 까지 바꿨다.
- Reservoir Sampling: 표본 크기 k 를 100, 1,000, 10,000, 100,000 으로 바꿨다.

HLL 과 Reservoir 는 해시나 난수에 따라 결과가 매번 달라져서 한 번 실행한 값으로는 비교하기 어려웠다. 그래서 시드를 바꿔 가며 여러 번(HLL {{val:basic_params||hll_seeds}}번, Reservoir {{val:basic_params||res_seeds}}번) 실행하고 오차의 RMS(제곱해서 평균 낸 뒤 제곱근)를 구했다.

## 6. 정확도 비교 결과

### 6.1 기본 실험

| 알고리즘 | 지표 | 측정값 | 이론값 |
|---|---|---|---|
| Bloom Filter | False Positive Rate | {{val:accuracy|지표=False Positive Rate (%)|측정값|.2f}}% | {{val:accuracy|지표=False Positive Rate (%)|이론값|.2f}}% |
| Bloom Filter | False Negative | {{val:accuracy|지표=False Negative (건)|측정값}}건 | 0건 |
| Count-Min Sketch | 평균 절대오차 | {{val:accuracy|지표=평균 절대오차 (회)|측정값|.1f}}회 | 상한 εN ≈ {{val:basic_params||cms_bound|,.0f}}회 |
| Count-Min Sketch | 상위 20개 영화의 평균 상대오차 | {{val:accuracy|지표=상위 20개 영화의 평균 상대오차 (%)|측정값|.2f}}% | - |
| HyperLogLog | {{val:accuracy|지표~고유 사용자|지표}} | {{val:accuracy|지표~고유 사용자|측정값|.2f}}% | {{val:accuracy|지표~고유 사용자|이론값|.2f}}% |
| HyperLogLog | {{val:accuracy|지표~고유 영화|지표}} | {{val:accuracy|지표~고유 영화|측정값|.2f}}% | {{val:accuracy|지표~고유 영화|이론값|.2f}}% |
| HyperLogLog | {{val:accuracy|지표~고유 쌍|지표}} | {{val:accuracy|지표~고유 쌍|측정값|.2f}}% | {{val:accuracy|지표~고유 쌍|이론값|.2f}}% |
| Reservoir Sampling | 평균 평점 오차 | {{val:accuracy|지표=평균 평점 오차 (점)|측정값|.3f}}점 | 표준 오차 {{val:accuracy|지표=평균 평점 오차 (점)|이론값|.3f}}점 |

- Bloom Filter 는 넣지 않은 {{val:basic_params||n_neg|,}}건 중 {{val:basic_params||bloom_fp|,}}건을 "있음"이라고 답했다. 목표로 잡은 1% 와 거의 같다. 넣은 쌍을 "없음"이라고 한 경우는 없었다.
- Count-Min Sketch 는 영화의 {{val:basic_params||cms_exact_pct|.0f}}% 를 오차 없이 맞혔고 평균 오차는 {{val:accuracy|지표=평균 절대오차 (회)|측정값|.1f}}회였다. 이론이 보장하는 상한(약 1,000회)보다 훨씬 작게 나왔다.
- HyperLogLog 는 16KB 로 세 가지 개수를 모두 1% 안팎의 오차로 맞혔다.
- Reservoir Sampling 은 표본 1만 개의 평균이 {{val:basic_params||res_mean|.3f}}점으로 전체 평균 {{val:dataset|항목=평균 평점|값|.3f}}점과 거의 같았다.

### 6.2 Bloom Filter: 비트 배열 크기와 해시 함수 개수

![Bloom Filter 파라미터 실험](figures/fig1_bloom.png)

#### 측정 FPR (%) - 행: 해시 함수 개수 k, 열: 원소당 비트 수 m/n

{{pivot:bloom_sweep|k|c|fpr_pct|m/n = }}

- 측정값이 이론식 (1 − e^(−kn/m))^k 과 거의 그대로 맞았다(그림 왼쪽의 점선).
- k 는 많을수록 좋은 것이 아니었다. 원소당 8비트일 때 FPR 은 k=1 에서 {{val:bloom_sweep|c=8,k=1|fpr_pct|.1f}}%, k=6 에서 {{val:bloom_sweep|c=8,k=6|fpr_pct|.2f}}% 로 줄었다가 k=16 에서는 {{val:bloom_sweep|c=8,k=16|fpr_pct|.1f}}% 로 다시 늘었다. 가장 낮았던 k 는 원소당 4, 8, 12, 16비트에서 각각 3, 6, 8, 12 였고, 이론상 최적값 (m/n)·ln 2 = 2.8, 5.5, 8.3, 11.1 과 비슷하다.
- 해시를 많이 쓰면 원소 하나가 켜는 비트가 늘어나서 배열이 빨리 찬다. 원소당 8비트, k=16 일 때는 전체 비트의 {{val:bloom_sweep|c=8,k=16|fill_pct|.0f}}% 가 1이었다. 배열이 이렇게 차 있으면 없는 원소도 k개 비트가 전부 1로 보이기 쉽다.
- 메모리가 작을 때 k 를 크게 잡으면 특히 나빴다. 원소당 4비트에 k=16 이면 FPR 이 {{val:bloom_sweep|c=4,k=16|fpr_pct|.0f}}% 로, 해시를 하나만 쓴 경우({{val:bloom_sweep|c=4,k=1|fpr_pct|.0f}}%)보다도 나쁘다.

#### 최적 k 를 썼을 때 메모리와 FPR

{{table:bloom_memory|c=원소당 비트 m/n,k=k,mem_kb=메모리(KB),fpr_pct=측정 FPR(%),theory_fpr_pct=이론 FPR(%)}}

원소당 비트를 2개 늘릴 때마다 FPR 이 대략 1/2.6 로 줄었다. {{val:bloom_memory|c=4|mem_kb|.0f}}KB 에서 {{val:bloom_memory|c=4|fpr_pct|.1f}}% 였던 FPR 이 {{val:bloom_memory|c=10|mem_kb|.0f}}KB 에서는 {{val:bloom_memory|c=10|fpr_pct|.2f}}% 가 된다. 원소당 18비트 이상에서는 False Positive 가 100건도 안 나와서 측정값이 이론값과 조금 차이가 난다.

### 6.3 Count-Min Sketch: width 와 depth

![Count-Min Sketch 파라미터 실험](figures/fig2_cms.png)

#### 평균 절대오차 (회) - 행: width w, 열: depth d

{{pivot:cms_sweep|w|d|mean_abs_err|d = }}

(영화 하나의 평균 평점 수는 약 270회다.)

- 오차는 주로 w 로 결정됐다. d=1 일 때 w 를 2배로 하면 오차가 거의 정확히 절반이 됐다.
- d 를 늘리는 것도 효과가 있었는데, w 가 어느 정도 클 때만 그랬다. w=2,048 에서는 d 를 1, 2, 4, 8 로 늘리면 오차가 {{val:cms_sweep|w=2048,d=1|mean_abs_err|.0f}}, {{val:cms_sweep|w=2048,d=2|mean_abs_err|.0f}}, {{val:cms_sweep|w=2048,d=4|mean_abs_err|.0f}}, {{val:cms_sweep|w=2048,d=8|mean_abs_err|.0f}}회로 크게 줄었지만, w=64 에서는 d 를 8배로 늘려도 {{val:cms_sweep|w=64,d=1|mean_abs_err|,.0f}}회에서 {{val:cms_sweep|w=64,d=8|mean_abs_err|,.0f}}회로 조금밖에 안 줄었다. 영화가 3,706개인데 칸이 64개뿐이면 어느 행을 봐도 칸이 다 겹쳐 있어서 최솟값을 골라도 소용이 없는 것 같다.

#### 메모리가 같을 때 (카운터 4,096개 = 16KB)

{{table:cms_sweep|w=w,d=d,mean_abs_err=평균 절대오차(회),max_err=최대 오차(회),t_update=갱신 시간(초)|counters=4096}}

같은 16KB 를 쓰더라도 d=2 일 때가 가장 좋았고, d=8 은 d=1 보다 오차가 2배 컸다. 행을 늘리면 그만큼 폭이 줄어들기 때문이다. 메모리가 더 작을 때(4KB)는 d=1 이 가장 좋았고, 더 클 때(64KB)는 d=4 가 가장 좋았다(그림 오른쪽). 메모리가 넉넉해야 행을 늘리는 의미가 있다.

#### 빈도에 따른 오차 (기본 설정)

{{table:cms_by_freq|실제_빈도=실제 빈도,영화_수=영화 수,평균_절대오차=평균 절대오차(회),평균_상대오차_pct=평균 상대오차(%)}}

절대오차는 영화의 인기와 상관없이 12~19회로 비슷했다. 그래서 평점이 많은 영화는 상대오차가 1% 도 안 되지만 평점이 10회 미만인 영화는 몇 배씩 틀린다. CMS 는 많이 나온 항목의 빈도를 볼 때 쓰는 것이고, 드문 항목의 정확한 횟수를 알고 싶을 때는 맞지 않는다.

#### 인기 영화 Top-10

{{table:cms_top10|순위,영화,CMS_추정=CMS 추정(회),실제=실제(회),실제_순위=실제 순위}}

스트림을 읽으면서 CMS 추정값이 큰 영화 10개를 따로 기억해 두는 방식으로 구했다. 실제 Top-10 과 순서까지 같았다.

### 6.4 HyperLogLog: 레지스터 개수

![HyperLogLog 파라미터 실험](figures/fig3_hll.png)

#### 고유 (사용자, 영화) 쌍 수 추정 (실제 {{val:hll_sweep|target=pairs,b=14|true|,}}개, 시드 {{val:basic_params||hll_seeds}}개)

{{table:hll_sweep|b=b,m=레지스터 m,mem_kb=메모리(KB),rmse_pct=상대오차 RMS(%),theory_se_pct=이론 1.04/√m (%)|target=pairs}}

- 오차가 이론값 1.04/√m 근처에서 움직였다. m 을 4배로 늘려야 오차가 절반이 된다. 시드 {{val:basic_params||hll_seeds}}개로 구한 값이라 이론값과 딱 맞지는 않고 조금씩 위아래로 벗어난다.
- 사용자 수(6,040명)처럼 개수가 적은 대상을 큰 m 으로 세면 이론값보다 오차가 작았다(m=65,536 에서 {{val:hll_sweep|target=users,b=16|rmse_pct|.2f}}%). 레지스터가 원소보다 훨씬 많아서 빈 레지스터 수로 계산하는 작은 범위 보정이 적용된 경우다.
- 그림 오른쪽은 과제 안내에 있던 Flajolet–Martin 과 비교한 것이다. 해시 하나의 끝자리 0 개수만 보는 방식(추정값 2^R)은 시드에 따라 실제의 0.1배에서 수십 배까지 나와서 그대로는 쓰기 어려웠다. HLL 은 이것을 레지스터 여러 개로 나누고 조화 평균으로 합친 것인데, m=16 만 돼도 흩어지는 폭이 훨씬 줄어든다.

### 6.5 Reservoir Sampling: 표본 크기

![Reservoir Sampling 파라미터 실험](figures/fig4_reservoir.png)

{{table:reservoir_sweep|k=k,mem_kb=메모리(KB),rmse=평균 평점 RMSE(점),full_rmse=전체 데이터 표본의 RMSE(점),theory_se=이론 표준 오차(점)}}

- 스트림을 한 번 읽으면서 뽑은 표본의 오차가, 전체를 list 에 저장해 놓고 `random.sample` 로 뽑은 표본과 비슷했다. 전체를 저장하지 않아도 표본의 질은 같다는 뜻이다.
- 오차는 1/√k 로 줄어서, k 를 100배로 늘려야 오차가 1/10 이 된다.
- 표본이 스트림의 어느 위치에서 뽑혔는지 10구간으로 나눠 보면 구간마다 10% 정도로 고르게 나왔다(그림 오른쪽). 앞쪽이나 뒤쪽 레코드가 더 많이 뽑히지 않는다.
- 처음에는 20번만 반복했는데, k=100,000 의 오차가 이론값보다 40% 정도 크게 나와서 구현이 틀린 줄 알았다. 반복을 50번으로 늘리니 이론값 근처로 내려왔다. 반복 횟수가 적으면 RMSE 자체가 많이 흔들린다.

## 7. 메모리 사용량 비교 결과

![메모리와 처리량](figures/fig6_memory_time.png)

{{table:memory|알고리즘,자료구조,이론_KB=이론 크기(KB),실측_KB=실측(KB),Ground_Truth=Ground Truth,GT_KB=GT 실측(KB),절감_배수=절감(배)}}

- 이론 크기와 실측은 거의 같다. `bytearray` 와 `array` 는 값을 그대로 이어서 저장하기 때문에 차이는 객체 머리 정보 몇십 바이트뿐이다.
- set 은 쌍 하나를 저장하는 데 약 90바이트를 쓰는데 Bloom Filter 는 {{val:basic_params||bloom_bits_per_item|.1f}}비트면 된다.
- HyperLogLog 는 무엇을 세든 16KB 다. 그래서 대상이 클수록 차이가 커져서, 영화 수(3,706개)에서는 {{val:memory|알고리즘=HyperLogLog (영화)|절감_배수|.0f}}배, 쌍 수(100만 개)에서는 {{val:memory|알고리즘=HyperLogLog (쌍)|절감_배수|,.0f}}배 차이가 났다.
- Count-Min Sketch 는 {{val:memory|알고리즘=Count-Min Sketch|절감_배수|.0f}}배로 차이가 가장 작았다. 영화가 3,706개뿐이라 dict 로 정확히 세도 {{val:memory|알고리즘=Count-Min Sketch|GT_KB|.0f}}KB 밖에 안 든다. CMS 가 제일 쓸모 있을 줄 알았는데, 이 데이터에서는 그냥 dict 를 쓰는 것이 낫다. 키 종류가 훨씬 많은 데이터(검색어, URL 등)여야 CMS 의 장점이 드러날 것 같다.
- Reservoir Sampling 은 레코드를 그대로 저장하므로 절감 폭이 N/k 그대로다.

#### 메모리를 늘렸을 때 오차가 줄어드는 속도

| 알고리즘 | 메모리와 오차 | 측정 예 |
|---|---|---|
| Bloom Filter | 지수적으로 감소 | {{val:bloom_memory|c=8|mem_kb|.0f}}KB → {{val:bloom_memory|c=16|mem_kb|.0f}}KB (2배): FPR {{val:bloom_memory|c=8|fpr_pct|.2f}}% → {{val:bloom_memory|c=16|fpr_pct|.3f}}% |
| Count-Min Sketch | w 2배에 오차 절반 이하 | d=4, 16KB → 32KB (2배): 평균 오차 {{val:cms_sweep|w=1024,d=4|mean_abs_err|.0f}}회 → {{val:cms_sweep|w=2048,d=4|mean_abs_err|.0f}}회 |
| HyperLogLog | m 4배에 오차 절반 | 1KB → 64KB (64배): {{val:hll_sweep|target=pairs,b=10|rmse_pct|.2f}}% → {{val:hll_sweep|target=pairs,b=16|rmse_pct|.2f}}% |
| Reservoir Sampling | k 100배에 오차 1/10 | {{val:reservoir_sweep|k=1000|mem_kb|.0f}}KB → {{val:reservoir_sweep|k=100000|mem_kb|,.0f}}KB (100배): {{val:reservoir_sweep|k=1000|rmse|.4f}}점 → {{val:reservoir_sweep|k=100000|rmse|.4f}}점 |

## 8. 처리 시간 비교 결과

{{table:timing|구분,작업,건수,시간_s=시간 평균(초),표준편차_s=표준편차(초),처리량_건_per_s=처리량(건/초)}}

- 네 알고리즘 모두 레코드 하나를 일정한 시간에 처리했고, 가장 느린 Bloom Filter 삽입도 초당 {{val:timing|작업=삽입 add|처리량_건_per_s|,.0f}}건을 처리했다. Reservoir 가 가장 빠르고, 그다음이 HLL, CMS, Bloom 순이다. 원소 하나마다 하는 일이 난수 1번, 레지스터 1개, 카운터 5개, 비트 7개인 순서와 같다.
- 스트리밍 알고리즘이 더 빠를 줄 알았는데 결과는 반대였다. set 과 dict 를 쓴 Ground Truth 쪽이 2~5배 빨랐다. set / dict 는 파이썬 내부에서 C 로 구현되어 있고, 직접 구현한 쪽은 해시 계산과 반복문을 파이썬으로 돌리기 때문인 것 같다. 이번 실험에서 스트리밍 알고리즘으로 얻은 것은 속도가 아니라 메모리였다.

#### 파라미터와 처리 시간

![파라미터와 처리 시간](figures/fig5_time_vs_param.png)

- Bloom 의 k 와 CMS 의 d 를 늘리면 시간이 거의 비례해서 늘었다. Bloom(원소당 8비트)은 k=1 에서 {{val:bloom_sweep|c=8,k=1|t_total|.2f}}초, k=16 에서 {{val:bloom_sweep|c=8,k=16|t_total|.2f}}초였고, CMS(w=2,048)는 d=1 에서 {{val:cms_sweep|w=2048,d=1|t_update|.2f}}초, d=8 에서 {{val:cms_sweep|w=2048,d=8|t_update|.2f}}초였다.
- 반면 메모리 크기(Bloom 의 m, CMS 의 w, HLL 의 m)는 시간에 거의 영향이 없었다. 배열이 커져도 원소 하나가 건드리는 칸 수는 같기 때문이다. HLL 은 m 을 16 에서 65,536 까지 늘려도 계속 {{val:hll_sweep|target=pairs,b=4|t_add|.2f}}초 정도였다.

## 9. 알고리즘별 장단점 분석

| 알고리즘 | 장점 | 단점 |
|---|---|---|
| Bloom Filter | 원소당 10비트 정도로 FPR 1%. "없음"이라는 답은 항상 맞음. 결과가 이론식과 잘 맞아서 크기를 정하기 쉬움 | 넣을 원소 수를 미리 알아야 크기를 정할 수 있음. k 를 잘못 고르면 오히려 나빠짐. 지울 수 없음 |
| Count-Min Sketch | 인기 항목의 빈도는 정확함(상위 20개 평균 상대오차 {{val:accuracy|지표=상위 20개 영화의 평균 상대오차 (%)|측정값|.2f}}%). 항상 실제 이상으로만 틀려서 해석하기 쉬움 | 드문 항목은 몇 배씩 틀림. 키 종류가 적으면 dict 와 차이가 없음. w 와 d 를 어떻게 나눌지 정하기 어려움 |
| HyperLogLog | 무엇을 세든 16KB 로 오차 1% 안팎. 정할 것이 m 하나뿐이고 데이터 크기를 몰라도 됨 | 개수만 알 수 있음. 오차를 절반으로 줄이려면 메모리가 4배 필요함 |
| Reservoir Sampling | 구현이 가장 간단하고 빠름. 표본만 있으면 평균이든 분포든 나중에 계산할 수 있음 | 오차가 느리게 줄어듦(메모리 100배에 오차 1/10). 드물게 일어나는 일은 표본에 안 잡힘 |

네 알고리즘은 답할 수 있는 질문이 서로 달라서 하나가 다른 하나를 대신할 수 없다. Bloom Filter 로는 빈도를 셀 수 없고 HLL 로는 어떤 원소가 있었는지 알 수 없다.

## 10. 결론: 최종 분석 질문

### 질문 ① 정확도와 메모리 사이에 어떤 trade-off 가 있었는가?

> **메모리를 늘리면 오차는 줄어들지만, 줄어드는 속도가 알고리즘마다 달랐다.**
>
> Bloom Filter 는 메모리를 2배({{val:bloom_memory|c=8|mem_kb|.0f}}KB → {{val:bloom_memory|c=16|mem_kb|.0f}}KB)로 늘리자 FPR 이 {{val:bloom_memory|c=8|fpr_pct|.2f}}% 에서 {{val:bloom_memory|c=16|fpr_pct|.3f}}% 로 크게 줄었다. 반면 HyperLogLog 와 Reservoir Sampling 은 오차를 절반으로 줄이는 데 메모리가 4배 필요했다. 그래서 1% 정도의 오차를 받아들이면 메모리를 수십~수천 배 아낄 수 있지만(Bloom {{val:memory|알고리즘=Bloom Filter|절감_배수|.0f}}배, HLL {{val:memory|알고리즘=HyperLogLog (쌍)|절감_배수|,.0f}}배), 거기서 오차를 더 줄이려고 하면 메모리가 빠르게 늘어난다.
>
> 또 아끼는 폭은 데이터 크기에 따라 달라졌다. 키가 3,706종류뿐인 영화별 빈도에서는 CMS 를 써도 {{val:memory|알고리즘=Count-Min Sketch|절감_배수|.0f}}배밖에 줄지 않았다.

### 질문 ② 파라미터 증가가 항상 성능 향상으로 이어졌는가?

> **아니다. 메모리 크기를 정하는 파라미터는 늘릴수록 좋아졌지만, 해시 함수 개수는 그렇지 않았다.**
>
> - Bloom Filter 의 k: 원소당 8비트에서 k=6 일 때 FPR 이 {{val:bloom_sweep|c=8,k=6|fpr_pct|.2f}}% 였는데 k=16 으로 늘리자 {{val:bloom_sweep|c=8,k=16|fpr_pct|.1f}}% 로 나빠졌고, 처리 시간도 {{val:bloom_sweep|c=8,k=6|t_total|.2f}}초에서 {{val:bloom_sweep|c=8,k=16|t_total|.2f}}초로 늘었다.
> - Count-Min Sketch 의 d: 같은 16KB 에서 d=2 는 평균 오차가 {{val:cms_sweep|w=2048,d=2|mean_abs_err|.0f}}회, d=8 은 {{val:cms_sweep|w=512,d=8|mean_abs_err|.0f}}회였다. d 를 늘리면 갱신 시간도 같이 늘어난다.
> - HyperLogLog 의 m 과 Reservoir 의 k 는 늘리면 항상 정확해지긴 했지만, 4배를 늘려도 오차가 절반만 줄어서 어느 정도부터는 늘리는 의미가 크지 않았다.

### 질문 ③ 어떤 알고리즘이 가장 실용적인가?

> **HyperLogLog 가 가장 실용적이라고 생각한다.**
>
> 세는 대상이 3,706개든 100만 개든 16KB 로 1% 안팎의 오차가 나왔고, 정확한 방법과의 메모리 차이도 가장 컸다({{val:memory|알고리즘=HyperLogLog (쌍)|절감_배수|,.0f}}배). 또 Bloom Filter 는 넣을 원소 수를 미리 알아야 하고 CMS 는 w 와 d 를 잘 나눠야 하는데, HLL 은 m 하나만 정하면 돼서 쓰기 편했다. 반대로 CMS 는 이 데이터에서 dict 로 충분했기 때문에 쓸 이유가 가장 적었다.

### 질문 ④ 실제 서비스 로그 분석에 적용한다면 어떤 알고리즘을 선택할 것인가?

> **하나만 고른다면 HyperLogLog 를 선택하겠다.**
>
> 서비스 로그에서 가장 자주 보는 숫자가 방문자 수(UV)인데, 이것을 정확히 세려면 사용자 ID 를 전부 저장해야 해서 메모리가 많이 든다. 대시보드에 보여 주는 용도라면 1% 오차는 문제가 되지 않을 것이므로 HLL 이 잘 맞는다.
>
> 다른 질문에는 다른 알고리즘을 같이 쓰겠다. 인기 검색어처럼 키 종류가 아주 많은 Top-K 에는 Count-Min Sketch, 이미 처리한 이벤트인지 걸러내는 데에는 Bloom Filter, 원본 로그를 일부만 남겨 두고 싶을 때는 Reservoir Sampling 을 쓰면 된다. 다만 이번 실험에서 본 것처럼 데이터가 메모리에 다 들어가는 크기라면 set 이나 dict 로 정확하게 계산하는 것이 더 빠르고 간단하다.

아쉬운 점은 데이터셋을 하나만 써서 키 종류가 훨씬 많은 로그에서 CMS 가 어떻게 동작하는지 확인하지 못한 것이다. 처리 시간도 파이썬 구현을 컴퓨터 한 대에서 잰 값이라 다른 언어나 Spark 환경에서는 다르게 나올 수 있다.
