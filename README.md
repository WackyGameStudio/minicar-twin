# MiniCar Twin

> UE5 autonomous mini-car simulation testbed — auto-labeled synthetic data, generalization to unseen environments, scenario-based closed-loop evaluation

자율주행 미니카 개발의 흐름(**데이터 수집 → 레이블링 → 학습 → 주행 → 경기**)을 Unreal Engine 5.8 시뮬레이션 테스트베드로 재구성하는 프로젝트입니다.

## 목표

1. 독자 설계 트랙에서 **정답 레이블이 자동으로 붙은 합성 데이터** 생성 (bbox·polygon·segmentation)
2. 학습한 모델을 **학습 때 보지 못한 환경**(조명·텍스처·카메라·트랙 레이아웃)에서 평가
3. 같은 모델로 UE 안에서 **폐루프 주행**과 **자동 심판 시뮬레이션 대회** 실행

## 구조

```
MiniCarTwin.uproject
Source/MiniCarTwin/   프로젝트 전용 C++ (대회 규칙, 트랙 생성, HUD)
Plugins/TwinCore/     공통 플러그인 (git submodule: twin-core)
Content/  Config/
python/               데이터 변환, 학습, 추론 서버, 주행, 평가 (uv 프로젝트)
docs/                 설계·실험 결과
```

**역할 분리:** UE는 데이터 생성·평가 환경, 학습은 엔진 밖 Python에서 합니다.

## 범위와 한계

- **시뮬레이션 전용입니다.** 실환경 데이터 수집과 실차 검증은 포함하지 않습니다.
- **성능 수치의 의미:** 학습에 쓰지 않은 시뮬레이션 조건(홀드아웃)에서 측정한 값이며, 실제 환경에서의 성능을 뜻하지 않습니다.
- **실환경 연결 지점은 설계해 둡니다.**
  - 카메라 모델을 OpenCV 보정 형식(fx, fy, cx, cy, 왜곡 계수)으로 정의해 실카메라 값으로 교체할 수 있습니다.
  - 실 테스트셋도 같은 평가 코드로 평가할 수 있습니다.

## 시작하기

요구 사항: Unreal Engine 5.8, Visual Studio 2022 이상 (C++ 빌드), Git LFS, [uv](https://docs.astral.sh/uv/)

```bash
git lfs install
git clone --recurse-submodules <이 저장소 URL>
```

- **UE:** `MiniCarTwin.uproject`를 열면 C++ 모듈을 빌드합니다.
- **Python:**

```bash
cd python
uv sync
uv run pytest
```

## 상태

- [x] 저장소·플러그인·Python 골격 (UE 5.8 빌드, 자동화 테스트, pytest)
- [ ] 트랙 정의 (`track.json`)와 레이아웃 변형
- [ ] 자동 레이블링 생성기
- [ ] 학습·홀드아웃 일반화 평가
- [ ] 폐루프 주행
- [ ] 시뮬레이션 대회 (자동 심판)
