# MiniCar Twin

> UE5 autonomous mini-car digital twin — auto-labeled synthetic data, Sim2Real validation with real data, scenario-based closed-loop evaluation

부트캠프 과목 "피지컬 AI를 위한 데이터 레이블링과 모델 구축"에서 실물 미니카로 하는 **데이터 수집 → 레이블링 → 학습 → 주행 → 경기**를 Unreal Engine 5.8에서 재구성하는 프로젝트입니다.

## 목표

1. 경기장 디지털 트윈에서 **정답 레이블이 자동으로 붙은 합성 데이터** 생성
2. 합성 데이터로 학습한 모델을 **실제 수집 데이터로 검증** (Sim2Real)
3. 같은 모델로 UE 안에서 **폐루프 주행**과 **자동 심판 시뮬레이션 대회** 실행

## 구조

```
MiniCarTwin.uproject
Source/MiniCarTwin/   프로젝트 전용 C++ (경기 규칙, 맵 로직, HUD)
Plugins/TwinCore/     공통 플러그인 (git submodule: twin-core)
Content/  Config/
python/               데이터 변환, 학습, 추론 서버, 주행, 평가 (uv 프로젝트)
docs/                 설계·실험 결과
```

역할 분리: UE는 **데이터 생성·평가 환경**, 학습은 **엔진 밖 Python**에서 합니다.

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

- [x] 저장소·플러그인·Python 골격
- [ ] 경기장 트윈 (`track.json`)
- [ ] 자동 레이블링 생성기
- [ ] 학습·실데이터 평가
- [ ] 폐루프 주행
- [ ] 시뮬레이션 대회 (자동 심판)
