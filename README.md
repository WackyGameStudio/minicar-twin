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
Source/MiniCarTwin/   프로젝트 전용 C++ (트랙 생성, 미니카, 대회 규칙, HUD)
Plugins/TwinCore/     공통 플러그인 (git submodule: twin-core)
tracks/               트랙 레이아웃·인쇄 스타일 JSON (단일 정의)
vehicles/             차량 정의 JSON (운동 모델, 카메라 보정값)
Scripts/Editor/       머티리얼·맵을 만드는 에디터 Python 스크립트
Content/  Config/
SourceArt/            내려받은 원본 에셋 (FBX·glTF·텍스처, 전부 Git LFS. 출처는 docs/ASSETS.md)
python/               트랙 베이크, 데이터 변환, 학습, 추론, 주행, 평가 (uv 프로젝트)
docs/                 설계·실험 결과
```

**역할 분리:** UE는 데이터 생성·평가 환경, 학습은 엔진 밖 Python에서 합니다.

| 상단 뷰 | 추적 카메라 | 전방 카메라 (640×480, HFOV 90°) |
| :---: | :---: | :---: |
| ![top](docs/images/a_track_v0_top.jpg) | ![chase](docs/images/a_track_v0_chase.jpg) | ![front](docs/images/a_track_v0_front.jpg) |

`ring` 레이아웃 v0, 대체 도형(프록시) 단계. 차량은 정답 기반 자동 주행 중.

### Git LFS

- **LFS로 저장:** `.uasset`·`.umap`, 이미지·3D·오디오·영상·폰트 원본, `SourceArt/` 아래 전부 (라이선스 `.txt`·`.md`는 제외)
- **일반 git에 둠:** `docs/` 이미지 (미러에서 바로 보이도록)
- **줄바꿈 고정:** 트랙·차량 JSON은 OS와 관계없이 LF. 베이크가 원본 파일 해시로 최신 여부를 판단하기 때문
- **git에 넣지 않음:** 빌드 산출물, `Saved/`, 구운 텍스처·데이터셋(`data/`), 학습 결과(`runs/`, 가중치)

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

처음 한 번, gRPC 사전 빌드(약 68MB)를 설치합니다. SHA-256을 확인하고, git에는 넣지 않습니다.

```bash
python Plugins/TwinCore/Scripts/sync_third_party.py
```

매트 텍스처를 굽습니다 (`data/`에 생성, git에는 넣지 않음). 형식은 [트랙·차량 정의 형식](docs/track_format.md) 참고.

```bash
cd python
uv sync
uv run python -m minicar_twin.track bake
```

- **UE:** `MiniCarTwin.uproject`를 열면 C++ 모듈을 빌드하고 `A_Track` 맵이 열립니다. 플레이하면 `TrackBuilder`가 `tracks/layouts/ring.json`과 구운 텍스처로 경기장을 만들고, 미니카가 스폰 위치에 놓입니다. TwinBridge gRPC 서버는 `127.0.0.1:50051`에서 대기합니다.
- **조작:** W/A/S/D 또는 방향키 주행, C 시점 전환(추적 / 전방 카메라 / 상단), P 정답 기반 자동 주행, R 스폰 위치로.
- **머티리얼·맵 다시 만들기** (`Content/` 바이너리를 텍스트 스크립트에서 재생성):

```bash
UnrealEditor-Cmd.exe <경로>/MiniCarTwin.uproject -run=pythonscript -script="<경로>/Scripts/Editor/create_track_assets.py" -unattended -nullrhi
```

### 실행 옵션

| 옵션 | 설명 |
| :--- | :--- |
| `-TrackLayout=<id 또는 경로>`, `-TrackStyle=<id>` | 레이아웃·인쇄 스타일 선택 (기본 `ring`, `default`) |
| `-MiniCarVehicle=<경로>` | 차량 정의 (기본 `vehicles/minicar.json`) |
| `-MiniCarAutopilot` | 정답 기반 차선 추종으로 시작 |
| `-MiniCarView=chase\|front\|top` | 시작 시점 |
| `-MiniCarShots=top,chase,front` | 지정 시점 스크린샷을 찍고 종료 (`-MiniCarShotDir`, `-MiniCarShotDelay`) |
| `-MiniCarNoHUD` | 디버그 오버레이 숨김 |

### 테스트

```bash
cd python
uv run pytest                                  # 트랙 스키마·기하·베이크
uv run pytest ../Plugins/TwinCore/python/tests # 브릿지 클라이언트·버전
uv run python tools/e2e_bridge.py              # UE를 헤드리스로 띄워 gRPC 핸드셰이크
```

UE 자동화 테스트 (헤드리스):

```bash
UnrealEditor-Cmd.exe <경로>/MiniCarTwin.uproject -ExecCmds="Automation RunTests TwinCore+MiniCarTwin" -TestExit="Automation Test Queue Empty" -unattended -nullrhi -NoTwinBridge
```

## 상태

- [x] 저장소·플러그인·Python 골격 (UE 5.8 빌드, 자동화 테스트, pytest)
- [x] TwinBridge gRPC 서버 + Python 클라이언트 핸드셰이크 (`SimControl.GetInfo`)
- [x] 트랙 정의 (`track.json`) v0: 매트·레이블 텍스처 베이크, 트랙 생성 액터, Python ↔ UE 기하 교차 검증
- [x] 미니카 v0: 운동학 Bicycle 모델, 수동 주행, 보정 형식 전방 카메라, 정답 기반 자동 주행
- [ ] 레이아웃 변형·인쇄 스타일 세트 (DR / 홀드아웃)
- [ ] 자동 레이블링 생성기 (레이블 패스, 디스크 export)
- [ ] 학습·홀드아웃 일반화 평가
- [ ] 폐루프 주행 (gRPC lockstep)
- [ ] 시뮬레이션 대회 (자동 심판)
