# 트랙·차량 정의 형식

트랙은 JSON 파일 하나로 정의합니다. 같은 파일에서 다음이 모두 나옵니다.

- 매트 컬러 텍스처, 레이블 텍스처 (Python 베이커)
- 맵의 매트·벽·소품, 스폰 위치 (UE `ATrackBuilder`)
- (예정) 심판 기하, 포즈 샘플러

Python 베이커와 UE가 같은 기하 계산을 각자 구현합니다. 베이커가 `bake.json`에 기준 샘플을 남기고, UE 자동화 테스트 `MiniCarTwin.Track.MatchesPythonBake`가 두 구현이 1 µm 이내로 일치하는지 확인합니다.

## 좌표계

| 항목 | 규약 |
| :--- | :--- |
| 트랙 좌표계 | 오른손, 미터. x 동쪽, y 북쪽, z 위. 원점은 매트 중앙 |
| 방위 | 도(degree), +x에서 반시계 방향 |
| 횡 오프셋 (`lateral`, `offset`) | 진행 방향 왼쪽이 + |
| 스테이션 `s` | 도로 기준선을 따라 잰 거리 (m) |
| UE 변환 | `TwinFrames` (twin-core `TwinCommon`) 한 곳에서만. 위치 (x, y, z) m → (100x, −100y, 100z) cm |

## 레이아웃 — `tracks/layouts/<id>.json`

| 키 | 내용 |
| :--- | :--- |
| `mat.size`, `mat.px_per_m` | 매트 크기(m)와 텍스처 해상도. 크기 × 해상도는 정수 픽셀이어야 함 |
| `arena` | 매트 가장자리 벽 높이·두께 |
| `roads[]` | 시작 포즈 + `segments` (`line` 길이, `arc` 반지름·각도. 각도 + 는 좌회전). 2차로(방향별 1차로), `lane_width`, `shoulder`. `closed: true`면 시작점으로 돌아와야 함 (1 µm) |
| `roads[].markings[]` | 도로 기준선에서 `offset` 떨어진 선. `kind`: `edge`(흰색) / `center`(노란색). `dash`·`gap`이 있으면 점선, `solid` 구간에서는 실선, `gaps` 구간은 생략. 횡단보도 구간에서는 중앙선 자동 생략 |
| `stop_lines[]` | 스테이션 `s`, 폭, 차로(`right` / `left` / `both`) |
| `crosswalks[]` | 중심 스테이션, 진행 방향 길이, 줄무늬 폭·간격 |
| `props[]` | `type` (`traffic_light`, `sign_stop`, `sign_left`, `hazard`, `car`), 도로·스테이션·횡 오프셋·방향(`yaw_deg`, 도로 방향 기준. 180 = 다가오는 차를 바라봄), 연결된 `stop_line` |
| `spawn` | 차량 시작 포즈 (소품과 같은 배치 형식) |

## 인쇄 스타일 — `tracks/styles/<id>.json`

매트를 어떻게 인쇄했는지(색·입자·얼룩)만 정의합니다. 같은 레이아웃을 여러 스타일로 구우면 DR용·홀드아웃용 텍스처 세트가 됩니다.

| 키 | 내용 |
| :--- | :--- |
| `paints.<ground, road, edge, center, stop_line, crosswalk>` | sRGB 색, `grain`(픽셀 단위 잡음), `mottle`(저주파 얼룩) 세기 |
| `mottle_scale_m` | 얼룩 크기 |
| `seed` | 잡음 시드. 같은 입력이면 같은 PNG 바이트 |

## 베이크 출력 — `data/tracks/<layout>/<style>/` (git 제외, 다시 만들 수 있음)

```bash
cd python
uv run python -m minicar_twin.track check
uv run python -m minicar_twin.track bake --layout ring --style default
```

| 파일 | 내용 |
| :--- | :--- |
| `mat_rgb.png` | 컬러 텍스처 (2×2 슈퍼샘플링, 선형 공간 평균) |
| `mat_label.png` | 8비트 레이블 ID (픽셀 중심 1회 샘플, 섞이지 않음) |
| `mat_label_preview.png` | 사람이 보는 색상 레이블 |
| `bake.json` | 크기, 레이블 ID, 원본 파일 SHA-1, 픽셀 → 좌표 공식, 기준 샘플(도로 0.25 m 간격, 소품, 스폰) |

UE는 레이아웃 파일의 SHA-1이 `bake.json`과 다르면 "stale" 경고를 HUD와 로그에 띄웁니다.

### 매트 레이블 ID

| ID | 클래스 |
| :---: | :--- |
| 0 | `off_road` |
| 1 | `road` |
| 2 | `lane_solid` |
| 3 | `lane_dashed` |
| 4 | `stop_line` |
| 5 | `crosswalk` |

## 차량 — `vehicles/<id>.json`

| 블록 | 내용 |
| :--- | :--- |
| `body` | 프록시 차체 크기 (m). 기준점 base_link = 뒤 차축 중심의 지면 |
| `dynamics` | 운동학 Bicycle: 축간거리, 조향 한계·속도, 속도·가감속 한계, 적분 주기 |
| `cameras[]` | OpenCV 보정 형식: 이미지 크기, `fx fy cx cy`, `plumb_bob` 왜곡 계수, 장착 포즈 (ROS 규약, +pitch는 아래) |
| `manual`, `autopilot` | 수동 주행 속도, 정답 기반 차선 추종(pure pursuit) 설정 |
