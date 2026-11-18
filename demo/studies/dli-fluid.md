# 사례 연구: `dli/fluid` — 3D PIC/FLIP 전체를 WebGL1 텍스처 위에서

`demo/candidates.md`의 1순위 리포 가운데 하나를 소스로 읽은 기록이다. 실행은 하지 않았다.
"읽음"은 이 커밋의 소스에서 직접 본 것, "추론"은 읽은 것에서 끌어낸 것이다. 줄 번호는 커밋 `ac3ee55` 기준이다.

## 1. 한눈에

| | |
|---|---|
| 무엇 | 입자 기반 3D 유체. 시뮬레이션은 PIC/FLIP, 렌더링은 구 인스턴싱 + 구면 AO 볼륨 (`README.md`) |
| 커밋 / 날짜 | `ac3ee55`, 2016-06-29 |
| 라이선스 | MIT (`LICENSE`, David Li 2016) |
| 크기 | JS 9개 약 4,600줄(그중 `wrappedgl.js` 1,435, `boxeditor.js` 1,095), 셰이더 36개 약 990줄. 시뮬레이션은 `simulator.js` 591줄 + 셰이더 16개 |
| WebGL | **WebGL1** (`wrappedgl.js:311`, `getContext('webgl') \|\| 'experimental-webgl'`) |
| 필수 확장 | `ANGLE_instanced_arrays`, `WEBGL_depth_texture`, `OES_texture_float`, `OES_texture_float_linear`, `OES_texture_half_float`, `OES_texture_half_float_linear` (`index.html:108`) |
| 확장이 없으면 | 폴백 없음. 여섯 중 하나라도 없으면 "지원 안 함" 화면과 영상 링크 (`index.html:112-119`) |
| CPU 리드백 | 없음. `readPixels`는 래퍼에 정의만 있고(`wrappedgl.js:723`) 어디서도 부르지 않는다 |

float/half-float 텍스처에 **그리는** 능력(`WEBGL_color_buffer_float`, `EXT_color_buffer_half_float`)은 요청하지도 검사하지도 않는다.
`checkFramebufferStatus` 호출도 없다. 당시 브라우저가 암묵적으로 허용하던 것에 기대고 있다(추론).

## 2. 자료 배치

전부 2D 텍스처다. 프레임버퍼는 `simulationFramebuffer` 하나이고 패스마다 색 첨부를 갈아 끼운다.

| 텍스처 | 형식 | 크기 | 필터 | 내용 | 출처 |
|---|---|---|---|---|---|
| `particlePositionTexture` (+`Temp`) | RGBA `FLOAT` | 512 × H | NEAREST | 입자 위치 xyz (월드 좌표) | `simulator.js:239-240` |
| `particleVelocityTexture` (+`Temp`) | RGBA `HALF_FLOAT` | 512 × H | NEAREST | 입자 속도 | `:243-244` |
| `particleRandomTexture` | RGBA `FLOAT` | 512 × H | NEAREST | 입자마다 난수 단위 방향(한 번 채움) | `:231-236`, `:246` |
| `velocityTexture`, `tempVelocityTexture`, `originalVelocityTexture` | RGBA `HALF_FLOAT` | (X+1)(Z+1) × (Y+1) | LINEAR | MAC 격자 속도. r,g,b = x면·y면·z면 성분 | `:253-255` |
| `weightTexture` | 위와 같음 | 위와 같음 | LINEAR | rgb = 성분별 가중치 합, a = 셀 중심 가중치 합(밀도) | `:256`, `transfertogrid.frag:48` |
| `markerTexture` | RGBA `UNSIGNED_BYTE` | X·Z × Y | LINEAR | 유체 셀이면 1 | `:258` |
| `divergenceTexture`, `pressureTexture`, `tempSimulationTexture` | RGBA `HALF_FLOAT` | X·Z × Y | LINEAR | r만 씀 | `:259-261` |

- 입자 폭은 512로 고정, 높이로 개수를 맞춘다 (`fluidparticles.js:310-311`).
- 입자마다 "자기 텍셀의 텍스처 좌표" vec2를 담은 정점 버퍼가 있다 (`simulator.js:212-220`, 렌더러도 같은 것을 따로 만든다 `renderer.js:257-265`). WebGL1에는 `gl_VertexID`가 없어서다(추론).
- 엇갈린(MAC) 격자의 세 성분을 한 텍셀의 r,g,b에 같이 둔다. 위치 규약은 `simulator.js:18-25`의 주석: x성분은 `[i, j+0.5, k+0.5]`, 스칼라는 `[i+0.5, j+0.5, k+0.5]`.
- 벽은 텍스처가 아니라 좌표로 암시된다 (`simulator.js:27-28`).

## 3. 한 스텝의 패스 순서

`Simulator.prototype.simulate` (`simulator.js:274-588`). N은 입자 수.

| # | 패스 | 프로그램 | 읽음 | 씀 | 드로우 | 블렌드 | 줄 |
|---|---|---|---|---|---|---|---|
| 1 | 가중치 뿌리기 | `transferToGridProgram`, `u_accumulate=0` | 입자 위치·속도 | `weightTexture` (0으로 지움) | POINTS × N, **5번** (`u_zOffset` −2…2), `gl_PointSize 5` | ONE, ONE 가산 | 320-334 |
| 2 | 가중치×속도 뿌리기 | 같음, `u_accumulate=1` | 같음 | `tempVelocityTexture` (지움) | POINTS × N, 5번 | 가산 | 337-347 |
| 3 | 정규화 | `normalizeGridProgram` | 1, 2의 결과 | `velocityTexture` | 사각형 | 없음 | 352-364 |
| 4 | 유체 셀 표시 | `markProgram` | 입자 위치 | `markerTexture` (지움) | POINTS × N, 1px | 없음 | 370-386 |
| 5 | 원본 속도 보관 | `copyProgram` | `velocityTexture` | `originalVelocityTexture` | 사각형 | 없음 | 391-402 |
| 6 | 힘(중력, 마우스) | `addForceProgram` | 속도 | temp → 교환 | 사각형 | 없음 | 409-433 |
| 7 | 벽 경계 | `enforceBoundariesProgram` | 속도 | temp → 교환 | 사각형 | 없음 | 439-453 |
| 8 | 발산 | `divergenceProgram` | 속도, 표시, 가중치 | `divergenceTexture` (지움) | 사각형, 공기 셀은 `discard` | 없음 | 462-482 |
| 9 | 압력 Jacobi | `jacobiProgram` | 압력, 발산, 표시 | `tempSimulationTexture` → 교환 | 사각형 × **50** | 없음 | 487-512 |
| 10 | 압력 기울기 빼기 | `subtractProgram` | 압력, 속도 | temp → 교환 | 사각형 | 없음 | 517-533 |
| 11 | 격자 → 입자 | `transferToParticlesProgram` | 입자 위치·속도, 격자 속도, 원본 격자 속도 | `particleVelocityTextureTemp` → 교환 | 사각형 (입자 텍스처 크기) | 없음 | 538-558 |
| 12 | 이류 | `advectProgram` | 입자 위치, 난수, 격자 속도 | `particlePositionTextureTemp` → 교환 | 사각형 | 없음 | 564-587 |

한 스텝에 드로우 69번: 점 드로우 11번(정점 11N개)과 사각형 58번(세어 본 값).
상태는 `DrawState` 객체에 모았다가 드로우 때 이전 상태와의 차이만 GL에 보낸다 (`WrappedGL.prototype.resolveState`, `wrappedgl.js:642-675`).
가산 블렌드를 켠 패스 다음 패스가 블렌드를 말하지 않으면 기본값으로 되돌린다. uniform은 차이를 보지 않고 매번 보낸다 (`:683` 주석).

## 4. 핵심 기법

### 4.1 입자 → 격자: 점 스프라이트 가산 블렌드

- 정점 셰이더(`transfertogrid.vert`)가 입자 텍셀에서 위치를 읽어 격자 좌표로 바꾸고, 그 셀의 텍셀 중심에 `gl_PointSize = 5.0`짜리 점을 놓는다 (`:20-36`).
- 3D 이웃은 한 장의 2D 스프라이트로 덮이지 않으므로 **z 슬라이스마다 한 번씩, 5번** 그린다 (`simulator.js:329-334`의 `SPLAT_DEPTH = 5`). 스프라이트가 옆 슬라이스 타일로 번지는 것은 프래그먼트에서 `cellIndex.z == v_zIndex`로 막는다 (`transfertogrid.frag:33`).
- 프래그먼트는 자기 텍셀의 격자 인덱스를 `gl_FragCoord`에서 되찾고(`get3DFragCoord`), 입자와의 거리로 삼선형 텐트 가중치 `h(x)·h(y)·h(z)`를 낸다 (`:16-28`). 엇갈린 위치가 성분마다 다르므로 가중치를 x면·y면·z면·셀 중심에 대해 **네 번** 따로 계산한다 (`:35-45`).
- WebGL1에는 다중 출력이 없어 같은 드로우를 두 번 돈다: 한 번은 `(wx, wy, wz, w중심)`, 한 번은 `(wx·vx, wy·vy, wz·vz, 0)` (`:47-51`).
- 정규화는 별도 패스: 성분마다 `합(w·v) / 합(w)`, 가중치가 0이면 0 (`normalizegrid.frag:14-27`).
- 텐트의 지지 반경은 한 셀이라 5×5×5 발자국은 필요보다 넓다(추론). 소스에도 `//TODO: i can probably compute this more accurately`가 있다 (`transfertogrid.vert:20`).
- 누적 대상이 half-float다. 셀당 입자 10개 수준의 합이라 버티는 것으로 보인다(추론, 측정 없음).

### 4.2 셀 표시, 발산, 압력, 투영

- **표시**: 입자마다 1px 점을 자기 셀 텍셀에 찍어 1을 쓴다 (`mark.vert`, `mark.frag`). 블렌드 없음.
- **발산**: 공기 셀은 `discard` (`divergence.frag:17-18`). 유체 셀은 여섯 면 속도의 차 (`:21-30`), 격자 간격은 1로 둔다.
  여기에 **부피 보존 항**이 붙는다: 셀 중심 가중치 합(밀도)이 `u_maxDensity`(= 셀당 입자 수 10)를 넘으면 그만큼 발산에서 뺀다 (`:32-33`). 입자가 뭉친 곳을 밀어내는 보정이다.
- **압력**: Jacobi 고정 50회 (`simulator.js:504`의 `PRESSURE_JACOBI_ITERATIONS = 50`). 잔차를 보지 않고, CPU로 되읽지도 않는다.
  갱신식은 `(이웃 여섯의 합 − 발산) / 6` (`jacobi.frag:29`). 공기 셀은 `discard`해서 0으로 남긴다(자유 표면 p=0). 벽 쪽 이웃은 좌표 clamp 때문에 자기 값이 읽힌다(`texture3DNearest`, `common.frag:36`) — 벽에서 기울기 0.
- **기울기 빼기**: 속도 텍셀마다 압력 차를 뺀다 (`subtract.frag:14-29`). `u_markerTexture`는 선언만 하고 읽지 않는다.
- **속도 외삽은 없다.** `extendVelocityProgram`을 컴파일하지만(`simulator.js:134-138`) `simulate`에서 그리지 않는다. 그 셰이더는 2D용이다(`extendvelocity.frag`, `vec2 u_gridResolution`). 가중치가 0인 면은 속도 0으로 남는다.

읽고 추론한 결함 하나: Jacobi 루프 전에 `pressureTexture`만 지우고 `tempSimulationTexture`는 지우지 않는다 (`simulator.js:499-512`).
공기 셀을 `discard`하므로, 지난 프레임에 유체였다가 이번에 공기가 된 셀에는 temp 쪽에 지난 프레임 압력이 남는다.
홀수 번째 반복이 그 값을 이웃으로 읽는다. 마지막(50번째) 결과는 지운 쪽 텍스처라 최종 기울기에는 깨끗한 0이 쓰인다. 실행해서 확인하지는 않았다.

### 4.3 격자 → 입자, PIC/FLIP 혼합, 이류

- 입자 텍스처 크기의 사각형 한 장. 입자 위치에서 **현재 격자 속도와 원본 격자 속도**를 성분별로 삼선형 샘플한다 (`transfertoparticles.frag:16-33`, `:41-42`).
- `flip = 입자 속도 + (현재 − 원본)`, `pic = 현재`, 결과는 `mix(pic, flip, u_flipness)` (`:44-49`). 기본 0.99 (`simulator.js:62`), 슬라이더 범위 0.5–0.99 (`fluidparticles.js:119`).
- **이류는 RK2(중점법)**: 위치에서 속도, 반 스텝 간 곳에서 속도, 그 속도로 한 스텝 (`advect.frag:43-48`).
- **난수**: `0.05 · 난수방향 · |v| · dt`를 스텝에 더한다 (`:50`). 방향은 입자별 난수 텍스처를 프레임 번호만큼 밀어서 읽는다 (`:41`). 입자 뭉침을 푸는 용도로 보인다(추론).
- **상자 안에 두기**: 새 위치를 `[0.01, 격자크기 − 0.01]`로 clamp (`:56`). CFL clamp는 주석 처리돼 있다 (`:52`).

### 4.4 3D 격자를 2D 텍스처에 접기와 샘플링

- z 슬라이스를 x축으로 나란히 깐다: 2D 크기 = `[폭·깊이, 높이]` (`simulator.js:13-15`, `:198-202`).
- 프래그먼트 → 3D: `get3DFragCoord` = `(mod(x, 폭), y, floor(x / 폭) + 0.5)` (`common.frag:3-8`).
- 삼선형 샘플 `texture3D` (`common.frag:10-31`): 좌표를 `[0.5, 해상도−0.5]`로 clamp해서 하드웨어 xy 선형 필터가 슬라이스 경계를 넘지 않게 하고, z는 아래·위 슬라이스를 한 번씩 읽어 `mix`한다. **삼선형 한 번 = 선형 필터 페치 2번.**
- 최근접 `texture3DNearest` (`:33-45`)는 스텐실(발산, Jacobi, 기울기)에 쓴다.
- 그래서 격자 텍스처는 LINEAR + half-float이고 `OES_texture_half_float_linear`가 필수다.
- 엇갈린 성분마다 오프셋이 달라 속도 하나 샘플에 `texture3D` 3번 = 페치 6번. 스텝당 입자 하나가 11번 패스에서 12번, 12번 패스에서 12번 페치한다(세어 본 값).

### 4.5 시뮬레이션 텍스처에서 바로 그리기

`Renderer.prototype.draw` (`renderer.js:270-471`). 입자 위치·속도 텍스처를 복사나 리드백 없이 그대로 쓴다.

| 패스 | 드로우 | 대상 | 비고 | 줄 |
|---|---|---|---|---|
| G-버퍼 | 구 메시 인스턴싱 × N (`drawElementsInstancedANGLE`) | 캔버스 크기 RGBA FLOAT + 깊이 렌더버퍼 | `(normal.x, normal.y, 속력, 뷰 z)` 기록 | 283-317 |
| AO | 반지름 5배로 부풀린 구 인스턴싱 × N | RGBA8 | 가산 블렌드, 깊이 테스트만(쓰기 끔). 구가 주변 표면에 드리우는 가림을 해석식으로 (`sphereao.frag:32-45`) | 324-368 |
| 그림자 깊이 | 구 인스턴싱 × N, 위에서 내려다보는 직교 투영 | 256×256 깊이 텍스처 | 색 마스크 끔, 가장자리 scissor | 374-413 |
| 합성 | 사각형 | RGBA8 | 위치 재구성, 5×5 PCF 그림자, 속력으로 색 | 422-447 |
| FXAA | 사각형 | 캔버스 | | 455-470 |

넘겨받는 방식: 인스턴스마다 하나씩 넘어가는 속성(divisor 1)이 입자 텍셀 좌표이고, 정점 셰이더가 그 좌표로 위치 텍스처를 읽어 구 정점을 옮긴다 (`sphere.vert:21-23`, `renderer.js:303-304`).
즉 "계산 → 래스터" 연결은 정점 셰이더의 텍스처 페치 한 번이다. `demo/galaxy.h`가 `gl_VertexID`로 하는 것과 같은 구조다.

## 5. 수치적 선택

| 항목 | 값 | 출처 |
|---|---|---|
| 상자 (월드) | 40 × 20 × 20 | `fluidparticles.js:11-13` |
| 격자 해상도 | `Y = ceil((셀 수/2)^(1/3))`, `X = 2Y`, `Z = Y`. 셀 수 = 부피 × 밀도 슬라이더(기본 0.5, 0.2–3.0) | `fluidparticles.js:109`, `:113`, `:342-347` |
| 기본 격자 | 32 × 16 × 16 = 8,192셀 (계산해 본 값). 최대 58 × 29 × 29 = 48,778셀 | 위 식 |
| 입자 수 | 채운 부피 비율 × 셀 수 × 10, 512의 배수로 올림. 기본 댐 붕괴 프리셋에서 30,720개, 상자를 다 채우고 밀도 최대면 약 49만 개 (계산해 본 값) | `fluidparticles.js:15`, `:299`, `:310-311` |
| 시간 간격 | 1/60 고정(슬라이더 0–1/60). 실제 프레임 시간은 쓰지 않는다 | `fluidparticles.js:111`, `:123`, `:367-373` |
| 중력 | −40·dt를 y 속도에 | `addforce.frag:29` |
| Jacobi | 50회 고정, 수렴 검사 없음 | `simulator.js:504` |
| FLIP 비율 | 0.99 | `simulator.js:62` |
| 뿌리기 커널 | 지지 반경 1셀 삼선형 텐트, 발자국 5×5×5 | `transfertogrid.frag:16-28`, `transfertogrid.vert:20`, `simulator.js:329` |
| 밀도 보정 | `발산 −= max(밀도 − 10, 0)` | `divergence.frag:32-33`, `fluidparticles.js:354` |
| 이류 | RK2, 난수 0.05·\|v\|·dt, 벽에서 0.01 안쪽으로 clamp | `advect.frag:45-56` |
| 정밀도 | 격자 전부와 입자 속도는 half-float, 입자 위치만 float32 | `simulator.js:56`, `:239-261` |

격자 간격을 1로 둔 발산·기울기는 셀이 정육면체일 때만 맞는데, 40/32 = 20/16 = 1.25로 그렇게 만들어져 있다(추론).

## 6. glcb로 옮기면

### 그대로 되는 것

| dli/fluid | glcb | 달라지는 점 |
|---|---|---|
| 입자·격자 상태를 텍스처에, temp와 교환 | `Home::Texture` 배열 두 벌과 바인드 그룹 둘 (`demo/galaxy.h`의 `sets_`, `groups_`) | 같음 |
| Jacobi 50회 = 드로우 50번 + 첨부 교체 50번 | `cb.repeat(50, {there, back}, cells, 1)` 한 커맨드. 커널은 압력을 in/out으로, 이전 압력·발산·표시를 `load_`로 gather | 커널은 항상 출력을 쓰므로 공기 셀에 0을 쓰게 되고, 4.2의 남은 값 문제가 생기지 않는다 |
| 정규화 → 힘 → 벽 경계 (사각형 3번) + 원본 복사 (1번) | 같은 원소에 대한 점별 연산이라 커널 셋을 `Program`으로 퓨전해 드로우 1번. 원본 속도는 복사 패스 대신 퓨전 커널의 출력 하나로 | 4패스 → 1패스 |
| 발산, 기울기 빼기 | 이웃을 선형 인덱스로 `load_`하는 스텐실 커널. 스칼라 격자(XYZ개)와 속도 격자((X+1)(Y+1)(Z+1)개)는 길이가 다르지만 gather는 길이가 달라도 된다 | 3D 인덱스는 `gid`와 파라미터로 커널 안에서 계산 |
| 격자 → 입자, 이류 (사각형 2번) | 입자에 대한 커널 둘을 퓨전: in/out = 위치·속도, gather = 격자 속도·원본 격자 속도. 출력 2개, 드로우 1번 | 아래 "선형 필터" 참고 |
| 구 인스턴싱이 위치 텍스처를 읽음 | `cb.drawIndexed(count, 0, N)` + 정점 셰이더에서 `gl_InstanceID`로 `texelFetch` (`galaxy.h`의 `kDrawVertex`가 `gl_VertexID`로 하는 것) | 입자별 텍스처 좌표 버퍼가 필요 없다 |
| 상태 차이만 보내는 `DrawState` | 디바이스의 상태 필터 | 같은 생각 |

### glcb에 지금 없는 것

1. **배열의 텍스처에 그리는 래스터 패스.** 뿌리기(패스 1, 2)와 표시(패스 4)는 계산이 아니라 드로우다.
   `PassDesc::fbo`가 날 `GLuint`라서(`glcb/glcb.h:245-256`) 호출자가 `dev.texture(id)`를 붙인 프레임버퍼를 직접 만들면 지금도 될 것으로 보이지만, 해 보지 않았고 디바이스가 그런 프레임버퍼를 만들어 주는 길은 없다.
2. **배열의 행 길이를 정하는 방법.** `kernel::fold`는 원소 2,048개를 넘으면 행을 4,096텍셀로 잡는다(`glcb/kernel.h:207-218`).
   32×16×16 격자는 4096×2 텍스처가 되어, 격자에서 이웃인 셀이 텍스처에서는 이웃이 아니다. 그래서 **1px보다 큰 점 스프라이트로 이웃을 덮는 dli의 방식이 그대로는 안 된다.**
   길은 둘: (a) 입자당 1px 점을 이웃 노드 수만큼 인스턴싱(삼선형이면 8, `cb.draw(N, 0, 8)`에서 `gl_InstanceID`로 꼭짓점 선택) — 지금의 fold로 된다. (b) 행 길이를 격자 폭으로 지정할 수 있게 하면 슬라이스가 세로로 쌓여 dli의 배치가 된다.
3. **gather의 선형 필터.** `load_<name>(i)`는 텍셀 하나다. 삼선형은 `load_` 8번이라, 엇갈린 속도 한 번 샘플이 24번(dli는 6번)이다. 입자당 스텝에 96번(dli는 24번, 세어 본 값).
   덜어내는 길: 성분을 셀 중심에 모으는 배치(샘플당 8번), 또는 필터가 되는 gather를 라이브러리에 추가.
4. **32비트 float 대상에 가산 블렌드.** glcb 배열은 `R32F/RG32F/RGBA32F`다(`glcb/glcb.h:843`). 여기에 블렌드하려면 `EXT_float_blend`가 필요하다(`caps().floatBlend`로 보고됨). dli는 half-float라 이 문제가 없다. glcb에는 half-float 배열이 없다.
5. **래스터 패스의 다중 출력.** WebGL2라면 가중치와 가중치×속도를 한 번에 두 첨부에 쓸 수 있어 점 드로우가 10번에서 5번으로 준다. glcb 래스터 파이프라인이 첨부 둘짜리 호출자 프레임버퍼와 맞는지는 확인하지 않았다.

### 데모 후보에 주는 것

- **Jacobi (2D Poisson)**: 4.2가 그대로 본보기다. 고정 반복, 리드백 없음, 공기 셀 0, 벽은 clamp. glcb에서는 `repeat` 한 줄이 되고 `discard`가 낳는 남은 값 문제도 피한다. 반복 횟수를 잔차로 정하지 않는다는 점은 실제 구현의 선택으로 참고할 만하다.
- **2D 유체**: 격자 패스(6–10)가 거의 그대로 2D로 내려간다. dli는 반-라그랑주 이류가 없고(입자가 이류를 한다) 그래서 격자 쪽에 선형 필터가 필요한 곳은 입자 패스뿐이다. 순수 격자 stable fluids는 이류에서 선형 필터가 필요하므로 위 3번이 먼저 걸린다.
- **PM / PIC-FLIP**: 가장 큰 후보의 전 과정이 여기 있다. 걸리는 것은 위 1, 2, 4번이고, 2D에서 1px 점 × 4 인스턴스(쌍선형)로 시작하면 지금의 fold로 시도해 볼 수 있다. 부피 보존 항(4.2)과 난수 이류(4.3)는 입자가 뭉치는 문제에 대한 값싼 처방이라 같이 가져올 만하다.
- 갤럭시 스파이크의 "스텝이 쓴 텍스처에서 바로 그리기"는 이 리포의 렌더러(4.5)와 같은 구조임이 확인된다. 인스턴싱 메시로 넓히는 것은 `gl_InstanceID`만 바꾸면 된다.

## 7. 확인하지 못한 것

- 실행하지 않았다. 프레임 시간, 반복 50회의 수렴 정도, half-float 누적의 오차는 모른다.
- 4.2의 `tempSimulationTexture` 남은 값, 4.1의 5×5×5 발자국이 필요보다 넓다는 것, 1절의 float 렌더 대상 확장 미요청은 읽고 추론한 것이다.
- `renderer.js:96-99`의 구 세분 루프는 안팎이 같은 변수 `i`를 써서 인자 3과 달리 한 번만 세분될 것으로 읽힌다(추론, 렌더링 비용에만 관계).
- `boxeditor.js`는 `AABB.computeVolume`, `AABB.randomPoint`(입자 초기 위치)만 읽었다. `camera.js`, `slider.js`, `flip.css`는 읽지 않았다.
- `wrappedgl.js`는 확장 처리(`:536-639`), 상태 해소(`:642-727`), 텍스처 생성(`:835-847`)과 함수 목록만 읽었다. 상수 표와 나머지 setter는 훑기만 했다.
- `particle.vert`/`particle.frag`는 어느 프로그램에도 쓰이지 않는다(파일 이름 검색으로 확인).
- 6절의 glcb 쪽 판단은 `glcb/glcb.h`, `glcb/kernel.h`, `demo/galaxy.h`를 읽은 것이고, 배열 텍스처에 그리는 패스는 돌려 보지 않았다.

## 8. 읽은 파일

전부 읽음: `README.md`, `LICENSE`(머리), `index.html`(1-120), `simulator.js`, `simulatorrenderer.js`, `renderer.js`, `fluidparticles.js`,
`shaders/` 가운데 `common.frag`, `transfertogrid.vert/.frag`, `normalizegrid.frag`, `mark.vert/.frag`, `addforce.frag`, `enforceboundaries.frag`, `extendvelocity.frag`, `divergence.frag`, `jacobi.frag`, `subtract.frag`, `transfertoparticles.frag`, `advect.frag`, `copy.frag`, `fullscreen.vert`, `sphere.vert/.frag`, `sphereao.vert/.frag`, `spheredepth.vert/.frag`, `composite.frag`, `fxaa.frag`, `particle.vert/.frag`, `point.*`, `grid.*`, `box.*`, `boxwireframe.*`, `background.*`.

일부만 읽음: `wrappedgl.js`, `utilities.js`(함수 목록), `boxeditor.js`(위에 적은 두 함수).
