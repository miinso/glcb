# 사례: austinEng/WebGL-PIC-FLIP-Fluid

3D PIC/FLIP 유체를 셰이더만으로 푸는 2016년 과제 프로젝트. 압력 풀이가 GPU 위의 전처리 CG이고, 내적 스칼라가
CPU로 한 번도 돌아오지 않는다. `candidates.md`의 "Jacobi vs CG"와 "입자-격자(PM, PIC/FLIP)" 후보에 직접 닿는다.

표기: **[소스]** 는 이 커밋의 파일에서 읽은 것, **[추정]** 은 읽은 것에서 내가 끌어낸 것, **[계산]** 은 소스의 식에 기본값을 넣어 내가 셈한 것이다.

## 1. 한눈에

| 항목 | 값 |
|---|---|
| 리포 / 커밋 | `austinEng/WebGL-PIC-FLIP-Fluid` @ `25bab55` (2016-12-30) |
| 라이선스 | 파일 없음. 읽고 배우는 것만 되고 코드를 가져올 수 없다 |
| 방법 | Zhu & Bridson 2005의 PIC/FLIP, MAC 격자, 압력은 PCG (README, `demo/sim.js`) |
| 컨텍스트 | `webgl2`를 먼저 청하고 안 되면 `webgl` (`demo/index.js:15`) |
| 확장 | WebGL2면 `EXT_color_buffer_float`, WebGL1이면 `OES_texture_float`만 청한다 (`index.js:18-22`) |
| 셰이더 | 전부 GLSL ES 1.00 (`attribute`/`varying`/`texture2D`/`gl_FragColor`). `texelFetch`, MRT, transform feedback은 쓰지 않는다 [소스: grep 0건] |
| 크기 | `sim.js` 1546줄, 셰이더 47개 약 2300줄. 빌드는 webpack + `webpack-glsl-loader`(`@import`) |
| 기본 문제 크기 [계산] | 격자 38×24×24 = 21,888칸(256² 텍스처), 입자 약 156,645개(1024² 텍스처). `index.js:40-54,125`의 식에서 |

제안서(`PROPOSAL.md`)는 transform feedback과 "WebGL 컴퓨트 프레임워크"를 목표로 적었지만 소스에는 둘 다 없다
(`index.js:3`의 `_Compute` import는 주석). WebGL2는 `RGBA32F`를 그리기 위해서만 쓰인다.

## 2. 자료 배치

모든 텍스처는 `RGBA32F`(WebGL1에서는 `RGBA`/`FLOAT`), `NEAREST`, `CLAMP_TO_EDGE`이고 텍스처마다 FBO가 하나씩 있다
(`demo/util.js` `setupFramebufferTexture`).

| 텍스처 | 채널 | 어디서 |
|---|---|---|
| `particles.A/B` (핑퐁) | 입자 하나가 텍셀 둘: `[pos.xyz, 난수]`, `[vel.xyz, 0]` | `demo/particles.js` `create` |
| `grid.A/B` (핑퐁) | MAC 면 속도 `u, v, w` | `demo/grid.js:27-35` |
| `grid.old` | P2G 직후의 속도 사본 (FLIP 차분용) | `sim.js` `copyGrid` |
| `grid.T` | 칸 종류: 0 공기, 1 유체. 2(고체)는 정의만 있고 쓰이지 않는다(§4.3) | `shaders/mark-*.glsl` |
| `grid.P` | 행렬 A: `RGB` = +x, +y, +z 이웃과의 비대각 항, `A` = 대각 항 | `shaders/pressure-buildA-frag.glsl:38-43` |
| `grid.PCG1/2` (핑퐁) | `R` = p(해), `G` = r(잔차), `B` = z(보조: A·s 또는 M⁻¹r), `A` = s(탐색 방향) | `shaders/pressure-setupb-frag.glsl:85-86` |
| `grid.MIC1/2`, `q1/q2` | 불완전 촐레스키 전처리자의 대각, 전진 대입의 중간값 | `sim.js` `precondition`, `preconditionZ` |
| `tempTex` (2×2) | 스칼라: (0,0) = σ = r·z, (1,0) = s·As, (0,1) = σ_new | `sim.js:394`, `computeSigma`, `computeAlpha` |
| `counts` | P2G 가중치 합 | `sim.js:76-81` |

- **3D → 2D**: 타일로 접지 않고 한 줄로 편다. `i = x + y·cx + z·cx·cy`, 텍셀은 `(i mod L, i / L)`, `L`은 `sqrt(칸 수)` 이상인 2의 거듭제곱
  (`grid.js:24-25`, `shaders/include/grid.glsl` `toFlat`/`XYZtoUV`/`UVtoXYZ`). 이웃 접근은 전부 인덱스 산술 뒤의 종속 텍스처 읽기다.
- 좌표는 `(정수 + 0.01) / L`로 만든 UV를 `texture2D`에 넘긴다(`grid.glsl:23`). 텍셀 중심이 아니라 모서리 근처이고 `NEAREST`에 기댄다.
- 벡터 넷(p, r, z, s)을 한 RGBA 텍스처에 넣었기 때문에, 한 채널만 바꾸는 패스도 네 채널을 다 읽어 다시 쓴다(예: `pressure-clearZ-frag.glsl`).

## 3. 한 프레임의 패스 순서

`sim.js:1513-1538`의 `step`. N = 입자 수, C = 격자 칸 수. "쿼드"는 `quad-vert.glsl`의 전체 화면 삼각형 띠.

| # | 패스 | 프로그램 | 읽기 | 쓰기 | 드로우 | 블렌드 |
|---|---|---|---|---|---|---|
| 1 | `clearGridVelocity` | — | — | `grid.A`, `B`, `old` | `gl.clear` | — |
| 2a | `projectToGrid` 속도×가중치 | `project-vert` / `project-frag` | `particles.A` | `grid.B` | POINTS N개 × **81회** (성분 3 × 이웃 27) | ONE, ONE |
| 2b | 같은 것, 가중치만 | 같음 (`u_weights = 1`) | `particles.A` | `counts` | POINTS N개 × 81회 | ONE, ONE |
| 2c | 정규화 | `project-avg-frag` | 합, `counts` | `grid` | 쿼드 | — |
| 3 | `copyGrid` | `copy-frag` | `grid.A` | `grid.old` | 쿼드 | — |
| 4 | `markCells` | `mark-vert` / `mark-frag` | `particles.A` | `grid.T` | POINTS 6N개, 이어서 N개 | 없음(덮어쓰기) |
| 4' | 가장자리 표시 | `mark-edge-frag` | — | — | 쿼드. 모든 분기가 `discard`라 아무것도 쓰지 않는다 | — |
| 5 | `gravityUpdate` | `gravity-frag` | `grid.A`, `T` | `grid.B` | 쿼드 | — |
| 6 | `enforceBoundary` | `boundary-frag` | `grid.A`, `T` | `grid.B` | 쿼드 | — |
| 7a | `clearMatrices` | — | — | 풀이용 텍스처 전부 | `gl.clear` | — |
| 7b | `buildA` | `pressure-buildA-frag` | `T` | `grid.P` | 쿼드 | — |
| 7c | `setupb` | `pressure-setupb-frag` | `T`, `grid.A` | `PCG1`, `div` | 쿼드 2회 | — |
| 7d | 첫 전처리 `IPPprecondition(true)` | `pressure-ipp-frag` | `P`, `PCG` | `PCG` | 쿼드 2회 | — |
| 7e | **반복 × `solverSteps`** | | | | | |
| | `computeSigma(false)` | `pressure-sigma-vert` / `set-frag` | `PCG1` | `tempTex` (0,0) | POINTS C개 → 픽셀 하나 | ONE, ONE |
| | `clearZ` | `pressure-clearZ-frag` | `PCG` | `PCG` | 쿼드 | — |
| | `computeAs` | `pressure-As-frag` | `P`, `PCG` | `PCG.z` | 쿼드 | — |
| | `computeAlpha` | `pressure-alpha-vert` / `set-frag` | `PCG1` | `tempTex` (1,0) | POINTS C개 → 픽셀 하나 | ONE, ONE |
| | `updateGuess` | `pressure-updateGuess-frag` | `PCG`, `tempTex` | `PCG.p`, `PCG.r` | 쿼드 | — |
| | `clearZ` + `IPPprecondition(false)` | 위와 같음 | `P`, `PCG` | `PCG.z` | 쿼드 3회 | — |
| | `computeSigma(true)` | 위와 같음 | `PCG1` | `tempTex` (0,1) | POINTS C개 → 픽셀 하나 | ONE, ONE |
| | `updateSearch` | `pressure-updateSearch-frag` | `PCG`, `tempTex` | `PCG.s` | 쿼드 | — |
| 7f | `velocityUpdate` | `pressure-velocityUpdate-frag` | `grid.A`, `PCG1`, `T` | `grid.B` | 쿼드 | — |
| 8 | `extrapolateVelocity` | `extrapolate-frag` | `grid.A`, `T` | `grid.B` | 쿼드 | — |
| 9 | `enforceBoundary` | `boundary-frag` | | | 쿼드 | — |
| 10 | `updateVelocities` (G2P) | `updateVel-vert` / `updateVel-frag` | `particles.A`, `grid.A`, `grid.old` | `particles.B` | POINTS 2N개 | — |
| 11 | `updatePositions` | `advect-vert` / `advect-frag` | `particles.A` | `particles.B` | POINTS 2N개 | — |
| 12 | 화면 | `particle-vert` / `particle-frag` | `particles.A` | 캔버스 | POINTS N개 | — |

[계산] 기본값(전처리 IPP, 100회)에서 한 프레임의 드로우는 P2G 163 + 반복 10 × 100 + 나머지 약 15 ≈ 1180회다.

## 4. 핵심 기법

### 4.1 압력 풀이: 정말 전처리 CG다

[소스] `sim.js:1287-1338`. 한 반복은 Bridson 책의 PCG 그대로다.

| 단계 | 식 | 패스 |
|---|---|---|
| 1 | σ = r·z (전처리 없으면 r·r) | `computeSigma(false)` |
| 2 | z ← A·s | `clearZ`, `computeAs` |
| 3 | α = σ / (z·s) | `computeAlpha`, 나눗셈은 `updateGuess` 안에서 |
| 4 | p += α·s, r −= α·z | `updateGuess` (한 쿼드로 둘 다) |
| 5 | z ← M⁻¹·r | `IPPprecondition` 또는 `preconditionZ` |
| 6 | σ_new = r·z | `computeSigma(true)` |
| 7 | β = σ_new / σ, s ← z + β·s | `updateSearch` |

- **행렬 A의 저장** [소스]: `pressure-buildA-frag.glsl`이 칸 종류에서 매 프레임 다시 만든다. 대칭이라 칸마다 +x, +y, +z 쪽 비대각 항 셋과
  대각 항 하나, 즉 RGBA 하나면 된다. 비대각은 두 칸이 모두 유체면 −1 아니면 0 (`include/pcg.glsl` `AMAT`), 대각은 6에서 영역 밖·고체 이웃 수를 뺀 값이고
  유체가 아닌 칸은 6 (`ADIAG`).
- **A·s** [소스]: `pressure-As-frag.glsl:44-74`의 7점 gather. −쪽 이웃 항은 그 이웃 텍셀에 저장된 + 항을 읽어 대칭을 쓴다.
  같은 곱을 칸마다 점 7개를 가산 블렌드로 뿌려 하는 scatter 판(`pressure-applyA-vert.glsl`, `sim.js` `setZ`)도 남아 있지만 반복문에서 호출되지 않는다.
  `setupA`(`sim.js:1289` 주석)와 `recomputeResidual`(`sim.js:1140-1191`, 팩토리가 실행되지 않는다)도 죽은 코드다.
- **전처리자는 둘이고 GUI로 고른다** (`index.js:123-124`, 기본은 둘 다 켬 = IPP).

| 전처리자 | 구현 [소스] | 반복당 비용 |
|---|---|---|
| Incomplete Poisson (기본) | `pressure-ipp-frag.glsl`, 쿼드 2회. 삼각 풀이가 없다: 1단계 `z = r − (1/d)·A₊·r(이웃)`, 2단계 `z −= (1/d)·A₊·z(이웃)` | 쿼드 2 |
| 불완전 촐레스키 IC(0) | 대각 `1/sqrt(e)`를 `precondition`이 쿼드 N회로 만들고(`N = max(cx,cy,cz)`), `preconditionZ`가 전진 대입 N회 + 후진 대입 N회를 쿼드로 돈다. 패스 `i`는 인덱스가 모두 `≤ i`(후진은 `≥ i`)인 칸만 갱신 (`pressure-precondition-frag.glsl:26`, `pressure-preconditionz-frag.glsl:64,78`) | 쿼드 2N (기본 격자에서 76) |

  - 이름은 MIC지만 수정항(0.97)은 주석 처리되어 있다(`pressure-precondition-frag.glsl:47-59`). 안전장치 `e < 0.25·diag → e = diag`는 있다(61-63).
  - README의 성능 표(GTX 780): 격자 밀도 100,000에서 IC 3 fps, IPP 17 fps. "순차 의존이 있는 삼각 풀이는 셰이더에 맞지 않는다"가 README의 결론이다.
  - [추정] 삼각 풀이를 파면(wavefront) 패스 N회로 푼 것은 근사일 수 있다. 칸 `(a,b,c)`의 의존 깊이는 `a+b+c`인데 패스 수는 `max(cx,cy,cz)`라서,
    깊이가 그보다 큰 칸은 이웃이 아직 수렴하지 않은 값으로 계산된다. 실행해 확인하지 않았다.
- **README와 소스가 다른 곳** [소스]: `pressure-ipp-frag.glsl:42,45,48`의 1단계는 세 방향을 누적하지 않고 각 줄이 `z = r − …`로 덮어쓴다.
  유효한 마지막 방향 하나만 남는다. 두 단계 모두 + 쪽 이웃만 본다. README가 적은 `(I − LD⁻¹)(I − D⁻¹Lᵀ)`와 같은 식인지는 확인하지 못했다.
  그래도 README의 성능 표는 이 코드로 잰 것이다.

### 4.2 내적: 점을 한 픽셀에 뿌려 가산 블렌드

[소스] `computeSigma`(`sim.js:808-871`), `computeAlpha`(`sim.js:1036-1092`).

- 칸마다 점 하나를 그린다(정점 속성은 0…C−1의 일련번호 float). 정점 셰이더가 자기 칸의 PCG 텍셀을 읽어 곱을 `varying`으로 넘기고
  `gl_Position = vec4(0,0,0,1)`로 둔다(`pressure-sigma-vert.glsl:19-33`, `pressure-alpha-vert.glsl:18-28`).
- 목적지 텍셀은 뷰포트와 시저로 고른다: `gl.viewport(0,0,1,1)` 등 1×1 (`sim.js:842-849, 1067-1069`). 블렌드는 `ONE, ONE`.
- **스칼라는 GPU를 떠나지 않는다.** `pressure-updateGuess-frag.glsl:17-22`가 `tempTex`에서 σ와 s·As를 읽어 프래그먼트마다 α를 나누고,
  0과 NaN이면 α = 0으로 둔다. `pressure-updateSearch-frag.glsl:17-22`가 β에 같은 일을 한다. JS의 `var alpha; var beta;`(`sim.js:410-411`)는 쓰이지 않는다.
- **풀이 중 `readPixels`는 없다.** 다섯 군데 모두 주석이다(`sim.js:777-780, 798-801, 867-869, 1086-1090, 1328-1335`). 살아 있는 `readPixels`는 디버그 라벨용뿐(`demo/painter.js:62, 215`).
- **반복 횟수는 고정**이다: `solverSteps`, 기본 100, GUI 1…1000 (`index.js:126,135`, `sim.js:1304`). 잔차를 보고 멈추는 코드는 없다.
- 반복당 내적이 셋이다. 반복 첫머리의 σ는 직전 반복의 σ_new와 같은 값인데 다시 계산한다 [추정: 텍셀 (0,1)을 (0,0)으로 옮기는 패스를 아낀 대신 내적 하나를 더 낸 것].
- [추정] 한 픽셀에 C개(기본 21,888개) 프래그먼트가 순서대로 더해지므로 합은 float32 순차 합이다. 쌍별 합보다 오차가 크다.

### 4.3 입자 → 격자 (scatter)

[소스] `sim.js` `projectToGrid`(45-172), `shaders/project-vert.glsl`.

- 입자마다 점 하나, 그 점을 성분 3 × 이웃 27 = 81가지 유니폼(`u_g`, `u_goffset`)으로 **81번 드로우**한다(`sim.js:111-122`).
  README는 "점 81N개를 한 번에"라고 적었지만 소스는 드로우 81회다. 가중치용으로 81회를 더 그린다(`sim.js:124-137`).
- 정점 셰이더가 입자 텍스처에서 위치·속도를 읽고(정점 텍스처 읽기), 목표 칸의 텍셀 위치를 `gl_Position`으로 낸다. 영역 밖이면 `keep = 0`으로 프래그먼트에서 버린다.
- 엇갈린(MAC) 격자는 성분별 표본 위치로 처리한다: 자기 축은 0, 나머지 축은 0.5 (`project-vert.glsl:37-44`).
- 가중치는 삼선형이 아니라 `max(1 − d²/2, 0)`, `d`는 칸 단위 거리 (`project-vert.glsl:59-60`).
- 정규화: 합 텍스처와 `counts`를 쿼드 한 번으로 나눈다. 가중치 0인 성분은 그대로 둔다(`project-avg-frag.glsl:14-16`).
- **칸 표시**(`mark-vert.glsl`)도 같은 scatter인데 블렌드 없이 1.0을 덮어쓴다. 입자마다 점 6개(`id mod 6`: 자기 칸, +x, −x, +y, −y, +z)와 1개를 더 그린다.
  `_type == 6`(−z) 분기는 `mod 6`으로는 닿지 않는다(`mark-vert.glsl:25,76`). README는 7개라고 적었다.
- 고체 칸(2)을 쓰는 유일한 후보 `mark-edge-frag.glsl`은 두 분기 모두 `discard`다. 벽은 `boundary-frag.glsl`이 영역 가장자리에서 법선 속도를 0으로 잘라 처리한다.

### 4.4 격자 → 입자, 이류

[소스] `shaders/updateVel-vert.glsl`, `shaders/advect-vert.glsl`.

- 입자마다 점 둘을 **자기 텍셀 위치에** 그린다(위치 텍셀, 속도 텍셀). 프래그먼트 패스가 아니라 정점 셰이더에서 계산하는 "자기 자신으로의 scatter"다.
- 삼선형 보간은 손으로 한다: 성분 하나에 텍스처 읽기 8번(`include/grid.glsl` `gridComponentInterpolate`), 성분 3 × 격자 2(새 것, 옛 것) = 입자당 48번.
- PIC/FLIP 혼합(`updateVel-vert.glsl:67`): `(1 − k)·(v_p + (v_new − v_old)) + k·v_new`, `k = smooth/100`, 기본 0.05 (`index.js:127`, `sim.js:1535`).
- 이류는 전진 오일러 `pos += vel·dt` 뒤 영역으로 `clamp` (`advect-vert.glsl:36-37`). 중점법 시도는 주석으로 남아 있다(`updateVel-vert.glsl:56-65`).

## 5. 수치적 선택

| 항목 | 값 | 어디서 |
|---|---|---|
| 시간 간격 | 1/60 고정, 프레임당 한 스텝 | `index.js:62,70` |
| 정밀도 | 전부 float32 (`RGBA32F`), 셰이더는 `highp` | `util.js`, 각 프래그먼트 셰이더 |
| CG 반복 | 고정 100회, 수렴 판정 없음 | `index.js:126` |
| 전처리 | IPP 기본, IC(0) 선택 가능, 끌 수도 있음 | `index.js:123-124` |
| 압력식 스케일 | b는 `1/h`, A·s는 `1/h²`, 속도 보정은 `1/h`. dt와 밀도는 식에 없다(`t`를 받지만 쓰지 않는다) | `sim.js:563,906,1270`, `pressure-velocityUpdate-frag.glsl` |
| 경계 | 영역 벽에서 법선 속도 자르기, 입자 위치 `clamp`. 공기 이웃은 p = 0 (대각에만 반영) | `boundary-frag.glsl`, `advect-vert.glsl`, `pcg.glsl` |
| 속도 외삽 | 유체 밖 한 칸, 유체 이웃 평균 | `extrapolate-frag.glsl` |
| 중력 | 9.81, 27칸 이웃 안에 유체가 있는 칸에만 | `gravity-frag.glsl:24-35` |
| 입자 밀도 | 칸당 약 8개를 의도 | `index.js:40-41` |

`LOG.md`는 초기 한 항목뿐이다: 읽는 텍스처에 쓸 수 없어 핑퐁이 필요했다는 것, 압력 풀이가 없던 때 입자가 격자를 벗어나던 것.
버려진 시도는 로그가 아니라 소스에 죽은 코드로 남아 있다(§4.1의 scatter 판 A·s, `setupA`, `recomputeResidual`, IC(0)).

## 6. glcb로 옮기면

| 이 리포의 기법 | glcb에 오늘 있는 것 | 빠진 것 |
|---|---|---|
| 격자·입자 상태를 float 텍스처에, 핑퐁 | `Home::Texture` 배열과 바인드 그룹 둘. 1D 배열을 행으로 접는 것도 같다(`kernel::fold`) | 없음 |
| 3D 격자를 한 줄로 펴고 이웃은 인덱스 산술 | 커널 안에서 `load_x(gid ± 1)`, `± cx`, `± cx·cy`. 격자 크기는 params로 | 없음. `texelFetch`라 UV 0.01 보정이 필요 없다 |
| p, r, z, s를 RGBA 하나에 | vec4 배열 하나, 또는 f32 배열 넷. 넷으로 두면 한 채널만 바꾸는 패스가 나머지를 다시 쓰지 않아도 된다 | 없음 (출력은 드로우당 4개까지: `Profile::drawBuffers`) |
| A·s 7점 gather | 커널 + gather(`s`, `A` 또는 칸 종류) | 없음 |
| `p += αs`, `r −= αz`를 한 쿼드로 | 출력 둘인 커널, 또는 커널 둘을 퓨전한 Program | 없음 |
| α, β를 2×2 텍스처에 두고 다음 패스가 읽어 나눗셈 | 1원소 배열을 다음 커널이 `load_sigma(0)`으로 gather. `candidates.md`의 계획과 같은 구조 | 없음. 이 리포가 그 구조가 실제로 돈다는 근거다 |
| 내적: 점 C개를 한 픽셀에 가산 블렌드 | (a) gather 피라미드: n/k원소 디스패치가 k개씩 `load`로 더한다. 오늘 표현되고 쌍별 합이라 오차도 작다. (b) 1원소 디스패치가 `size_x()`만큼 루프: 갤럭시 커널이 96까지 하는 것과 같은 꼴 | reduction 헬퍼. 이 리포의 방식(래스터 블렌드)을 그대로 쓰려면 배열의 텍스처를 타깃으로 하는 래스터 패스와 float 블렌드가 필요하다(아래) |
| CG 한 반복 = 드로우 10개, 100회 고정 | 커맨드 버퍼에 반복문으로 기록. 리드백이 없으니 프레임이 막히지 않는다 | `repeat`는 파이프라인 하나만 되풀이한다. 서로 다른 커널의 묶음을 되풀이하는 명령은 없어서 100회면 명령 수백 개를 기록한다 |
| IPP 전처리 (쿼드 2회) | gather 커널 둘 | 없음 |
| IC(0) 삼각 풀이 (파면 패스 2N회) | `repeat` + `iter`로 "인덱스 ≤ iter인 칸만" 표현 가능 | 없음. 다만 이 리포의 수치가 하지 말라고 말한다 |
| P2G: 가산 블렌드 점 scatter 2회 + 정규화 쿼드 | 래스터 파이프라인의 `blend`/`blendFunc`(갤럭시가 `ONE, ONE`으로 쓴다), 정점 셰이더의 `texelFetch`(갤럭시 드로우), 정규화는 커널 | **배열의 텍스처를 색 첨부로 삼는 래스터 패스**: `PassDesc::fbo`는 GL 이름을 받으니 `Device::texture(id)`로 FBO를 직접 만들면 될 것 같지만 해 보지 않았다. **float 타깃 블렌드**: `caps().floatBlend`(`EXT_float_blend`)가 있어야 한다. 이웃 27칸은 `gl_VertexID` 산술로 드로우 한 번에 넣을 수 있다 |
| 칸 표시: 블렌드 없는 점 scatter | 위와 같은 래스터 경로 | 위와 같음 |
| G2P: 입자마다 격자 48번 읽기 | 입자 배열 위 커널 + 격자 gather. 오늘 된다 | 삼선형 보간을 커널 본문에 손으로 (`candidates.md`에 이미 적힌 한계) |
| 고정 dt, 고정 반복, 수렴 판정 없음 | — | 잔차를 화면에 내려면 float 스칼라 리드백 경로가 필요(픽셀 리드백은 RGBA8뿐, 버퍼 리드백은 미확인) |

**후보에 주는 것**

- **Jacobi vs CG**: 리드백 없는 PCG의 패스 목록이 여기 통째로 있다(§3의 7e). 세 가지를 가져갈 만하다. 스칼라를 1원소 텍스처에 두고 갱신 커널이 나눗셈까지 하는 구조,
  0·NaN 가드(`updateGuess`), GPU에 맞는 전처리자로 IPP. 비교 축은 "전처리 없음 / IPP"로 잡을 수 있다. 내적은 이 리포의 블렌드 방식 대신 gather 피라미드로 가면
  glcb에 새 래스터 경로 없이 되고 합의 순서도 정해진다.
- **PM / PIC-FLIP**: scatter는 "값×가중치"와 "가중치"를 따로 가산 블렌드로 쌓고 쿼드로 나누는 3단계라는 것, 그리고 압력 풀이가 프레임의 대부분이라는 것
  (README: 입자를 두 배로 해도 fps가 같다). glcb에서 이 후보의 선결 조건은 scatter 경로(래스터 → 배열 텍스처, `floatBlend`) 하나다.

## 7. 확인하지 못한 것

- 아무것도 실행하지 않았다. README의 fps 표, 라이브 데모, 수렴 여부는 읽은 것일 뿐이다.
- §4.1의 IPP 1단계가 덮어쓰기라는 관찰이 버그인지 의도인지, 그 전처리자가 README의 식과 같은지 모른다.
- §4.1의 IC(0) 파면 패스가 정확한 삼각 풀이인지는 [추정]이다.
- float 타깃에 대한 가산 블렌드: 이 리포는 `EXT_float_blend`를 청하지 않는다(2016년 코드). 오늘의 WebGL2에서 그 확장 없이 이 코드가 도는지 조회하지 않았다.
- WebGL1 경로(`OES_texture_float`만 청함)가 float 텍스처에 그릴 수 있는지는 구현에 달려 있고, 이 리포는 확인 코드가 없다.
- `tempTex`를 `texture2D(u_const, vec2(1,0))` 같은 가장자리 UV로 읽는 것이 모든 드라이버에서 의도한 텍셀을 고르는지 [추정: `NEAREST` + `CLAMP_TO_EDGE`라 그럴 것].
- 기본 문제 크기(§1)는 `index.js`의 식을 내가 계산한 값이다. 리포가 찍는 수(`console.log`)를 본 것이 아니다.
- `demo/bundle.js`(빌드 산출물)는 읽지 않았다. 배포된 데모가 이 소스와 같은지 모른다.
- `demo/painter.js`, `demo/renderer.js`는 드로우·블렌드·`readPixels` 호출만 훑었다.
- glcb 쪽: "배열의 텍스처에 래스터 패스로 그리기"와 "float 스칼라의 버퍼 리드백"은 `glcb/glcb.h`의 선언만 보고 적었다.

## 8. 읽은 파일

전부 읽음:
`README.md`, `LOG.md`, `PROPOSAL.md`, `package.json`,
`demo/index.js`, `demo/loop.js`, `demo/grid.js`, `demo/particles.js`, `demo/util.js`, `demo/bound.js`,
`demo/sim.js` (유니폼·속성 위치를 얻는 줄은 건너뜀),
`demo/shaders/include/grid.glsl`, `include/pcg.glsl`, `quad-vert`, `set-frag`,
`project-vert`, `project-frag`, `project-avg-frag`, `mark-vert`, `mark-frag`, `mark-edge-frag`,
`copy-frag`, `clearVel-frag`, `gravity-frag`, `boundary-frag`, `extrapolate-frag`,
`pressure-buildA-frag`, `pressure-setupA-vert`, `pressure-setupb-frag`, `pressure-ipp-frag`,
`pressure-precondition-frag`, `pressure-preconditionz-frag`, `pressure-sigma-vert`, `pressure-alpha-vert`,
`pressure-As-frag`, `pressure-applyA-vert`, `pressure-clearZ-frag`, `pressure-updateGuess-frag`,
`pressure-updateSearch-frag`, `pressure-recomputeResidual-frag`, `pressure-velocityUpdate-frag`,
`updateVel-vert`, `updateVel-frag`, `advect-vert`, `advect-frag`, `particle-vert`, `grid-vert`, `grid-point-vert`, `grid-point-frag`.

부분만: `demo/painter.js`, `demo/renderer.js`, `webpack.config.js` (grep).
읽지 않음: `demo/bundle.js`, `demo/shaders/particle-frag.glsl`, `grid-frag.glsl`, `img/`.

glcb 쪽에서 대조한 곳: `glcb/glcb.h` (`Pipeline::blendFunc`, `PassDesc`, `Device::texture`, `wrote`, `repeat`, `readBuffer`/`readPixels`, `caps().floatBlend`),
`glcb/kernel.h` (`Profile::drawBuffers`, `floatTargets`), `demo/galaxy.h`.
