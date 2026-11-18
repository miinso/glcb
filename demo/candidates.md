# 데모 후보와 선행 사례

glcb의 여러 면을 보여 줄 데모 후보 목록, 그리고 케이스 스터디로 읽어 볼 WebGL 구현 리포 목록이다.
작업 메모이며 확정된 계획이 아니다.

## 데모 후보

구현 가능성은 `glcb/kernel.h`와 README로만 확인했다. 실제로 돌려 본 것은 갤럭시뿐이다.

### 솔버·수치

| 후보 | 드러나는 면 | 지금 없는 것 |
|---|---|---|
| saxpy | 한 줄짜리 커널, 같은 커널을 버퍼(transform feedback)와 텍스처 양쪽에서 실행, CPU와 ulp 비교 | 없음. 벤치의 `blend` 스토리와 거의 겹쳐 데모보다는 README 첫 예제감 |
| Jacobi 반복 (2D Poisson/열) | 이웃 gather로 스텐실, `repeat`로 한 프레임에 수백 스텝, 복사 0회, 히트맵 | 잔차 노름을 내려면 reduction 필요 |
| (P)CG | 내적을 gather 피라미드로 줄이기, α·β를 1원소 배열에 두고 다음 커널이 gather(리드백 없이 GPU 안에서만 순환), `x += αp`와 `r -= αAp`를 한 드로우로 퓨전 | reduction 헬퍼. float32뿐이라 수렴은 1e-6 근처까지 |
| Jacobi vs CG 수렴 비교 (스파이크 있음: `race.h`) | 위 둘을 같은 문제에 나란히: 잔차 곡선과 GPU ms. 벤치의 solve 스토리 커널(`bench/solvers.h`)을 그대로 쓰고, 잔차 `b - A x`는 이 페이지의 커널과 리덕션으로 원소 하나로 줄여 프레임마다 float 두 개만 읽는다 | 잔차 리드백이 동기 `readPixels`라 프레임마다 GPU를 기다린다(Chrome이 "GPU stall due to ReadPixels"라고 알린다). 커맨드 버퍼의 비동기 리드백은 RGBA8뿐 |
| prefix sum / reduce / dot | `iter`를 쓰는 `repeat`(스텝 k가 `i - 2^iter`를 gather), 다른 데모의 부품 | 없음 |
| bitonic 정렬 | scatter 없이 gather만으로 정렬, U32 키의 비트 단위 정확성 | 없음 (스파이크 있음: `sort.h`). 100만 쌍에 210패스, Radeon에서 약 100 ms |

### 시뮬레이션

| 후보 | 드러나는 면 | 지금 없는 것 |
|---|---|---|
| 갤럭시 (스파이크 있음: `galaxy.h`) | 작은 배열을 큰 배열이 gather, 스텝이 쓴 텍스처에서 바로 그리기, GPU 타이머 | — |
| 천 (PBD/질량-스프링) | 제약 투영을 `repeat`로, 위치 텍스처를 인덱스 드로우가 읽어 메시로 렌더, 깊이 테스트 | 없음 |
| 2D 유체 (stable fluids) | 커널 여러 개를 한 커맨드 버퍼에 순서대로, 압력 풀이에 Jacobi `repeat`, 출력 여러 개 | 선형 보간을 커널 안에서 직접 해야 함 |
| Life / Gray-Scott | 정수 배열 경로, CPU와 해시로 비트 일치 확인(Life) | 없음. 가장 쌈 |
| 입자-격자 중력 (PM), PIC/FLIP | 입자를 가산 블렌드 점으로 격자에 뿌리기(래스터로 scatter) → Poisson 풀이 → 힘을 gather | 배열의 텍스처를 타깃으로 하는 래스터 패스는 `PassDesc::fbo`로 된다(확인: `studies/checks.md`). 남는 것은 접기 문제, float 블렌드(`caps().floatBlend`). 가장 큼 |

### 커맨드 버퍼·ECS

| 후보 | 드러나는 면 | 지금 없는 것 |
|---|---|---|
| 드로우 10만 개 | 상태 필터가 걸러낸 GL 호출 수, 서브밋당 UBO 한 번, 멀티 드로우와 폴백 | 없음 |
| 픽킹 | 펜스 기반 비동기 리드백(프레임을 멈추지 않고 마우스 밑 픽셀 읽기) | 없음 |
| Flecs boids | 워커 스레드마다 스트림에 기록하고 Submit 단계에서 재생 | wasm은 `threads = "off"`라 멀티스레드는 데스크탑에서만 |

### 후보들에 공통으로 걸리는 한계

- reduction: 전용 기능은 없고 gather 커널로 표현은 된다. CG, Jacobi 잔차, 수렴 그래프가 전부 여기에 걸린다.
- scatter: 임의 인덱스에 쓰기가 없다. 히스토그램·격자 뿌리기는 가산 블렌드 점 드로우로 돌아가야 한다.
  `kernel::fold`가 큰 배열을 4096 텍셀 행으로 접어서, 격자의 이웃이 이웃 텍셀이 아니다: 1px보다 큰 점 하나로
  이웃 셀들을 덮는 방식(dli)은 지금의 접기로는 안 된다 (`studies/dli-fluid.md`).
- 가변 길이 출력(압축, 이웃 리스트): 없다. 다만 이웃 탐색에는 필요 없다: 정렬한 뒤 셀마다 이진 탐색으로
  시작·끝을 찾으면 gather만으로 된다 (`studies/aadebdeb-sort.md`).
- 스칼라 리드백: 커맨드 버퍼의 픽셀 리드백은 RGBA8뿐이다. CG 풀이 자체는 리드백이 필요 없고(austinEng),
  잔차를 화면에 보이려면 float/정수 `readPixels`가 필요한데, glcb의 컨텍스트에서 되는 것을 확인했다(`studies/checks.md`).
  커맨드 버퍼를 거치는 비동기 경로는 아직 RGBA8뿐이다.

### 추천 묶음 (미확정)

1. Jacobi vs CG — 솔버 쪽 대표. reduction을 먼저 만들게 되고 그 부품(prefix sum/dot)이 따라온다.
2. 갤럭시 — 계산 결과를 복사 없이 그리는 면.
3. Life — 정수 경로와 비트 일치.
4. Flecs boids + 픽킹 — 커맨드 버퍼와 ECS 면. 데스크탑 창 앱이 필요해지는 유일한 항목.

## 선행 사례: 읽어 볼 리포

2026-11-18에 GitHub 리포 검색과 웹 검색으로 식별했다. 이름·별 수·마지막 푸시·라이선스는 GitHub이 돌려준 값이다.
"방법" 칸은 리포 설명과 검색 결과 요약에서 온 것이다. **소스로 확인**이라 적힌 행만 소스를 읽은 것이고, 그 내용은 `studies/`에 있다.
"라이선스 없음"은 GitHub이 라이선스 파일을 찾지 못했다는 뜻이다: 읽고 배우는 것은 되지만 코드를 가져올 수는 없다.

### 케이스 스터디 (소스를 읽은 것)

| 파일 | 대상 | 한 줄 |
|---|---|---|
| `studies/austineng-pic-flip.md` | `austinEng/WebGL-PIC-FLIP-Fluid` @ 25bab55 | PCG를 GPU 안에서만 돌린다. 내적은 모든 셀을 한 픽셀에 가산 블렌드로 그려서 구한다 |
| `studies/dli-fluid.md` | `dli/fluid` @ ac3ee55 | scatter는 z-슬라이스마다 점 스프라이트를 가산 블렌드로. 압력은 Jacobi 50회 |
| `studies/gpu-io.md` | `amandaghassaei/gpu-io` @ 14a6081 | 프래그먼트 셰이더 전용 즉시 모드 라이브러리. reduction 없음, float/정수 리드백 있음 |
| `studies/aadebdeb-sort.md` | `aadebdeb/WebGL2_BitonicSort` @ 9a91013, `WebGL2_GPGPU_NeighborSearch` @ dbff09c | 정렬은 패스당 드로우 하나, 셀 표는 이진 탐색으로 scatter 없이 |
| `studies/tfjs-webgl.md` | `tensorflow/tfjs` @ 7f5309f의 WebGL 백엔드 | 커널은 본문 + 생성된 샘플러, reduction은 √N 창의 여러 패스, 스칼라는 1×1 텍스처로 다음 프로그램에 |
| `studies/checks.md` | 위 스터디들이 확인하지 못한 것 | 돌려서, 또는 다시 읽어서 확인한 기록 |

### 1순위: 사용자가 든 방법(PCG, Jacobi, PIC/FLIP)에 직접 닿는 것

| 리포 | ★ | 마지막 푸시 | 라이선스 | 방법 (미확인) | 볼 것 |
|---|---|---|---|---|---|
| `austinEng/WebGL-PIC-FLIP-Fluid` | 192 | 2017-01 | 없음 | **소스로 확인**: PIC/FLIP, 전처리 CG(Incomplete Poisson, IC(0) 변형도 있음), 고정 100회 | `studies/austineng-pic-flip.md` |
| `dli/fluid` | 1220 | 2020-09 | MIT | **소스로 확인**: 3D PIC/FLIP, Jacobi 고정 50회, 점 스프라이트 scatter (WebGL1 + 확장) | `studies/dli-fluid.md` |
| `amandaghassaei/FluidSimulation` | 304 | 2023-03 | MIT | 격자-입자 혼합 유체 | 격자와 입자 사이 전달 |
| `PavelDoGreat/WebGL-Fluid-Simulation` | 16851 | 2024-11 | MIT | stable fluids, Jacobi 압력 | 가장 널리 읽힌 Jacobi 루프, 반정밀도/선형 필터 폴백 |
| `piellardj/navier-stokes-webgl` | 48 | 2024-06 | 없음 | stable fluids | 같은 문제의 다른 구성 |
| `zcyemi/webgl2-stablefluids` | 19 | 2020-06 | 없음 | stable fluids, WebGL2 | WebGL2 전용 구현 |
| `mharrys/fluids-2d` | 483 | 2017-01 | 불명확 | stable fluids (three.js) | |
| `jwagner/fluidwebgl` | 193 | 2022-12 | 없음 | 유체 | |
| `haxiomic/GPU-Fluid-Experiments` | 3069 | 2019-03 | GPL-3.0 | 유체 + 입자 (Haxe) | GPL: 읽기만 |

웹 검색에 나온 리포 밖 자료: Mirko Heidemann의 SFU 페이지가 MIC 전처리 CG 압력 풀이를 WebGL로 옮겼다고 적고 있다
(`sfu.ca/~mheideme/fluid/fluid_simulation.html`, 소스 공개 여부 미확인).

### 2순위: GPGPU 라이브러리 (glcb와 같은 자리에 있는 것)

| 리포 | ★ | 마지막 푸시 | 라이선스 | 무엇 | 볼 것 |
|---|---|---|---|---|---|
| `amandaghassaei/gpu-io` | 1494 | 2024-01 | MIT | WebGL1/2 GPGPU 라이브러리와 물리 예제 | API 모양, 폴백 처리, 예제 목록 |
| `tensorflow/tfjs` (이미 받아 둠) | — | — | Apache-2.0 | WebGL 백엔드 | reduction 구현, 텍스처 패킹 |
| `gpujs/gpu.js` | 15530 | 2026-11 | MIT | JS 함수를 셰이더로 | 커널 기술 방식 |
| `turbo/js` | 2652 | 2019-08 | MIT | 최소 GPGPU | |
| `kaboudian/abubujs` | 9 | 2024-10 | MIT | 수치 시뮬레이션용 WebGL2 라이브러리 (심장 전기생리 논문 배경) | 수치해석 쪽이 쓰는 방식 |
| `npny/webgpgpu` | 8 | 2017-03 | 없음 | WebGL2 GPGPU | |
| `tsherif/picogl.js` | 797 | 2023-01 | MIT | WebGL2 렌더링 라이브러리 | transform feedback 예제 |
| `mrdoob/three.js` | 118770 | 2026-11 | MIT | `GPUComputationRenderer`와 예제 | |
| `gfxfundamentals/webgl2-fundamentals` | 1979 | 2026-10 | BSD-3 | GPGPU 강의 | |

### 3순위: 방법별 단일 구현

| 리포 | ★ | 마지막 푸시 | 라이선스 | 방법 (미확인) |
|---|---|---|---|---|
| `aadebdeb/WebGL2_BitonicSort` | 3 | 2019-05 | MIT | bitonic 정렬 |
| `aadebdeb/WebGL2_GPGPU_NeighborSearch` | 3 | 2019-05 | MIT | 정렬 기반 이웃 탐색 |
| `aadebdeb/WebGL2_GPGPU_SPH` | 3 | 2019-05 | MIT | SPH + 이웃 탐색 |
| `aadebdeb/WebGL2_GPGPU_Boids` | 6 | 2019-05 | MIT | boids + 이웃 탐색 |
| `robert-leitl/gpgpu-2d-sph-fluid-simulation` | 11 | 2022-11 | MIT | 2D SPH, WebGL2 |
| `loganzartman/wavescape` | 3 | 2023-08 | MIT | SPH, WebGL2 |
| `randerka/lattice-boltzmann-simulator` | 22 | 2023-03 | 불명확 | LBM, WebGL2 |
| `amandaghassaei/MassSpringShader` | 40 | 2023-03 | MIT | 질량-스프링-댐퍼 |
| `amandaghassaei/OrigamiSimulator` | 1414 | 2026-10 | MIT | 접힘 제약 시뮬레이션 |
| `amandaghassaei/ConwayShader` | 22 | 2023-03 | MIT | Life |
| `skeeto/webgl-game-of-life` | 100 | 2016-01 | Unlicense | Life |
| `piellardj/reaction-diffusion-webgl` | 46 | 2023-06 | MIT | Gray-Scott |
| `Czxck001/webgl-snow` | 1 | 2019-05 | MIT | MPM (Stomakhin 2013) |
| `evanw/webgl-water` | 1287 | 2022-12 | 없음 | 높이장 물 |
| `dli/waves` | 1116 | 2018-05 | MIT | FFT 해양 |
| `saharan/works` | 1489 | 2025-01 | MIT | 여러 물리 데모 (Haxe) |
| `pwambach/webgl2-particles` | 16 | 2020-11 | 없음 | transform feedback 입자 |

### 참고: WebGL이 아닌 것 (비교 대상)

| 리포 | ★ | 무엇 |
|---|---|---|
| `Wumpf/blub` | 492 | Rust/wgpu, PIC/FLIP/APIC, **전처리 CG 압력 풀이를 GPU에서**. 반복 횟수 제어(잔차를 CPU로 되돌리는 문제)를 다룸 |
| `matsuoka-601/WebGPU-Ocean` | 573 | WebGPU MLS-MPM. 입자→격자를 `atomicAdd`로 |
| `kishimisu/WebGPU-Fluid-Simulation` | 135 | WebGPU stable fluids |

### 찾지 못한 것

- WebGL2로 CG를 GPU에서 푸는 독립 리포: "webgl conjugate gradient" 검색에 해당하는 것이 나오지 않았다.
  `austinEng/WebGL-PIC-FLIP-Fluid`는 소스로 확인했다: PCG를 GPU에서 풀고 스칼라가 CPU로 돌아오지 않는다.
  다만 셰이더는 전부 GLSL ES 1.00이고 WebGL2 컨텍스트는 `RGBA32F` 타깃에만 쓴다.
- multigrid, WebGL2 천(PBD/XPBD): 검색에 잡힌 것은 WebGPU나 네이티브뿐이었다.
- 웹 검색 요약에 나온 `epok-tech`의 WebGL1 MLS-MPM(`gl-mpm`, `gl-gpgpu`)은 그 이름의 공개 리포로 확인되지 않았다.
