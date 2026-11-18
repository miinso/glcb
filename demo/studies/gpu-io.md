# 선행 사례: gpu-io

`amandaghassaei/gpu-io`를 소스로 읽은 기록이다. glcb와 같은 자리(WebGL 위의 GPGPU)에 있는 라이브러리라서
알고리즘 하나가 아니라 설계를 비교한다. 경로와 줄 번호는 커밋 `14a6081` 기준이고, 저장소 안의 코드는 하나도 실행하지 않았다.
"읽음"은 소스에서 확인한 것, "추정"은 거기서 이끌어 낸 것이다.

## 1. 한눈에

| 항목 | 값 |
|---|---|
| 무엇 | WebGL1/2 위에서 텍스처를 상태로 쓰는 GPGPU 라이브러리. TypeScript, npm `gpu-io` 0.2.7 (`package.json`) |
| 커밋 | `14a60817` (2024-01-31) |
| 라이선스 | MIT (`LICENSE.txt`). 의존: `@amandaghassaei/type-checks`, `@petamoriken/float16`, `changedpi`, `file-saver` |
| 대상 | WebGL2 + GLSL 3.00 es가 기본, 없으면 WebGL1 + GLSL 1.00으로 자동 변환 (`GPUComposer.ts:316-345`) |
| 크기 | `src/` 8,904줄 (17개 파일 + GLSL 문자열 7개), 최소화 번들 약 140 KB |
| 계산 방식 | **프래그먼트 셰이더만.** 정점 셰이더는 라이브러리가 쥐고 사용자는 못 넣는다 (README "Limitations") |
| 쓰지 않는 것 | transform feedback, 3D 텍스처, UBO, VAO, 타이머 쿼리, 가산 블렌딩 (`src/` 전체에 해당 호출 없음 — grep으로 확인) |
| 테스트 | mocha + karma + 헤드리스 Chrome (`tests/mocha/`), 그리고 기기별 수동 페이지와 그 결과 PNG (`tests/README.md`, `tests/results/`) |
| 상태 | README "Development": 2022-10 이후 저자는 다른 일로 옮겼고 WebGPU 이후 재설계를 미뤄 둠 |

## 2. 모델: 레이어, 프로그램, 스텝

객체는 셋이다. 전부 즉시 실행이고 커맨드 버퍼는 없다.

### GPULayer — 상태 한 덩어리 (`GPULayer.ts`)

| 속성 | 내용 | 근거 |
|---|---|---|
| `dimensions` | `[w, h]`면 2D, 숫자 하나면 1D 배열 | `GPULayer.ts:267` 생성자 |
| 1D의 접기 | `width = ceil(sqrt(length))`, `height = ceil(length / width)`. 2의 거듭제곱이 아니다 (예전 코드는 주석 처리) | `GPULayerHelpers.ts:83` `calcGPULayerSize` |
| `numComponents` | 1–4. 3이면 내부는 RGBA (RGB는 렌더 타깃이 못 됨) | `GPULayerHelpers.ts:220` `getGLTextureParameters` |
| `type` | `HALF_FLOAT FLOAT UNSIGNED_BYTE BYTE UNSIGNED_SHORT SHORT UNSIGNED_INT INT` | `constants.ts:83` |
| `filter` | `NEAREST`/`LINEAR`. 2D float는 기본 `LINEAR`, 1D와 정수는 `NEAREST`. 정수에 `LINEAR`는 예외 | `GPULayer.ts` 생성자 |
| `wrapX/Y` | `CLAMP_TO_EDGE`/`REPEAT` | `constants.ts:106` |
| `numBuffers` | 같은 모양의 텍스처를 몇 장 둘지. 자기 자신을 읽고 쓰려면 2 이상, 파동 방정식처럼 두 스텝 전이 필요하면 3 | `GPULayer.ts:515` `_initBuffers` |

핑퐁은 **레이어가 소유한다.** `_bufferIndex`가 현재 장을 가리키고, 전체 화면 스텝이 그 레이어에 쓰면
`_prepareForWrite(true)`가 인덱스를 하나 올린 뒤 그 장에 그린다 (`GPULayer.ts:645`, `GPUComposer.ts:704` `_setOutputLayer`).
입력 텍스처는 그 전에 잡아 두므로(`GPUComposer.ts:604` `_drawSetup`, "CAUTION: the order of these next few lines is important")
`input: state, output: state`라고만 쓰면 된다. `currentState`, `lastState`, `getStateAtIndex(i)`로 특정 장을 입력에 넣을 수 있다 (`GPULayer.ts:591-640`).
버퍼가 한 장뿐인데 입력과 출력이 같으면 예외다 (`GPUComposer.ts:728-729`).

1D 레이어에서 길이를 넘는 나머지 텍셀도 그대로 계산된다. `discard`는 `Programs.ts:558` 한 곳(감싼 선분 색칠)에만 있다.

### GPUProgram — 프래그먼트 셰이더 하나 (`GPUProgram.ts:59`)

- 입력은 `fragmentShader` 문자열(또는 문자열 배열), `uniforms`, `compileTimeConstants`(→ `#define`).
- 셰이더는 `in vec2 v_uv`를 받고 `out` 변수에 쓴다. 텍스처는 `texture(u_x, uv)`로 읽는다: 좌표는 **정규화 UV**이고 `texelFetch`는 쓰지 않는다. 1D 레이어 인덱스는 `index1DToUV(index, dimensions)`로 UV로 바꾼다 (`polyfills.ts:481`, `docs/GLSL.md`).
- 샘플러 유니폼의 값은 `step`에 넘긴 `input` 배열에서의 **위치**다 (`u_state: 0`이면 `input[0]`).
- GPUProgram 하나에 WebGLProgram이 여러 개 달린다: 정점 셰이더 종류 × 입력 레이어별 폴리필 플래그 조합마다 따로 컴파일해 캐시한다 (`GPUProgram.ts:291` `_getProgramWithName`, 키는 `name + vertexID + _IN{i}_{wrapX}_{wrapY}_{filter}`).
- 유니폼 값은 프로그램별로 캐시하고 바뀌었을 때만 GL에 보낸다 (`GPUProgram.ts:491` `_cacheUniformValue`). 정점 유니폼은 캐시하지 않는다 (`GPUProgram.ts:667` 주석 "Don't cache vertex uniforms for now").

### 스텝 — GPUComposer의 메서드 (`GPUComposer.ts`)

| 메서드 | 그리는 것 | 줄 |
|---|---|---|
| `step` | 전체 화면 사각형 (`TRIANGLE_STRIP` 4점) | 897 |
| `stepBoundary` | 가장자리 1픽셀 테두리 (`LINE_LOOP`, 또는 `edges`로 고른 변만 `LINES`) | 943 |
| `stepNonBoundary` | 테두리를 뺀 안쪽 | 1014 |
| `stepCircle` | 원 (`TRIANGLE_FAN`). 터치 입력용 | 1066 |
| `stepSegment` | 굵은 선분, 둥근 끝 선택 | 1132 |
| `stepRect` | 사각형 (`stepSegment`를 부른다) | 1217 |
| `drawLayerAsPoints` | 레이어에 든 위치마다 점 하나 | 1587 |
| `drawLayerAsVectorField` | 2성분 레이어를 격자 간격마다 선분으로 | 1796 |
| `drawLayerAsMesh` | 레이어에 든 위치를 정점으로 하는 삼각형, `GPUIndexBuffer`로 인덱스 가능 | 1884 |

모두 `output`이 없으면 캔버스에, 있으면 그 레이어의 FBO에 그린다. `output`은 배열일 수 있다(§5의 MRT).
`stepPolyline`, `drawLayerAsLines`는 통째로 주석 처리돼 있다 (`GPUComposer.ts:1251-1569`, `1679-1781`).

**부분 영역 스텝의 숨은 비용**(읽음): 전체 화면이 아닌 스텝이 입력과 같은 레이어에 쓰면, 먼저 복사 프로그램으로 전체를 다음 장에 옮기고
(`_passThroughLayerDataFromInputToOutput`, `GPUComposer.ts:691`, 주석 "TODO: figure out the fastest way to copy a texture") 그 위에 덧그린다.
즉 `stepCircle` 한 번이 전체 화면 드로우 한 번을 더 낸다.

## 3. 타입과 폴백

### 내부 포맷 (`GPULayerHelpers.ts:220` `getGLTextureParameters`, 읽음)

| 요청 타입 | WebGL2 + GLSL3 | WebGL2 + GLSL1 / WebGL1 |
|---|---|---|
| `FLOAT` | `R32F / RG32F / RGBA32F` | WebGL1: `RGBA` + `FLOAT` (`OES_texture_float`) |
| `HALF_FLOAT` | `R16F / RG16F / RGBA16F` | WebGL1: `RGBA` + `HALF_FLOAT_OES` |
| `UNSIGNED_BYTE`, `BYTE` | `R8UI…RGBA8UI`, `R8I…RGBA8I` | **`HALF_FLOAT`로 바꿔 저장** (±2048까지 정확) |
| `UNSIGNED_SHORT`, `SHORT` | `R16UI…`, `R16I…` | **`FLOAT`로 바꿔 저장** |
| `UNSIGNED_INT`, `INT` | `R32UI…`, `R32I…` | **`FLOAT`로 바꿔 저장**: 절댓값 16,777,216까지만 정확 |

정수를 float로 바꾸는 판단은 `shouldCastIntTypeAsFloat` (`GPULayerHelpers.ts:198`)이고, 한계는 경고 문구와 상수로 박혀 있다
(`constants.ts:442-450` `MAX_HALF_FLOAT_INT = 2048`, `MAX_FLOAT_INT = 16777216`; `getGPULayerInternalType`, `GPULayerHelpers.ts:751`).
WebGL1은 채널 수와 무관하게 항상 RGBA 4채널이다.

### float에 그릴 수 있는지 (`GPULayerHelpers.ts:751` `getGPULayerInternalType`, 읽음)

1. WebGL2면 `EXT_color_buffer_float`를 켠다. 없으면 `HALF_FLOAT`로 내린다.
2. 확장이 있어도 믿지 않고 `testWriteSupport` (`GPULayerHelpers.ts:501`)로 10×10 텍스처를 FBO에 붙여 `checkFramebufferStatus`를 본다. 실패하면 `HALF_FLOAT`로 내린다.
3. `HALF_FLOAT`는 `EXT_color_buffer_half_float`, 없으면 `EXT_color_buffer_float`를 켠다(주석: Firefox 104 on Mac은 앞의 것이 없다). 그래도 못 쓰면 에러 콜백.

모바일/iOS 전용 분기는 소스에 없다. 위의 "붙여 보고 내리기"가 그 역할을 하고, 결과는 `tests/README.md`의 기기별 표에 기록돼 있다
(예: iPad와 iPad Mini는 float 선형 필터가 네이티브로 안 됨).

### 필터와 래핑 (`GPULayerHelpers.ts:123-196`, `569` `testFilterWrap`, 읽음)

`LINEAR`나 `REPEAT`를 요청하면 3×3 텍스처에 값을 넣고 실제로 한 번 그려 읽어서, 기대값과 상대오차(`FLOAT` 1e-4, `HALF_FLOAT` 1e-2, 정수 0)
안에 드는지 본다. 안 되면 GL에는 `NEAREST`/`CLAMP_TO_EDGE`를 걸고 **프래그먼트 셰이더에서 흉내 낸다**:

- `texturePolyfill` (`polyfills.ts:49`)이 소스의 `texture(u_name, …)`를 정규식으로 `GPUIO_TEXTURE_POLYFILL{i}(u_name, …)`로 바꾸고,
  입력 i의 `GPUIO_WRAP_X{i}`, `GPUIO_WRAP_Y{i}`, `GPUIO_FILTER{i}` `#define`에 따라 그대로 읽기 / `fract`로 감싸기 / 네 번 읽어 `mix`하는 쌍선형 보간 중 하나를 고른다.
- 그래서 샘플러를 함수 인자로 넘겨 `texture(sampler, uv)`를 부르면 폴리필이 못 잡는다 (README "Limitations").

### GLSL3 → GLSL1 (`utils.ts:570-680`, `regex.ts`, `polyfills.ts:250`, 읽음)

정규식 치환이다: `#version`/`precision`/주석 제거 → `isampler2D`·`usampler2D` → `sampler2D`, `uint` → `int`, `texture(` → `texture2D(`,
`in` → `varying`, `out x; … x = e;` → `gl_FragColor = vec4(e, 0, …);` (`regex.ts:192` `glsl1FragmentOut`).
GLSL1에 없는 함수(`round`, `trunc`, 정수 `abs/min/max`, 행렬식, 쌍곡선 함수 등)는 문자열로 덧붙인다 (`GLSL1Polyfills`).
`%`, `<<`, `&` 같은 연산자는 치환하지 못하므로 사용자가 `modi`, `bitshiftLeft`, `bitwiseAnd8` 같은 함수로 쓰게 한다 (`polyfills.ts:491-600`, `docs/GLSL1_Support.md`).

### 정밀도

셰이더 머리에 `precision highp float/int`를 넣되 `GL_FRAGMENT_PRECISION_HIGH`가 없으면 `mediump` (`glsl/common/precision.ts`).
`highp`를 못 쓰는 기기에서는 사용자 소스의 `highp`도 `mediump`로 바꾼다 (`utils.ts:648` `preprocessFragmentShader`).
`mediump`가 실제 몇 비트인지는 1픽셀을 그려 읽어서 잰다 (`utils.ts:357` `test1PxCalc`; 주석: Safari가 `getShaderPrecisionFormat`을 틀리게 보고해서).

## 4. scatter·그리기 계열 스텝

| 메서드 | 위치는 어디서 | scatter인가 |
|---|---|---|
| `drawLayerAsPoints` | 정점 셰이더가 `gl_VertexID`로 UV를 만들어 위치 레이어를 `texture()`로 읽는다. 정점 버퍼가 없다. GLSL1에서는 0,1,2…를 담은 float 버퍼를 속성으로 쓴다 (`glsl/vertex/LayerPointsVertexShader.ts`) | **그렇다.** 레이어에 든 좌표가 쓰는 자리를 정한다 |
| `drawLayerAsMesh` | 같은 방식, 삼각형으로 | 그렇다 (면적 단위) |
| `drawLayerAsVectorField` | 격자 간격마다 벡터 레이어를 읽어 선분 | 아니다 (시각화) |
| `stepCircle/Segment/Rect` | CPU가 준 좌표 | 아니다 (영역 한정 스텝) |

`drawLayerAsPoints`의 세부(읽음, `GPUComposer.ts:1587-1680`):

- 위치 레이어는 2성분 `[x, y]`(픽셀 단위) 또는 4성분 `[x, y, dx, dy]`. 4성분이면 정점 셰이더가 둘을 더해 쓴다 (`GPUIO_VS_POSITION_W_ACCUM`).
  절대 위치와 누적 변위를 따로 두어 큰 좌표에 작은 이동을 더할 때의 float 손실을 줄이는 장치다. 예제들은 변위가 커지면 절대 위치에 합친다(§6).
- 프래그먼트 셰이더는 `v_index`(점 번호), `v_uv_position`(그 점의 속성 레이어 UV), `v_position`, `v_uv`(화면 UV)를 받는다 (`docs/GLSL.md`). 다른 1D 레이어에 든 점별 속성을 읽을 수 있다.
- `wrapX/wrapY`로 좌표를 감싸고, `count`로 앞의 몇 개만 그리고, `pointSize`를 준다.

**누적은 안 된다**(읽음). 블렌딩은 `blendAlpha` 하나뿐이고 고정으로 `SRC_ALPHA, ONE_MINUS_SRC_ALPHA`다 (`GPUComposer.ts:654` `_setBlendMode`).
`ONE, ONE`은 라이브러리 어디에도 없다. 그래서 gpu-io의 scatter는 "겹치면 마지막 것이 이긴다":

- `physarum`의 침착은 `addValueProgram`(출력 = `u_value` + **이전 장의** 그 픽셀 값, `Programs.ts:112`)을 점으로 그린다.
  한 픽셀에 입자 둘이 떨어져도 `이전 값 + depositAmount`가 두 번 쓰일 뿐 `+ 2·depositAmount`가 되지 않는다(추정: 드로우 안에서 입력은 이전 장으로 고정이므로).
- 질량을 보존해야 하는 P2G(PIC/FLIP, PM 중력, 히스토그램)에는 이대로 못 쓴다.

## 5. reduction과 리드백

### reduction

**없다**(읽음). `src/`에 sum, dot, norm, min/max, 피라미드 축소에 해당하는 것이 없고, 내장 프로그램은
복사·더하기·상수 더하기/곱하기·값 채우기·색 채우기·0 채우기·렌더 3종뿐이다 (`Programs.ts`: `copyProgram`, `addLayersProgram`, `addValueProgram`,
`multiplyValueProgram`, `setValueProgram`, `setColorProgram`, `zeroProgram`, `renderRGBProgram`, `renderAmplitudeProgram`, `renderSignedAmplitudeProgram`).
예제 중 잔차나 수렴을 재는 것도 없다: `fluid`의 Jacobi는 횟수가 상수다(§6).
사용자가 직접 하려면 크기가 다른 레이어로 `step`을 이어 붙이면 된다(추정: 출력 크기가 뷰포트를 정하므로 가능, `GPUComposer.ts:842` `_widthHeightForOutput`).

### 리드백 (`GPULayer.ts:774-945`, `utils.ts:805-876`, 읽음)

| 경로 | 동작 |
|---|---|
| `getValues()` | 현재 장을 FBO에 묶고 **동기** `gl.readPixels`. 프레임을 멈춘다 |
| `getValuesAsync()` | WebGL2에서만 비동기: `PIXEL_PACK_BUFFER`에 `readPixels` → `fenceSync` + `flush` → `clientWaitSync(…, 0)`을 10 ms 간격 `setTimeout`으로 폴링 → `getBufferSubData`. WebGL1이면 `getValues()`로 떨어진다 |

- **float 텍스처를 그대로 읽는다**: `FLOAT`는 `RGBA` + `FLOAT`, 정수는 `RGBA_INTEGER` + `UNSIGNED_INT`/`INT`로 `readPixels`한다 (`_getValuesSetup`, `GPULayer.ts:774`). `HALF_FLOAT`도 `FLOAT`로 읽고, 안 되면 `Uint16Array`로 읽어 `getFloat16`으로 푼다.
- 항상 레이어 전체를 4채널로 읽고 CPU에서 `numComponents`만큼 추린다 (`_getValuesPost`). 부분 영역 읽기는 없다.
- 비동기 경로는 호출마다 PBO를 만들고 지운다. 요청 큐나 슬롯은 없다: 호출자가 `await` 한다.

### 여러 출력, 3D, transform feedback

| 기능 | gpu-io | 근거 |
|---|---|---|
| 여러 출력(MRT) | WebGL2 + GLSL3에서 `output: [a, b]`와 `layout(location = k) out`. 상한 16. 텍스처 조합마다 FBO를 캐시 | `framebuffers.ts:9-80`, `GPUComposer.ts:756-770` |
| MRT 폴백 | GLSL1이면 셰이더를 출력별로 쪼개 자식 프로그램을 만들고 **출력마다 한 번씩 다시 그린다** | `regex.ts:192`, `GPUProgram.ts:735` `GPUProgramChild`, `GPUComposer.ts:865` `_iterateOverOutputsIfNeeded` |
| 3D 텍스처 | 없음. README가 미지원이라고 명시 | README "Limitations" |
| transform feedback | 없음. README에 이유: 2D 장(field)이 주 용도, WebGL1 지원, API 단순화, WebGPU를 기다림 | README "Transform Feedback" |

### 상태와 오류

- **GL 상태 필터가 없다**(읽음). 스텝마다 `useProgram`, `activeTexture`+`bindTexture`, `bindFramebuffer`, `viewport`, `bindBuffer`, `vertexAttribPointer`, `enableVertexAttribArray`를 무조건 부른다 (`_drawSetup`, `_setOutputLayer`, `_setVertexAttribute`). 속성 위치 캐시는 읽는 줄이 주석 처리돼 있어 드로우마다 `getAttribLocation`을 부른다 (`GPUComposer.ts:786-796`).
- 캐시되는 것: 유니폼 값(프로그램별), 유니폼 위치, 컴파일된 셰이더·프로그램, FBO(텍스처 조합별 `WeakMap`), 확장 조회 결과.
- 블렌딩은 드로우 뒤에 끈다 (`_drawFinish`). 깊이 테스트는 생성자에서 한 번 끈다.
- three.js와 컨텍스트를 나눠 쓸 때는 사용자가 `undoThreeState()` / `resetThreeState()`를 프레임마다 부른다 (`GPUComposer.ts:2034-2066`).
- 검사는 JS 쪽이 두텁다: 모든 공개 메서드가 인자 키와 타입을 확인하고 틀리면 예외를 던진다 (`checks.ts`의 `checkValidKeys`, `checkRequiredKeys`).
- GL 쪽 실패(컨텍스트 없음, 컴파일·링크 실패, FBO 불완전, 필수 확장 없음)는 `errorCallback`으로 간다. 한 번 불리면 `_errorState`가 서고 **이후 스텝은 조용히 반환한다** (`GPUComposer.ts:292-299`, `916`). 셰이더 컴파일 상태는 프로그램의 첫 컴파일에서만 확인한다 (`utils.ts:163` `compileShader`). `gl.getError`는 텍스처·FBO 생성 실패 메시지에만 쓰인다.

## 6. 예제별 패스 순서

### fluid (`examples/fluid/index.js`) — stable fluids + 추적 입자

속도장은 캔버스의 1/8 해상도(`VELOCITY_SCALE_FACTOR = 8`), float 2성분, `LINEAR` + `REPEAT`.

| # | 스텝 | 읽기 → 쓰기 | 비고 |
|---|---|---|---|
| 1 | `step` advection | velocity, velocity → velocity | semi-Lagrangian. 보간은 `LINEAR` 필터에 맡김 |
| 2 | `step` divergence2D | velocity → divergence | |
| 3 | `step` jacobi **×3** | pressure, divergence → pressure | `NUM_JACOBI_STEPS = 3` 고정, α = −1, β = 0.25. 잔차 확인 없음. 압력을 0으로 되돌리지 않고 지난 프레임 값에서 이어감 |
| 4 | `step` gradientSubtraction | pressure, velocity → velocity | |
| 5 | `step` ageParticles | age → age | `SHORT` 1D 레이어, `stepi` 폴리필 |
| 6 | `step` fadeTrails | trails → trails | |
| 7 | (`step` advectParticles → `drawLayerAsPoints`) **×3** | positions, velocity, age, initial → positions; 점 → trails | RK2. 위치는 4성분(절대 + 변위), 변위²이 20을 넘으면 합침. 점은 블렌딩 없이 덮어씀 |
| 8 | `step` renderTrails | trails → 캔버스 | |

터치는 `stepSegment`로 속도장에 힘을 더한다. 입자는 최대 100,000개. 경계는 `REPEAT`뿐이고 벽이 없다.

### physarum (`examples/physarum/index.js`) — 입자가 격자에 침착

| # | 스텝 | 읽기 → 쓰기 | 비고 |
|---|---|---|---|
| 1 | `step` updateParticles | heading, positions, trail → **[heading, positions]** | 출력 둘(MRT). 입자 수는 화면 픽셀 × 0.35 |
| 2 | `drawLayerAsPoints` deposit | positions, trail → trail | `addValueProgram`. 입력과 출력이 같고 부분 그리기라 **전체 복사 한 번이 먼저 나간다**. 누적 아님(§4) |
| 3 | `step` diffuseAndDecay | trail → trail | 반 픽셀 어긋난 네 점을 `LINEAR`로 읽어 3×3 흐림을 싸게 얻음 |
| 4 | `step` render | trail → 캔버스 | |

### gol (`examples/gol/index.js`) — Life

| # | 스텝 | 읽기 → 쓰기 | 비고 |
|---|---|---|---|
| 1 | `step` golRules | state → state | `BYTE` 1성분, `isampler2D`, 이웃 8개. 규칙은 비트마스크 유니폼, `bitwiseAnd8`·`bitshiftLeft` 폴리필 함수로 판정 |
| 2 | `step` golRender | state → 캔버스 | |

CPU 기준값과의 비교는 없다.

### reaction-diffusion (`examples/reaction-diffusion/index.js`) — Gray-Scott

| # | 스텝 | 읽기 → 쓰기 | 비고 |
|---|---|---|---|
| 1 | `step` rxnDiffusion **×10** | state → state | float 2성분, 5점 라플라시안, 결과를 [0, 1]로 `clamp`. 프레임당 10스텝이 드로우 10번 |
| 2 | `step` renderA 또는 renderB | state → 캔버스 | |

### wave2d (`examples/wave2d/index.js`) — 파동 방정식 + three.js

| # | 스텝 | 읽기 → 쓰기 | 비고 |
|---|---|---|---|
| 1 | `step` wave | height.current, height.last → height | `numBuffers: 3`으로 두 스텝 전까지 보관 |
| 2 | `step` copy | height → heightMap | three.js가 쥔 텍스처로 복사 (`attachToThreeTexture`는 버퍼 한 장짜리만 받는다) |
| 3 | `step` refractLight | height → lightMeshPositions | 굴절된 빛 격자의 정점 위치 |
| 4 | `caustics.clear()` + `drawLayerAsMesh` | lightMeshPositions → caustics | 면적 변화를 `dFdx/dFdy`로 재서 밝기로. 누적이 아니라 면적비 |
| 5 | three.js `renderer.render` | | 앞뒤로 `resetThreeState` / `undoThreeState` |

### 예제들이 공통으로 기대는 것

레이어가 쥔 핑퐁, `LINEAR` + `REPEAT` 샘플링(및 그 폴리필), 부분 영역 스텝(터치), 1D 레이어 + `drawLayerAsPoints`.
반복은 전부 JS `for`로 `step`을 여러 번 부르는 것이다.

## 7. glcb와 나란히

glcb 쪽은 `glcb/glcb.h`와 `glcb/kernel.h`를 다시 확인해 적었다.

| 항목 | gpu-io | glcb (지금) |
|---|---|---|
| 실행 모델 | 즉시 실행. `composer.step()`이 곧 GL 호출 | 기록(`CommandBuffer`) 후 재생(`Device::submit`). 스레드별 스트림, Flecs 모듈 |
| 계산 단위 | 사용자가 쓴 프래그먼트 셰이더 전체 (`in v_uv`, `uniform sampler2D`, `out`) | `kernel::Kernel`: 배열 이름·타입 선언 + 본문 조각. `s.<name>`, `P.<name>`, `gid`, `iter`, `load_<name>(i)`. 셰이더는 `kernel.h`가 생성 |
| 좌표 | 정규화 UV + `texture()`. 필터·래핑이 일급 | 정수 인덱스 + `texelFetch` (`kernel.h:427`, `608`). 필터·래핑 없음 |
| 합성 | 없음. 스텝 하나가 드로우 하나 | `kernel::Program`: 커널 여럿을 한 셰이더·한 드로우로 퓨전 |
| 상태가 사는 곳 | 텍스처뿐 | `Home::Buffer`(transform feedback) 또는 `Home::Texture`(격자). 같은 커널이 양쪽에서 돈다 |
| 핑퐁 | 레이어가 `numBuffers`장을 쥐고 자동 회전 | 배열 두 벌과 바인드 그룹 둘을 사용자가 만든다. `repeat`이 그룹을 번갈아 쓴다 (`glcb.h:420`) |
| 반복 | JS `for` | `cb.repeat(steps, groups, …)` 명령 하나, 커널은 `iter`를 본다 |
| 임의 인덱스 읽기 | 같은 `texture()`. 1D는 `index1DToUV` | `load_<name>(i)`, `size_<name>()`. 버퍼에 사는 배열은 gather 텍스처로 복사되고 `gatherCopies()`가 센다 (`glcb.h:625`) |
| 1D 접기 | `ceil(sqrt(n))` 폭, 남는 텍셀도 계산 | 2의 거듭제곱 폭, 최대 4096 (`kernel.h:207-217`), 범위 밖은 `discard` (`kernel.h:606`) |
| 타입 | float 32/16, 정수 8/16/32 부호 유무, 1–4성분 | `F32`, `I32`, `U32` × 1–4 lane (`glcb.h:843-845`). 16비트·8비트 없음 |
| float 타깃이 없을 때 | half float로 내리고, 붙여 보고 확인 | `Profile::floatTargets`가 거짓이면 float 배열을 텍스처에 쓰는 계획을 거절 (`kernel.h:638`). 내리지 않는다 |
| 여러 출력 | 최대 16, GLSL1에서는 출력마다 다시 그림 | `drawBuffers`(기본 4)까지, 넘으면 거절 (`kernel.h:630`). 버퍼 쪽은 transform feedback 타깃 4개 |
| scatter | `drawLayerAsPoints/Mesh` (누적 없음) | 전용 기능 없음. 래스터 파이프라인에 `blendFunc`가 있어 가산 점 드로우는 기록할 수 있다 (`glcb.h:213-221`) |
| reduction | 없음 | 없음 |
| 리드백 | 동기 `getValues()`, 비동기 `getValuesAsync()`(PBO + 펜스, 호출마다 생성). float·정수 텍스처를 그대로 읽음 | 슬롯 기반 비동기: `cb.readBuffer`, `cb.readPixels` + 펜스 (`glcb.h:385-390`, `1100`). 픽셀은 RGBA8뿐 (`glcb.h:1322`) |
| GL 상태 | 필터 없음, 매 스텝 다시 설정 | `Cached<>` 상태 필터, 서브밋당 UBO 한 번 |
| 유니폼 | 이름별 `uniform*` 호출, 값 캐시 | std140 블록 하나(`glcb_Params`)에 디스패치별 파라미터 |
| GPU 시간 | 없음 (`tick()`은 JS 시계 fps) | `PassDesc::timer` → `Device::gpuMs` |
| 오류 | JS 인자 검사는 예외, GL 실패는 콜백 후 조용히 정지 | 계획 단계에서 이유 문자열과 함께 거절(`&why`), 계약 위반은 `assert` |
| WebGL1 | 지원 (정규식 변환 + 폴리필) | 없음. WebGL2 / GLES 3.0 전용 |
| 네이티브 | 없음. 브라우저 전용 | 같은 헤더가 ANGLE 위 GLES 3.0에서 돈다 |
| 테스트 | 헤드리스 Chrome 단위 테스트 + 기기별 수동 페이지 | mock GL 호출 트레이스, 그 트레이스의 브라우저 리플레이, 실제 ANGLE, wasm, 실제 GPU 잡 |
| 그 밖 | three.js 컨텍스트 공유, 이미지 로드, PNG 저장, 터치용 도형 스텝 | Flecs 모듈, 멀티 드로우, 벤치마크와 ulp 비교 |

### gpu-io에 있고 glcb에 없는 것 중 데모 후보에 걸리는 것

| 없는 것 | 걸리는 후보 | gpu-io가 하는 방식 |
|---|---|---|
| float·정수 텍스처의 직접 리드백 | Jacobi vs CG의 잔차 스칼라 | `readPixels(RGBA, FLOAT)` / `(RGBA_INTEGER, UNSIGNED_INT|INT)` (`GPULayer.ts:774`). glcb의 `readPixels`는 RGBA8 고정이라 float 스칼라를 받으려면 포맷을 고를 수 있어야 한다 |
| "배열을 점으로 그려 다른 배열의 텍스처에 쓴다"를 한 번에 | PM 중력, PIC/FLIP | `drawLayerAsPoints({ layer, output })`. glcb에서는 `Device::texture(id)`와 사용자가 만든 FBO(`PassDesc::fbo`)로 조립해야 하고, 디바이스는 그 배열이 쓰였다는 것을 모른다(추정: `wrote()`는 버퍼 쪽 기록만 다룬다, `glcb.h:616-619`). 시험한 적 없음 |
| 절대 위치 + 누적 변위 4성분 | 갤럭시, 유체 입자 | 정점 셰이더가 둘을 더함. 라이브러리 기능이 아니라 관례여서 glcb에서는 커널 본문으로 그대로 쓸 수 있다 |
| 선형 보간 읽기 | 2D 유체의 이류 | `LINEAR` 필터 또는 네 번 읽는 폴리필. glcb는 `texelFetch`뿐이라 커널 안에서 네 번 읽어 섞어야 한다 |
| 2D 격자로서의 배열 | Jacobi, 유체, Life | 레이어가 `[w, h]`를 갖고 UV ± 픽셀로 이웃을 읽는다. glcb는 1D 인덱스라 `i ± 1`, `i ± W`와 경계 처리를 커널이 한다 |
| 경계만 / 안쪽만 스텝 | Jacobi·유체의 경계 조건 | `stepBoundary`, `stepNonBoundary`. glcb는 커널 안의 분기로 |
| 자동 핑퐁 | 전부 | `numBuffers`. glcb는 `repeat`에 그룹 목록을 주는 식으로 이미 풀었지만, 배열과 그룹을 두 벌 만드는 코드는 데모마다 반복된다 |

### glcb에 있고 gpu-io에 없는 것

- 버퍼에 사는 배열과 transform feedback 백엔드, 그리고 같은 커널을 두 백엔드에서 돌리는 것.
- 커널 퓨전(여러 단계를 한 드로우로)과 `repeat`(여러 스텝을 명령 하나로).
- 정수 인덱스 gather(`load_`)와 길이 밖 `discard`: 1D 배열의 남는 텍셀이 결과를 오염시키지 않는다.
- 32비트 정수 전 범위의 정확성. gpu-io는 GLSL1 경로에서 2^24로 줄어든다.
- 기록/재생: 여러 스레드가 기록, 상태 필터, UBO 한 번, 호출 트레이스를 그대로 테스트 대상으로 삼는 것.
- 비동기 리드백의 슬롯·큐, GPU 타이머, 복사 횟수 계수.
- 네이티브 실행, 그리고 CPU 기준값과의 ulp 비교가 붙은 벤치마크.

### 가져갈 만한 것 (제안)

1. **확장 이름을 믿지 말고 붙여 보기.** `testWriteSupport`처럼 float 텍스처를 FBO에 붙여 완전성을 확인하는 한 번의 검사는 `Profile::floatTargets`를 정할 때 그대로 쓸 수 있다. glcb는 지금 `caps_.colorBufferFloat`를 그대로 옮긴다 (`glcb.h:545`).
2. **float 리드백 포맷.** 잔차·노름을 CPU로 가져오는 가장 짧은 길이다. 1×1 텍스처 하나면 된다.
3. **점 드로우 scatter를 데모에서 먼저 조립해 보기.** gpu-io가 누적을 못 하는 이유는 블렌드 함수를 고정했기 때문이고, glcb의 `Pipeline::blendFunc`에는 그 제약이 없다.
4. 가져오지 않을 것: 정규식 GLSL 변환과 WebGL1 폴백, 정수의 float 위장, 스텝마다의 상태 재설정. glcb의 전제(WebGL2/GLES 3.0, 생성된 셰이더, 상태 필터)와 맞지 않는다.

## 8. 확인하지 못한 것

- 아무것도 실행하지 않았다. 성능, 폴리필의 수치 정확도, 기기별 동작은 소스와 `tests/README.md`의 기록으로만 안다.
- `physarum` 침착에서 "겹치면 한 번만 더해진다"는 드로우 순서와 입력 고정에서 이끈 추정이다. 화면으로 확인하지 않았다.
- 크기가 다른 레이어 사이의 `step`으로 reduction을 직접 짤 수 있다는 것은 추정이다. 그렇게 하는 예제나 테스트는 없다.
- `tests/mocha/`는 제목만 훑었고(`GPULayer.js`의 `describe`/`it` 목록), `tests/common/ReadWrite.js`는 극값·폴리필 판정 부분만 읽었다. `tests/results/`의 PNG는 열지 않았다.
- `docs/classes/`(typedoc 출력)는 읽지 않았다. `docs/GLSL.md`는 머리말과 입력 목록, `docs/GLSL1_Support.md`는 개요와 타입·연산자 절까지 읽었다.
- `examples/fractal`, `examples/demo`, `examples/wave2d/webgl1.js`, `examples/common/`은 읽지 않았다. `gol`, `reaction-diffusion`, `wave2d`는 레이어·프로그램 선언과 프레임 루프만 읽고 UI·리사이즈 코드는 건너뛰었다.
- `Vector4.ts`, `conversions.ts`, `checks.ts`는 함수 목록만 봤다. `regex.ts`는 `getFragmentOuts`, `glsl1FragmentOut` 주변만, `polyfills.ts`는 `texturePolyfill`과 정수·비트 연산 머리 부분만 읽었다.
- glcb 쪽: 래스터 패스가 배열의 텍스처를 타깃으로 삼는 조립은 헤더를 읽고 가능해 보인다고 적은 것이고 돌려 보지 않았다. WebGL2에서 `readPixels(RGBA, FLOAT)`가 float 컬러 버퍼에 허용된다는 것도 gpu-io가 그렇게 한다는 사실에 기댄 것이다.

## 9. 읽은 파일

gpu-io (`14a6081`):

- `README.md` 전체, `examples/README.md`, `tests/README.md`, `docs/GLSL.md`·`docs/GLSL1_Support.md` 일부, `package.json`
- `src/GPUComposer.ts` (생성자, `_drawSetup`, `_setOutputLayer`, 스텝·그리기 메서드 전부, three.js 훅)
- `src/GPULayer.ts` (생성자, 버퍼 관리, 쓰기·지우기, `getValues`/`getValuesAsync`)
- `src/GPULayerHelpers.ts` (크기 계산, 내부 타입·포맷·필터·래핑 결정, `testWriteSupport`, `testFilterWrap`)
- `src/GPUProgram.ts` (생성자, 프로그램 캐시, 유니폼), `src/Programs.ts` (내장 프로그램 목록, `addValueProgram` 본문)
- `src/utils.ts` (컴파일·링크, GLSL1 변환 파이프라인, 정밀도 탐지, 비동기 리드백), `src/regex.ts`·`src/polyfills.ts` 일부
- `src/framebuffers.ts`, `src/extensions.ts`, `src/GPUIndexBuffer.ts`, `src/constants.ts` 일부
- `src/glsl/common/precision.ts`, `src/glsl/vertex/DefaultVertexShader.ts`, `LayerPointsVertexShader.ts`, `VertexShaderHelpers.ts`
- `examples/fluid/index.js`, `examples/physarum/index.js` (선언과 루프 전부), `examples/gol/index.js`, `examples/reaction-diffusion/index.js`, `examples/wave2d/index.js` (선언과 루프)

glcb: `glcb/glcb.h`, `glcb/kernel.h` (비교 표의 줄 번호 확인용).
