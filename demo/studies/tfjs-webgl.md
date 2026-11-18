# 선행 사례: TensorFlow.js의 WebGL 백엔드

`tensorflow/tfjs`의 `tfjs-backend-webgl`을 소스로 읽은 기록이다. 다음 사이클(Jacobi 대 CG, 그 첫 부품인 reduction)에 쓸 것만 본다:
커널 하나가 어떻게 기술되고 컴파일되는지, 그리고 백엔드가 커널의 열을 어떻게 굴리는지(텍스처, 프로그램, 유니폼, 리드백, 타이밍).
경로는 따로 적지 않으면 `tfjs-backend-webgl/src/` 아래이고 줄 번호는 커밋 `7f5309f` 기준이다. 저장소 안의 코드는 하나도 실행하지 않았다.
"읽음"은 소스에서 확인한 것, "추정"은 거기서 이끌어 낸 것이다. 표의 근거 칸에 파일과 심볼이 있으면 읽은 것이다.

## 1. 한눈에

| 항목 | 값 |
|---|---|
| 무엇 | 텐서 연산 라이브러리의 WebGL 실행기. 연산 하나가 프래그먼트 셰이더 하나, 텐서 하나가 텍스처 하나 |
| 커밋 | `7f5309f` (2026-04-06) |
| 라이선스 | Apache License 2.0 (저장소 루트 `LICENSE`) |
| 대상 | WebGL2 + GLSL 3.00 es가 기본, 없으면 WebGL1 (`flags_webgl.ts` `WEBGL_VERSION`, `glsl_version.ts`) |
| 크기 | `src/*.ts` + `kernels/` + `kernel_utils/` 31,806줄. 셰이더 프로그램 파일 `*_gpu.ts` 77개(그중 packed 24개), 테스트가 아닌 커널 파일 180개 |
| 계산 방식 | **프래그먼트 셰이더만.** 정점 셰이더는 하나를 모든 프로그램이 같이 쓴다 (`gpgpu_util.ts:25-38`) |
| 실행 | 즉시 실행. 연산을 부르면 그 자리에서 드로우 한 번. 커맨드 버퍼도 퓨전도 없다 (`backend_webgl.ts` `runWebGLProgram` l.874-1015) |
| 값의 타입 | float 텍스처뿐: WebGL2에서 R32F/R16F/RGBA32F/RGBA16F (`tex_util.ts` `getTextureConfig` l.202-212). int32와 bool도 float 텍스처에 산다 |
| 쓰지 않는 것 | transform feedback, MRT, 정수 텍스처, UBO, 블렌딩(`canvas_util.ts:59-67`에서 BLEND를 한 번 끄고 끝) |
| 컨텍스트 | `alpha/antialias/depth/stencil: false`, `failIfMajorPerformanceCaveat: true` (`canvas_util.ts:22-30`). SCISSOR_TEST와 CULL_FACE는 켠 채로 둔다 |

## 2. 커널: 기술과 컴파일

### 기술 — `GPGPUProgram` (`gpgpu_math.ts:26-47`)

| 필드 | 내용 |
|---|---|
| `variableNames: string[]` | 입력 텐서의 이름. 이름마다 샘플러 하나와 접근 함수들이 생성된다 |
| `outputShape: number[]` | 출력의 논리 모양. 드로우의 뷰포트와 `getOutputCoords()`가 여기서 나온다 |
| `userCode: string` | GLSL `main()`을 담은 문자열. 연산이 쓰는 것은 이것뿐이다 |
| `customUniforms?` | `{name, arrayIndex?, type}`: float·vec2-4·int·ivec2-4 |
| `packedInputs?`, `packedOutput?`, `outPackingScheme?`, `outTexUsage?` | 패킹(§8)과 리드백용 텍스처 종류 |
| `enableShapeUniforms?` | 모양을 리터럴 대신 유니폼으로. 기본은 꺼져 있다(아래) |

연산마다 이 인터페이스를 구현한 클래스가 하나 있고, 생성자가 모양을 받아 `userCode` 문자열을 조립한다. 가장 작은 예 (`unaryop_gpu.ts` `UnaryOpProgram`):

```glsl
float x = getAAtOutCoords();
float y = unaryOperation(x);
setOutput(y);
```

### 생성되는 코드 — `shader_compiler.ts` `makeShader` (l.50-152)

최종 소스는 [접두부, `sampleTexture`, `setOutput`, 입력 선언, 출력 좌표 함수, 입력별 샘플러 함수, `userCode`]를 이어 붙인 것이다.

| 조각 | 무엇을 만드는가 | 근거 |
|---|---|---|
| 접두부 | `precision highp`, `in vec2 resultUV`, `halfCR`, `uniform float NAN`, `imod`/`idiv`, `uvFromFlat` | `getShaderPrefix` l.297-359 |
| 출력 좌표 | **보간된 `resultUV`에서** 정수 좌표를 되찾는다: `ivec2(resultUV.yx * vec2(R, C))` 뒤 평탄 인덱스. 스칼라면 `return 0;` | `getOutput1DCoords` l.474-521, `getOutput2DCoords` l.807-886, l.409-415 |
| 입력 읽기 | 정규화 UV + `texture()`의 `.r`. `texelFetch`가 아니다 | `sampleTexture` l.273-279 |
| 평탄 인덱스 → UV | `texR = index / texNumC; texC = index - texR * texNumC; (vec2(texC, texR) + halfCR) / vec2(texNumC, texNumR)` | `uvFromFlat` l.362-366 |
| `get<Name>(…)` | 입력의 차수별 접근 함수. 논리 모양과 텍스처 모양이 같으면 좌표를 바로 UV로, 다르면 평탄 인덱스를 거친다 | `getSamplerFromInInfo` l.154-177, `getSampler2D` l.1102-1216 |
| `get<Name>AtOutCoords()` | 차수·텍스처 모양이 출력과 같고 오프셋이 없으면 `sampleTexture(name, resultUV)` 한 줄. 아니면 출력 좌표에서 계산하고 브로드캐스트 축은 0으로 | `getSamplerAtOutputCoords` l.1818-1870 |
| 출력 쓰기 | `setOutput(float)`은 `vec4(val, 0, 0, 0)`을 쓴다 | l.281-287 |

### 모양은 소스에 박힌다

- 텍스처의 행·열 수, 논리 모양, reduction의 창 크기까지 전부 리터럴로 소스에 들어간다 (`getSampler1D`, `getSampler2D`, `reduce_gpu.ts`).
- 캐시 키(`gpgpu_math.ts` `makeShaderKey` l.405-475)는 `클래스 이름 + 입력·출력마다 "모양_텍스처모양_오프셋유무" + userCode 전체 + WEBGL_VERSION`이다. **크기가 다르면 다른 프로그램이다.**
- 모양을 유니폼으로 넘기는 길(`useShapeUniforms`, l.477-480: 차수 4 이하)이 있지만 `WEBGL_USE_SHAPES_UNIFORMS`의 기본값은 `false`다 (`flags_webgl.ts:232`).
- 컴파일(`compileProgram` l.84-141): `makeShader` → 프래그먼트 셰이더 → 링크 → **프로그램마다 VAO 하나** → 유니폼 위치 조회. 결과는 `binaryCache[key]`에 남고 같은 WebGL 버전의 백엔드끼리 나눠 쓴다 (`backend_webgl.ts:76-84`).
- 캐시가 맞아도 호출마다 프로그램 객체를 새로 만들어 `userCode` 문자열을 다시 조립하고, 그 문자열이 든 키를 다시 만든다 (`kernel_utils/reduce.ts:46-76`이 단계마다 `new ReduceProgram`, `runWebGLProgram`이 매번 `makeShaderKey`).

## 3. reduction과 내적

### 구조 (`kernel_utils/reduce.ts`, `reduce_gpu.ts`, `tfjs-core/src/ops/reduce_util.ts`)

`sum`은 입력을 `[batch, inSize]`로 보고(`kernels/Sum_impl.ts` `sumImpl` l.26-74: 필요하면 전치, 그다음 reshape) 다음을 출력이 1이 될 때까지 되풀이한다 (`getReductionStages` l.28-44):

```
windowSize = computeOptimalWindowSize(inSize)   // inSize <= 30 이면 inSize, 아니면 nearestDivisor(inSize, floor(sqrt(inSize)))
outSize    = ceil(inSize / windowSize)
```

`nearestDivisor(size, start)`는 `start` 이상의 첫 약수, 없으면 `size` 자신이다 (`tfjs-core/src/util_base.ts:556`). 문턱 30은 `PARALLELIZE_THRESHOLD` (`reduce_util.ts:33-38`).
단계마다 `ReduceProgram` 하나를 새로 만들어 드로우 한 번, 앞 단계의 중간 텐서는 바로 버린다 (`reduce` l.46-76).

### 패스 수 (내 계산: 위 세 함수를 그대로 옮겨 손으로 돌린 값)

| N | 단계: 입력 →(창)→ 출력 | 패스 | 첫 패스: 프래그먼트 × 루프 길이 |
|---|---|---|---|
| 2^16 = 65,536 | 65,536 →(256)→ 256 →(16)→ 16 →(16)→ 1 | **3** | 256 × 256 |
| 2^20 = 1,048,576 | 1,048,576 →(1024)→ 1024 →(32)→ 32 →(8)→ 4 →(4)→ 1 | **4** | 1024 × 1024 |
| 2^22 = 4,194,304 | 4,194,304 →(2048)→ 2048 →(64)→ 32 →(8)→ 4 →(4)→ 1 | **4** | 2048 × 2048 |
| 10^6 | 10^6 →(1000)→ 1000 →(40)→ 25 →(25)→ 1 | 3 | 1000 × 1000 |
| 1,000,003 (소수) | 1,000,003 →(1,000,003)→ 1 | 1 | **1 × 1,000,003** |

- 32는 문턱 30을 넘어서 한 번에 끝나지 않고 8과 4로 두 번 더 간다. 2^20이 3패스가 아니라 4패스인 까닭이다.
- 약수가 없으면 창이 N이 된다. 소수 길이의 배열은 프래그먼트 하나가 N번 도는 루프 하나로 합쳐진다. 이를 막는 코드는 읽은 범위에 없다.
- 텍스처 크기(추정, `webgl_util.ts` `getTextureShapeFromLogicalShape` l.373-466과 `sizeToSquarishShape`, MAX_TEXTURE_SIZE 16384 가정): 1차원 입력은 한 변이 한계를 넘으면 `[ceil(sqrt(N)), ceil(N / 너비)]`로 접혀 256×256, 1024×1024, 2048×2048. 단계 출력 `[1, outSize]`는 그대로 1행짜리 텍스처(1×256, 1×16, 1×1 …).
- 그 1행짜리 띠가 문제가 된 기기가 있다: `WEBGL_MAX_SIZE_FOR_NARROW_TEXTURE`와 `WEBGL_AUTO_SQUARIFY_NARROW_TEXTURE_SHAPE` 플래그의 주석이 길고 가는 삼각형에서 보간이 틀리는 GPU(Mali, 이슈 6775)를 든다. 기본값은 끔.

### 한 패스의 셰이더 (`reduce_gpu.ts` `ReduceProgram` l.21-175)

- 출력 인덱스 `outIdx`의 창은 `inOffset = outIdx * windowSize`부터다.
- 루프는 4개씩: `for (i = 0; i < floor(W/4)*4; i += 4)`에서 `vec4 values`를 채우고, 합은 `sumValue += dot(values, ones);` (l.65, `ones = vec4(1)`).
- 창의 나머지(W % 4 = 1, 2, 3)는 항등원으로 채운 `vec4` 하나로 한 번 더 (l.142-170).
- 배열 끝을 넘는 읽기의 가드는 **`inSize % windowSize > 0`일 때만** 생성된다: `if (inIdx < 0 || inIdx >= inSize) return initializationValue;` (l.101-108). 창이 약수면 가드가 없다.
- 창 크기와 `inSize`는 리터럴이다. 따라서 N 하나의 피라미드가 3–4개의 서로 다른 프로그램이다.
- min/max의 초기값은 `±1.0 / 1e-20`: 주석이 "Firefox Linux의 WebGL이 1/0을 컴파일하지 못한다"고 한다 (l.38-44).

### 덧셈 순서와 정밀도

| 수준 | 순서 | 근거 |
|---|---|---|
| 창 안 | 4개 묶음을 인덱스 순으로 누적. 묶음 안 네 값의 덧셈은 `dot` 안에서 일어난다 | 읽음 (l.65) |
| `dot` 안 | 정해져 있지 않다: GLSL이 순서를 약속하지 않으므로 드라이버 몫 | 추정 |
| 단계 사이 | 창들의 트리 | 읽음 (`reduce`) |

정밀도에 관한 주석은 `reduce_gpu.ts`, `kernel_utils/reduce.ts`, `Sum_impl.ts`, `mean_gpu.ts`, `BatchMatMul_impl.ts`, `reduce_util.ts` 어디에도 없다(grep).
테스트의 허용 오차는 float32에 `1e-3`, float16에 `1e-1`이다 (`tfjs-core/src/test_util.ts:23-24`). ulp 단위로 재지 않는다.

`mean`은 같은 루프의 첫 단계에서만 `1/divisor`를 곱하고(`mean_gpu.ts` l.33-39) 나머지 단계는 합이다. `argMin/argMax`는 둘째 단계부터 앞 단계가 낸 인덱스 배열을 거쳐 원본을 다시 gather한다 (`argminmax_gpu.ts` l.21-61, `kernel_utils/arg_min_max.ts` l.25-51).

### 내적

`tf.dot`은 1차원끼리면 `matMul([1, N], [N, 1])`로 내려간다 (`tfjs-core/src/ops/dot.ts:60-78`). 그다음은 `kernels/BatchMatMul_impl.ts`:

| 공유 차원 N | 경로 | 패스 |
|---|---|---|
| N ≤ 1000 | `MatMulPackedProgram` 하나. 프래그먼트 하나가 `ceil(N/2)`번 돌며 곱 두 개씩 누적 | 1 |
| N > 1000 (한쪽이 벡터이고 퓨전된 연산이 없을 때) | `multiply` 뒤 `sum`. 주석: "Empirically determined …", "sum() is O(sqrt(N)) due to divide-and-conquer" (l.29-32, l.109-153) | 1 + reduce 단계 |

- 문턱은 `MATMUL_SHARED_DIM_THRESHOLD = 1000`.
- `MatMulPackedProgram`은 두 곱을 따로 더한다: 주석 "These swizzled products need to be separately added. See issue 1735" (`mulmat_packed_gpu.ts:99-102`).
- 추정: 기본 설정에서 `multiply`는 packed 프로그램이고 `ReduceProgram`은 unpacked라서 `runWebGLProgram`이 그 사이에 unpack 패스를 끼운다 (`backend_webgl.ts:942-946`). 그러면 N = 2^20의 내적은 곱 1 + unpack 1 + reduce 4 = **드로우 6번**, N 크기의 중간 텍스처 둘이다.
- 곱과 첫 reduce를 한 셰이더로 합치는 길은 없다.

## 4. 스칼라가 다음 커널로 가는 길

| 상황 | 일어나는 일 | 근거 |
|---|---|---|
| GPU에서 나온 스칼라(reduce의 마지막 출력) | 1×1 텍스처로 남는다. 다음 프로그램은 샘플러로 받아 `sampleTexture(name, halfCR)`로 읽는다. 리드백 없음 | `shader_compiler.ts` `getSamplerScalar` l.903-937 |
| 출력보다 차수가 낮은 입력(스칼라 × 벡터) | `get<Name>AtOutCoords()`가 좌표 없이 `get<Name>()`을 부른다. 프래그먼트마다 같은 텍셀을 다시 읽는다 | `getSamplerAtOutputCoords` l.1818-1870 |
| 아직 CPU에만 있는 작은 텐서 | 원소 수 ≤ `WEBGL_SIZE_UPLOAD_UNIFORM`(= 4)이고 프로그램이 unpacked 입력을 받으면 텍스처를 만들지 않고 `uniform float name[size]`로 올린다 | `backend_webgl.ts:916-931`, `gpgpu_math.ts` `runProgram` |
| 유니폼 배열의 색인 | `for` 루프에서 `if (i == index) return name[i]` | `getUniformSampler` l.1723-1738 |
| 연산을 통째로 CPU에서 | `WEBGL_CPU_FORWARD`이고 모든 입력이 **아직 텍스처가 없고** 원소 수 < 128일 때만, 그리고 그 커널이 CPU 구현을 넘겨받았을 때만 | `shouldExecuteOnCPU` l.736-743, `kernel_utils/kernel_funcs_utils.ts` |

- 그러니 GPU에서 계산된 값이 저절로 CPU로 내려오는 일은 없다. 리드백은 사용자가 `data()`/`dataSync()`를 부를 때 일어난다(§5). `Sum.ts`에는 CPU 전달 검사가 아예 없고 `Max.ts`(l.40)와 `Mean.ts`(l.39)에는 있다.
- 유니폼 길은 float32 렌더가 안 되는 기기에서는 0으로 꺼진다. 플래그의 주석: 16비트 텍스처 값과 32비트 유니폼 값을 비교하면 어긋난다 (`flags_webgl.ts`).
- 추정: 기본 패킹에서 스칼라를 받는 쪽이 packed 프로그램이면 1×1 입력에도 `PackProgram` 패스가 먼저 낀다 (`backend_webgl.ts:942-946`, `pack_gpu.ts`의 스칼라 분기). α = rr / pAp 한 번이 드로우 최대 3번이 된다.
- reshape과 slice는 GL 일을 하지 않는다: 같은 텍스처에 참조 수를 올리거나(`kernels/Reshape.ts`) `flatOffset`을 붙여 나눠 쓴다 (`tex_util.ts` `TextureData.slice`).

## 5. 리드백

값을 읽기 전에 항상 패스가 하나 더 돈다. 읽는 대상은 원본 텍스처가 아니다.

| 경로 | 순서 | 근거 |
|---|---|---|
| 동기 `readSync` | `decode` 패스(값 4개를 텍셀 하나에 모은 RGBA 텍스처로) → 같은 FBO에 붙여 `readPixels(RGBA, FLOAT)` | `backend_webgl.ts` l.271-318, `getValuesFromTexture` l.508-543, `decode_matrix_gpu.ts`, `gpgpu_util.ts` `downloadMatrixFromPackedOutputTexture` |
| 비동기 `read` (WebGL2) | `decode` → PBO에 `readPixels(…, RGBA, FLOAT, 0)` (`bufferData(STREAM_READ)`) → `fenceSync` + `flush` → 펜스가 지나면 `getBufferSubData` → 버퍼 삭제 | l.320-420, `gpgpu_util.ts` `createBufferFromOutputTexture` l.255-282, `gpgpu_context.ts` `createFence` l.287-320 |
| float 다운로드가 안 될 때 | `EncodeFloatProgram` 패스로 RGBA8 텍스처에 float의 바이트를 써서 `readPixels(UNSIGNED_BYTE)`, 그 바이트를 `Float32Array`로 본다 | `encode_float_gpu.ts`, `gpgpu_util.ts` l.298-317 |
| 텍스처를 그대로 넘기기 | `readToGPU`: decode한 텍스처를 사용자에게 준다 | l.429-471 |

- 펜스 판정은 `clientWaitSync(sync, 0, 0)`이 `ALREADY_SIGNALED`나 `CONDITION_SATISFIED`인지다. 기다리지 않는다. 폴링은 `setTimeout(…, 0)` 루프 하나가 맡는다 (`gpgpu_context.ts` `pollFence`/`pollItems` l.588-622, `tfjs-core/src/util_base.ts` `repeatedTry` l.290-324).
- 펜스는 만든 순서대로 전부 검사한다. 주석: "Chrome expects us to explicitly test all fences before download" (이슈 1145, l.695-710).
- 펜스 API가 없으면 빈 타이머 쿼리를 펜스로 쓰고, 그것도 없으면 `isFencePassed = () => true`다(주석: UI 스레드가 멈춘다).
- 같은 텐서의 읽기 요청은 하나로 합친다. 읽은 값은 CPU에 캐시되고(`convertAndCacheOnCPU`), 읽는 중인 텐서의 해제는 읽기가 끝날 때까지 미룬다 (`pendingRead`, `pendingDisposal`).
- int32와 bool은 float으로 읽은 뒤 반올림한다 (`float32ToTypedArray` l.1332-1346).

능력 판정 (`webgl_util.ts`):

| 플래그 | 판정 | 근거 |
|---|---|---|
| `WEBGL_RENDER_FLOAT32_CAPABLE` | 확장(`EXT_color_buffer_float`)이 있고 **1×1 float 텍스처를 FBO에 붙였을 때 `FRAMEBUFFER_COMPLETE`** | `isCapableOfRenderingToFloatTexture` l.576-596, `createFloatTextureAndBindToFramebuffer` l.641-668 |
| `WEBGL_DOWNLOAD_FLOAT_ENABLED` | 같은 부착 검사. 주석이 "나중에 readPixels로 float을 내려받을 수 있는지의 대리 지표"라고 한다. 실제로 읽어 보지는 않는다 | `isDownloadFloatTextureEnabled` l.607-639 |
| `WEBGL_FENCE_API_ENABLED` | WebGL2이고 `gl.fenceSync`가 있음 | `isWebGLFenceEnabled` |
| float 정밀도 | `abs(scalar(1e-8))`을 돌리고 읽어서 0이 아니면 32비트 | `backend_webgl.ts` `floatPrecision` l.1070-1089 |

WebGL2에서 색 렌더 가능한 float이 하나도 없으면 생성자가 던진다 (`gpgpu_context.ts:143-154`).

## 6. 오케스트레이션

### 텍스처

| 주제 | 내용 | 근거 |
|---|---|---|
| 지연 업로드 | `write`는 CPU 값만 저장한다. 텍스처는 처음 입력으로 쓰일 때 만든다 | `backend_webgl.ts` `write` l.211-227 |
| 업로드 | 값을 RGBA32F 임시 텍스처에 `texSubImage2D`, 그다음 `EncodeMatrixProgram` 패스로 진짜 텍스처에 옮기고 CPU 값을 버린다 | `uploadToGPU` l.1096-1190 |
| 재사용 | 해제된 텍스처는 `${행}_${열}_${물리 타입}_${packed}` 키의 자유 목록으로 가고, 같은 키의 요청이 꺼내 쓴다 | `texture_manager.ts` `acquireTexture`/`releaseTexture` l.89-130, 키 l.283-287 |
| 삭제 | 기본으로는 하지 않는다: `WEBGL_DELETE_TEXTURE_THRESHOLD = -1` | `flags_webgl.ts` |
| 누수 경고 | GPU 바이트가 화면 넓이 × dpr × 600 바이트(화면이 없으면 1024 MB)를 넘으면 한 번 경고 | `acquireTexture` l.1203-1216, l.94-102 |
| 수명 | 텐서마다 참조 수. 0이 되면 자유 목록으로 | `disposeData`/`releaseGPUData` l.652-714 |

반복 솔버에서의 뜻(추정): 매 반복의 중간 결과는 새 텐서지만 모양이 같으므로 지난 반복이 돌려준 텍스처를 받는다. 피라미드의 중간 배열을 누가 갖는가 하는 물음에 tfjs는 "아무도, 풀이 갖는다"로 답한다.

### 프레임버퍼와 사각형

- FBO는 **컨텍스트에 하나**다 (`gpgpu_context.ts:156-158`). 실행마다 출력 텍스처를 `COLOR_ATTACHMENT0`에 다시 붙인다. 리드백도 그 FBO에 대상을 붙였다가 앞의 출력을 되돌려 붙인다 (`downloadMatrixDriver` l.624-653).
- 사각형은 정점 4개(`[x y z u v]`)와 인덱스 `[0,1,2,2,1,3]`, 삼각형 둘이다 (`gpgpu_util.ts:40-51`). 버퍼는 하나, VAO는 프로그램마다.

### 한 번 실행의 GL 호출 순서

프로그램이 캐시에 있고, WebGL2이고, 입력 텍스처가 하나이고, 출력 텍스처를 자유 목록에서 받았고, DEBUG가 꺼진 경우. 순서는 `gpgpu_math.ts` `runProgram` (l.239-403)을 따라 읽은 것이고 개수는 내가 센 것이다.

| # | 호출 | 어디서 |
|---|---|---|
| 1 | `bindFramebuffer` | `gpgpu_context.ts` `setOutputMatrixTextureDriver` l.655-668 |
| 2 | `framebufferTexture2D(COLOR_ATTACHMENT0, 출력)` | 같은 곳 |
| 3 | `viewport` | 같은 곳 |
| 4 | `scissor` | 같은 곳 |
| 5 | `useProgram` | `setProgram` l.373-383 |
| 6 | `bindVertexArray` | `runProgram` |
| 7 | `uniform1f(NAN)` | `runProgram` |
| 8–10 | `activeTexture`, `bindTexture`, `uniform1i` | `webgl_util.ts` `bindTextureToProgramUniformSampler` l.246-279 |
| 11 | `drawElements(TRIANGLES, 6, UNSIGNED_SHORT, 0)` | `executeProgram` l.453-467 |

- **11번**, 입력 텍스처 하나마다 +3, 커스텀 유니폼마다 +1, slice된 입력이면 +1.
- 걸러지는 호출은 없다. 같은 프로그램, 같은 FBO, 같은 뷰포트여도 다시 부른다.
- 새 출력 텍스처는 8번 더: `createTexture`, `bindTexture`, `texParameteri` × 4(CLAMP_TO_EDGE 둘, NEAREST 둘), `texStorage2D`, `bindTexture(null)` (`gpgpu_util.ts` `createAndConfigureTexture` l.53-85).
- DEBUG에서는 호출마다 `getError`가 붙는다 (`webgl_util.ts` `callAndCheck` l.23-36).
- 플러시: `WEBGL_FLUSH_THRESHOLD`가 모바일에서 1 ms, 그 밖에서는 −1(안 함). 마지막 플러시로부터 그만큼 지났으면 실행 뒤 `gl.flush()` (`backend_webgl.ts:998-1006`). 펜스를 만들 때는 항상 플러시한다.

### CG 한 반복이라면 (추정: 위 규칙으로 센 것, 돌려 보지 않음)

N = 2^20에서 내적 둘(각 6), α와 β의 나눗셈(각 1–3), `x += αp`·`r -= αAp`·`p = r + βp`(각 곱 1 + 덧셈 1, 스칼라의 pack이 끼면 +1)로 드로우 20번 남짓에 행렬-벡터 곱이 더해진다. 드로우마다 GL 호출이 11–14번이다.

## 7. 타이밍

| 주제 | 내용 | 근거 |
|---|---|---|
| 단위 | `time(f)` 안에서 실행된 프로그램마다 쿼리 하나. 합이 `kernelMs` | `backend_webgl.ts` `time` l.549-606, `startTimer`/`endTimer` l.616-630 |
| 쿼리 | 매번 새 쿼리를 만들어 `TIME_ELAPSED_EXT` 시작·끝 | `gpgpu_context.ts` `beginQuery` l.498-511 |
| 결과 | `QUERY_RESULT_AVAILABLE`이고 disjoint가 아닐 때까지 폴링, ns / 1e6 | `waitForQueryAndGetTime` l.524-586 |
| 쓸 수 있는 곳 | `WEBGL_DISJOINT_QUERY_TIMER_EXTENSION_RELIABLE` = 확장이 있고 **모바일이 아님**. Firefox의 WebGL2에는 webgl2 확장이 없어 WebGL1 것을 쓴다는 주석 | `flags_webgl.ts` |
| 없을 때 | 호출 앞뒤의 `util.now()`. 제출 시간이지 GPU 시간이 아니다. `kernelMs`는 오류 객체로 보고한다 | `time` |
| 그 밖 | `uploadWaitMs`, `downloadWaitMs`를 따로 센다 | `time` |

- disjoint 값은 한 번 읽어 `this.disjoint`에 넣어 두고 다시 묻지 않는다 (l.570-572). 한 번 disjoint가 되면 이후의 쿼리가 끝나지 않을 수 있다는 것은 추정이다.
- 백엔드 소스에 `deleteQuery`와 `deleteSync` 호출이 없다(grep. 타입 선언만 `webgl_types.ts:32`).

## 8. 패킹

기본으로 켜져 있다(`WEBGL_PACK`과 `WEBGL_PACK_*` = WebGL이 있으면 참). packed 텍스처는 RGBA 텍셀 하나에 논리 값 2×2개(이웃한 두 행 × 두 열)를 담아 프래그먼트 수를 1/4로 줄인다. 셰이더는 좌표의 홀짝으로 r/g/b/a를 고른다 (`shader_compiler.ts` `getChannel` l.396-407). 프로그램 77개 중 24개에 packed 짝이 있고, 텐서의 상태와 프로그램의 기대가 다르면 `runWebGLProgram`이 `PackProgram`이나 unpack 패스를 끼운다 (`backend_webgl.ts:942-946`).

`ReduceProgram`에는 packed 짝이 없고 `WEBGL_PACK_REDUCE`를 보는 곳은 argMin/argMax뿐이다. 그래서 reduction 앞뒤가 정확히 패킹의 이음매다. 이 연구에서 패킹은 "값을 얻은 것"이 아니라 "패스를 늘린 것"으로만 나타난다.

## 9. glcb와 나란히

glcb 칸은 오늘의 `glcb/glcb.h`와 `glcb/kernel.h`에서 확인한 것이다.

| 주제 | tfjs | glcb (오늘) |
|---|---|---|
| 커널 기술 | 연산마다 클래스: `variableNames`, `outputShape`, `userCode`(`main()` 전체) | `kernel::Kernel{name, in, out, temps, params, body, gather}`. 본문은 `s.<이름>`, `P.<이름>`, `gid`, `iter`를 본다 (`kernel.h:111-119`) |
| 퓨전 | 없음. 연산 하나가 드로우 하나 | `Program{kernels}`가 커널 여럿을 셰이더 하나로 (`kernel.h:121`) |
| 원소 주소 | 보간된 `resultUV` × 텍스처 크기 | `ivec2(gl_FragCoord.xy)`와 시프트 (`kernel.h` `gridSource` l.594-612) |
| 입력 읽기 | 정규화 UV + `texture().r` | `texelFetch(glcb_i<i>, at, 0)` |
| 임의 인덱스 읽기 | `get<Name>(i)`: 정수 나눗셈 → UV → `texture` | `load_<이름>(i)`: 마스크와 시프트 → `texelFetch` (`kernel.h` `gatherSource` l.412-441) |
| 크기 | 소스의 리터럴. 크기마다 프로그램 | `glcb_Shape`(슬롯 7)와 `D.launch`. 프로그램은 크기를 모른다 (`kernel.h:192-200`) |
| 프로그램 캐시 | `binaryCache[키 문자열]`, 키에 `userCode` 전체 | `KeyedCache<GLuint> programs_`, `key(desc)` (`glcb.h` `program` l.550) |
| 배열의 접기 | `[1, N]` 그대로, 넘치면 `ceil(sqrt(N))` 정사각 | 2의 거듭제곱 행, 최대 4096 (`kernel.h` `fold` l.207-218) |
| 값의 타입 | float만(R32F/R16F). 정수도 float에 | F32/I32/U32 × 1–4 레인: R32F…RGBA32UI (`glcb.h` `texel` l.842-847) |
| 출력 | 색 부착 하나. FBO 하나에 실행마다 다시 부착 | 묶음(bind group)마다 FBO, 출력 배열들이 MRT 부착 (`glcb.h` `createFramebuffer` l.935) |
| 화면을 덮는 도형 | 정점 버퍼의 삼각형 둘, 프로그램마다 VAO | `gl_VertexID`의 삼각형 하나, 빈 VAO 하나 (`kernel.h:586-591`, `glcb.h` `createBindGroup`) |
| 상태 필터 | 없음. 실행마다 11번 전부 | `Cached<>`로 프로그램·VAO·FBO·텍스처 유닛을 거른다 (`glcb.h:785-795`) |
| 실행 모델 | 호출 즉시 | 기록 후 재생: `dispatch`, `repeat` (`glcb.h:402-447`) |
| 반복 | JS 루프가 연산을 다시 부른다 | `repeat(steps, groups, n, …)`: 한 커널을 묶음을 번갈아 가며. 커널 여럿의 열을 되풀이하는 명령은 없다(열을 여러 번 기록하면 된다) |
| GPU 스칼라 → 다음 커널 | 1×1 텍스처를 `halfCR`에서 샘플 | 1원소 배열을 gather해 `load_<이름>(0)` (헤더로는 가능, 돌려 보지 않음) |
| CPU 스칼라 → 커널 | 4원소 이하면 유니폼 배열 | `params` → `glcb_Params`(슬롯 6) |
| reduction | 내장: √N 창의 다단 패스 | 없음. gather 커널로 쓸 수 있다 |
| 리드백 | decode 패스 뒤 `readPixels(RGBA, FLOAT)`. 동기, 또는 PBO + 펜스 | `readBuffer`(`glCopyBufferSubData` + 펜스)와 `readPixels`(RGBA8, 래스터 패스만). 제출 때 `glClientWaitSync(sync, 0, 0)`으로 폴링하고 `glDeleteSync` (`glcb.h` `pollReadbacks` l.1070) |
| 타이밍 | 프로그램마다 쿼리, `setTimeout` 폴링, disjoint 한 번만 읽음 | 패스마다 `PassDesc::timer`, 제출 때 폴링, 결과마다 disjoint 확인 (`glcb.h` `pollTimers` l.1054, `gpuMs` l.731) |
| 메모리 | 모양별 자유 목록, 기본으로는 삭제 없음 | 사용자가 `createArray`로 만든 것이 전부. 풀 없음 |
| 버퍼에 사는 배열 | 없음 | `Home::Buffer` + transform feedback, gather할 때 텍스처로 복사(`gatherCopies()`) |
| 대상 | WebGL1과 2, half float 폴백 | WebGL2 / GLES 3.0 |

### 다음 사이클에 가져올 것

여기부터는 내 판단이다. 측정한 것은 없다.

**1. 창 크기: N에 묶지 않은 고정된 2의 거듭제곱.** tfjs의 √N 창은 패스를 3–4번으로 줄이지만 창이 N의 약수여야 해서 소수에서 무너지고, 창이 소스에 박혀 단계마다 프로그램이 다르다. 고정 창 W면 프로그램 하나가 모든 단계와 모든 N을 맡는다.

| W | 2^16 | 2^20 | 2^22 | 첫 패스의 프래그먼트 (2^20) |
|---|---|---|---|---|
| 16 | 4패스 | 5 | 6 | 65,536 |
| **64** | **3** | **4** | **4** | 16,384 |
| 256 | 2 | 3 | 3 | 4,096 |
| tfjs (√N) | 3 | 4 | 4 | 1,024 |

W = 64가 tfjs와 같은 패스 수를 낸다. 시작값으로 삼고 `//bench`에서 16과 256을 같이 잰다. W는 본문의 상수로 둔다(루프 한계가 상수여야 번역기가 풀어 쓸 수 있을 것이라는 추정). 창이 행 너비(최대 4096)의 약수라 한 창의 텍셀은 한 행에 있다.

**2. 나머지는 가드가 맡는다.** 단계의 출력은 `ceil(n / W)`개, 본문은 `i = gid * W + k`에서 `i < size_x()`일 때만 더한다. tfjs는 나누어떨어지지 않을 때만 가드를 생성하지만 glcb는 크기가 유니폼이라 가드가 늘 있다. 가드는 텍스처의 넓이가 아니라 원소 수여야 한다: 접힌 텍스처의 마지막 행에서 `count` 뒤의 텍셀은 쓰인 적이 없다(`gid >= D.launch.x`는 `discard`). 그래서 단계의 중간 배열은 정확히 `ceil(n / W^s)`개로 만든다.

**3. 덧셈 순서를 정해 CPU에서 되풀이한다.** 창 안은 인덱스 순으로 하나씩(`acc += load_x(i)`), 창들은 인덱스 순, 단계는 트리. tfjs의 `dot(values, ones)`는 쓰지 않는다: 네 값의 덧셈 순서가 드라이버 것이 된다. CPU 참조는 같은 삼중 루프를 float32로 돈다. 가드로 건너뛴 원소와 0.0을 더한 것은 값이 같다. 남는 불확실성은 번역기의 재결합과 곱-덧셈 융합이므로(미확인) 비트 일치가 아니라 `blend` 스토리처럼 ulp 한계로 판정한다. 한 원소가 지나는 덧셈은 많아야 `단계 수 × (W − 1)`번이라 오차 한계도 거기에 비례한다(W = 64, 4단계면 252).

**4. 피라미드의 중간 배열은 그 reduction의 계획이 갖는다.** tfjs는 풀에 맡긴다. glcb에는 풀이 없고, 필요한 것도 아니다: n과 W가 정해지면 단계 배열(`Home::Texture`, F32 한 레인)과 단계별 묶음(gather = 앞 단계, out = 이 단계)을 한 번 만들어 매 반복 다시 쓴다. 스칼라마다 피라미드 하나로 둔다. 2^20에서 16,384 + 256 + 4 + 1 = 16,645원소(약 67 KB)라 나눠 쓸 이유가 없고, 나눠 쓰면 "그리는 배열을 같은 묶음이 gather할 수 없다"는 규칙을 스스로 챙겨야 한다.

**5. 마지막 1원소 배열이 그대로 스칼라다.** `fold(1)`은 1×1이고, 받는 커널은 `gather = {alpha}`를 선언해 `load_alpha(0)`으로 읽는다. tfjs가 1×1 텍스처를 `halfCR`에서 읽는 것과 같은 구조이고 프래그먼트마다 같은 텍셀을 읽는 것도 같다. 리드백도 유니폼 업로드도 없다. α = rr / pAp와 β = rr′ / rr는 원소 하나짜리 dispatch(프래그먼트 하나)로 따로 계산해 1원소 배열에 둔다. rr의 옛 값과 새 값은 1원소 배열 둘을 번갈아 쓴다.

**6. 내적은 곱을 첫 단계에 녹인다.** 첫 단계의 본문만 `acc += load_a(i) * load_b(i)`이고 나머지 단계는 합이다. tfjs의 곱 + unpack + reduce(2^20에서 드로우 6번, N 크기 중간 텍스처 둘)가 드로우 4번, N 크기 중간 배열 0개가 된다. 같은 자리에 잔차를 넣으면 Jacobi의 ‖b − Ax‖²도 한 피라미드다(첫 단계가 원소마다 스텐실을 gather). 그러니 helper의 모양은 "첫 단계의 항을 내는 본문 + 고정된 합 단계"다. r·r은 같은 배열을 두 gather 이름에 묶는다(돌려 보지 않음).

**7. CG 한 반복의 드로우 수(내 셈).** W = 64, N = 2^20: 행렬-벡터 1, 내적 둘 4 + 4, α·β 2, `x`와 `r`의 갱신을 MRT로 1, `p`의 갱신 1 = **13번**. tfjs식으로는 20번 남짓 + 행렬-벡터(§6). 반복 전체는 `repeat`이 아니라 이 열을 k번 기록한 커맨드 버퍼다.

**8. 잔차를 화면으로 꺼내는 길.** tfjs는 float을 `readPixels(RGBA, FLOAT)`로 읽고(동기, 또는 PBO + 펜스), 가능 여부를 float 텍스처의 FBO 부착으로 판정한다. gpu-io에 이은 둘째 근거다. 다만 tfjs가 읽는 대상은 항상 decode 패스가 만든 RGBA 텍스처이고 R32F 부착을 직접 읽는 코드는 없다. glcb에서 1원소 R32F 배열의 묶음 FBO를 RGBA/FLOAT로 읽는 것이 WebGL 검증을 지나는지는 `test/real_gl`과 브라우저에서 확인할 일이다.

### 가져오지 않을 것

| 무엇 | 왜 |
|---|---|
| 크기를 소스와 캐시 키에 박기 | 크기마다, 단계마다 프로그램이 생긴다. glcb는 `glcb_Shape`로 넘긴다 |
| 약수를 찾는 창(`nearestDivisor`) | 소수 N에서 프래그먼트 하나가 N번 돈다 |
| 보간된 UV로 원소 찾기, `texture()`로 읽기 | 길고 가는 텍스처에서 보간이 틀린 기기가 있어 플래그까지 생겼다(이슈 6775). `gl_FragCoord` + `texelFetch`에는 그 문제가 없다 |
| 연산마다 즉시 드로우, 거르지 않는 상태 | 실행마다 GL 11번과 문자열 조립. glcb의 커맨드 버퍼와 퓨전이 정확히 이것의 반대다 |
| 패킹 | 값은 그대로인데 이음매마다 pack/unpack 패스가 생긴다. 레인이 필요하면 glcb에는 RG/RGBA 배열이 있다 |
| 정수를 float 텍스처에 | 2^24 위의 인덱스가 깨진다. glcb에는 I32/U32 배열이 있다 |
| CPU 전달과 유니폼 업로드의 문턱(128, 4) | 값이 어디 사는지에 따라 경로가 갈려 결과와 시간이 재현되지 않는다 |
| `1.0 / 1e-20`을 무한대로 | min/max의 초기값이 필요하면 첫 원소로 시작한다 |
| 허용 오차 1e-3의 테스트 | glcb는 CPU 참조에서 ulp로 잰다 |
| 텍스처·쿼리·싱크를 지우지 않기 | glcb는 링과 `glDeleteSync`로 수를 묶어 둔다 |

## 10. 확인하지 못한 것

- 아무것도 실행하지 않았다. 패스 수는 세 함수를 옮겨 계산한 값이고, GL 호출 수는 소스를 따라 센 값이다.
- reduce 단계의 텍스처 크기는 MAX_TEXTURE_SIZE 16384를 가정한 추정이다.
- packed `multiply`와 `ReduceProgram` 사이의 unpack 패스, 1×1 스칼라가 packed 프로그램에 들어갈 때의 pack 패스는 `runWebGLProgram`의 분기에서 이끈 것이다. CG 한 반복의 드로우 수(tfjs 쪽 20번 남짓)도 그 위에 선 어림이다.
- `dot(values, ones)` 안의 덧셈 순서가 실제 드라이버에서 어떤지, `this.disjoint`를 한 번만 읽는 것이 쿼리를 멈추게 하는지는 추정이다. 쿼리와 싱크를 지우지 않는다는 것은 grep의 결과일 뿐이다.
- 읽지 않은 것: `shader_compiler.ts`의 3D–6D 샘플러와 packed 샘플러(l.417-473, 523-806, 1048-1101, 1218-1722, 1740-1817), `glsl_version.ts`의 l.137 뒤, `argminmax_packed_gpu.ts`, `reshape_packed_gpu.ts`, `unpack_gpu.ts`, `encode_matrix_gpu.ts`, `decode_matrix_packed_gpu.ts`, `Einsum.ts`, 테스트 전부, 다른 백엔드(wasm, webgpu, cpu). `kernels/Mean.ts`와 `kernels/Multiply.ts`는 grep으로만, `conv_gpu.ts`는 루프만, `webgl_util.ts`는 l.49-239, 306-372, 470-510을 건너뛰었다.
- `mulmat_gpu.ts`는 없다. unpacked 행렬곱 프로그램은 이 커밋에 없고 `mulmat_packed_gpu.ts`뿐이다.
- glcb 쪽: 입력 배열 없이 gather만 하는 그리드 커널, 같은 배열을 두 gather 이름에 묶기, 1원소 배열을 `load_alpha(0)`으로 읽기, 원소 하나짜리 dispatch는 헤더를 읽고 막는 곳이 없다고 본 것이다(`kernel.h` `plan` l.640-690, `glcb.h` `createBindGroup` l.667-716). 돌려 보지 않았다.
- glcb 쪽: 고정 창 W = 64가 √N 창보다 빠른지, 상수 루프 한계가 실제로 풀리는지, 번역기가 곱-덧셈을 융합하는지는 모른다. llvmpipe와 `gpu` 작업 양쪽에서 재야 한다.

## 11. 읽은 파일

tfjs (`7f5309f`), `tfjs-backend-webgl/src/`:

- `backend_webgl.ts` 전체, `gpgpu_context.ts` 전체, `gpgpu_math.ts` 전체, `texture_manager.ts`, `flags_webgl.ts`, `tex_util.ts`, `gpgpu_util.ts`, `canvas_util.ts`
- `shader_compiler.ts` (`makeShader`, 접두부, 스칼라·1D·2D 샘플러, 유니폼 샘플러, 출력 좌표 0D–2D, `getSamplerAtOutputCoords`), `glsl_version.ts` (l.137까지), `webgl_util.ts` 일부, `shader_compiler_util.ts`의 `encode_float` 머리
- `reduce_gpu.ts`, `mean_gpu.ts`, `argminmax_gpu.ts`, `kernel_utils/reduce.ts`, `kernel_utils/arg_min_max.ts`, `kernel_utils/kernel_funcs_utils.ts`
- `kernels/Sum.ts`, `Sum_impl.ts`, `Max.ts`, `Mean_impl.ts`, `BatchMatMul_impl.ts`, `GatherV2.ts`, `Reshape.ts`, `Conv2D.ts`
- `mulmat_packed_gpu.ts`, `unaryop_gpu.ts`, `binaryop_gpu.ts`, `gather_gpu.ts`, `pack_gpu.ts`, `decode_matrix_gpu.ts`, `encode_float_gpu.ts`, `conv_gpu.ts`의 루프

tfjs, 그 밖: `tfjs-core/src/ops/reduce_util.ts`, `ops/dot.ts`, `util_base.ts` (`nearestDivisor`, `repeatedTry`), `test_util.ts` (허용 오차), 루트 `LICENSE`.

glcb: `glcb/glcb.h`, `glcb/kernel.h` (비교 표의 줄 번호 확인용).
