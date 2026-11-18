# 케이스 스터디: aadebdeb의 bitonic 정렬과 이웃 탐색 (WebGL2)

`demo/candidates.md`의 "bitonic 정렬", "SPH/boids(이웃 탐색)" 후보를 위한 선행 사례 읽기.
두 리포의 소스를 전부 읽고 썼다. 실행해 보지는 않았다. "읽음"은 그 커밋의 소스에서 본 것, "추정"은 거기서 내가 끌어낸 것이다.

## 1. 한눈에

| | `aadebdeb/WebGL2_BitonicSort` | `aadebdeb/WebGL2_GPGPU_NeighborSearch` |
|---|---|---|
| 커밋 | 9a91013 (2019-05-29) | dbff09c (2019-05-29) |
| 라이선스 | MIT | MIT |
| 크기 | `main.js` 387줄, `index.html` 23줄 | `js/gpu-2d.js` 845, `gpu-3d.js` 900, `cpu-2d.js` 305, `cpu-3d.js` 408, `util.js` 183, `math.js` 296줄 |
| 무엇 | float 텍스처 하나를 bitonic 네트워크로 정렬, 회색조로 그림 | 입자를 격자 셀 키로 정렬 → 셀별 범위 표 → 입자마다 이웃 가중합, 히트맵 색 |
| 외부 코드 | 없음 | `lib/stats.min.js`(mrdoob stats.js), `lib/dat.gui.min.js`(Google Data Arts, Apache-2.0). GL 래퍼 라이브러리는 없음 |

쓰는 WebGL2 기능 (읽음):

| 기능 | 어디서 |
|---|---|
| `EXT_color_buffer_float` | `R32F`(정렬 리포 `createTexture`, main.js:58), `RG32F`/`RGBA32F`(입자 위치·속도, gpu-2d.js:524, gpu-3d.js:546)를 렌더 타깃으로. `getExtension`만 부르고 결과는 확인하지 않음 (main.js:208, gpu-2d.js:577) |
| 정수 텍스처 렌더 타깃 | `RG32UI`(키, 입자 번호) gpu-2d.js:543, `RG32I`(셀의 시작·끝) gpu-2d.js:557. 확장 없이 코어 |
| `texelFetch`, `textureSize`, 정수 연산(`<<`, `&`, `%`) | 모든 셰이더 |
| MRT 2장 | 위치·속도를 한 드로우로 (`gl.drawBuffers`, gpu-2d.js:530) |
| transform feedback + `gl_VertexID` | 이웃 가중합을 정점 셰이더에서 계산해 버퍼로 (`findNeighbors`, gpu-2d.js:775-791) |
| 인스턴싱 + `gl_InstanceID` | 3D에서 구 메시를 입자 수만큼 (gpu-3d.js:873) |

## 2. bitonic 정렬

### 자료 배치 (읽음)

- 값: `R32F` 정사각 텍스처 한 장, NEAREST. 키만 있고 딸린 값(payload)은 없다 (main.js `createTexture`:55-65).
- 1차원 인덱스 ↔ 텍셀: `index = x + y * u_size`, 반대로 `(index % u_size, index / u_size)` (`convertCoordToIndex`/`convertIndexToCoord`, main.js:129-135).
- 크기: 한 변 `2^k` (선택지 k = 4..9, index.html), 원소 수 N = `4^k`. `sizeN = 2 * size`가 `log2 N`이다 (`reset`, main.js:316-318).
  2의 **짝수** 거듭제곱만 된다: 정사각 텍스처라서이고, 네트워크 자체는 2의 거듭제곱이면 된다 (추정).
- 읽는 쪽·쓰는 쪽 프레임버퍼 두 개를 패스마다 맞바꾼다 (`swapFramebuffer`, main.js:290-294).

### 셰이더 안의 네트워크 (읽음: `KERNEL_FRAGMENT_SHADER_SOURCE`, main.js:117-160)

유니폼 둘이 패스를 정한다: `u_blockStep` = i (0..L-1), `u_subBlockStep` = j (0..i). L = log2 N.

| 단계 | 식 | 뜻 |
|---|---|---|
| 짝까지 거리 | `d = 1 << (i - j)` | 스테이지 i는 거리 `2^i`에서 시작해 1까지 반씩 줄인다 |
| 방향 | `up = ((index >> i) & 2) == 0` | 인덱스의 비트 `i+1`: 크기 `2^(i+1)` 블록마다 오름/내림이 번갈아 간다. 마지막 스테이지는 전부 오름 |
| 짝 | 비트 d가 0이면 `index \| d`, 1이면 `index & ~d`이고 `up`을 뒤집음 | 쌍의 아래쪽·위쪽이 같은 비교를 서로 반대편에서 본다 |
| 교환 | `(a > b) == up`이면 짝의 값 b를, 아니면 자기 값 a를 쓴다 | 텍셀마다 "내가 가질 값"만 고른다. 쓰기는 자기 텍셀에만 |

한 패스 = 전체 화면 사각형 한 번, 텍셀당 `texelFetch` 2번(자기, 짝). 분기는 있지만 scatter는 없다.

### 패스 수와 구동 (읽음: `measureTime`, main.js:350-366)

```js
for (let i = 0; i < sizeN; i++)
  for (let j = 0; j <= i; j++) { executeKernel(..., i, j); swapFramebuffer(); }
```

패스 수 = `L(L+1)/2`, L = log2 N.

| N | L | 패스 | 원소·패스 |
|---|---|---|---|
| 2^16 (256²) | 16 | 136 | 약 890만 |
| 2^18 (512², 이 리포의 최대) | 18 | 171 | 약 4480만 |
| 2^20 | 20 | 210 | 약 2억 2000만 |

패스마다 `gl.useProgram`, 텍스처 바인드, 유니폼 3개, VAO 바인드, `drawElements`를 다시 한다 (`executeKernel`, main.js:266-283).

### 결과 확인 (읽음)

- 정렬됐는지 검사하는 코드가 없다. 결과 텍스처를 회색조로 그릴 뿐이다 (`render`, main.js:253-264).
- 시간 측정은 드로우 호출 루프 앞뒤의 `performance.now()` 차이다. `gl.finish`도 `readPixels`도 없다.
  그래서 표시되는 시간은 명령을 넣는 데 걸린 시간이지 GPU가 끝낸 시간이 아닐 수 있다 (추정).
- 초기값은 셰이더 해시 난수(`fract(sin(dot(...)))`, main.js:108-114)다. 같은 값이 여럿 나올 수 있다.

## 3. 이웃 탐색

### 프레임 한 번 (읽음: `render` → `updateParticles` → `constructBuckets` → `findNeighbors`, gpu-2d.js:743-841)

| # | 패스 | 읽는 것 | 쓰는 것 | 드로우 |
|---|---|---|---|---|
| 1 | 입자 이동 (`UPDATE_PARTICLE`, :39-79) | 위치, 속도 (`RG32F`) | 위치, 속도 (MRT 2) | 전체 화면 사각형 |
| 2 | 셀 키 만들기 (`INITIALIZE_BUCKET`, :236-266) | 위치 | `RG32UI` (셀 번호, 입자 번호) | 사각형 |
| 3 | 정렬 (`SWAP_BUCKET_INDEX`, :268-314) | (셀, 입자) 쌍 | 같은 형식, 핑퐁 | 사각형 × `L(L+1)/2` |
| 4 | 셀 범위 표 (`INITIALIZE_BUCKET_REFERRER`, :316-406) | 정렬된 쌍 | `RG32I` (시작, 끝), 셀당 한 텍셀 | 사각형 (셀 텍스처 크기) |
| 5 | 이웃 가중합 (`FIND_NEIGHGBORS` 정점 셰이더, :81-173) | 위치, 정렬된 쌍, 범위 표 | 버퍼 (vec3 색), transform feedback | `POINTS` × N, 래스터 버림 |
| 6 | 그리기 | 위치 텍스처, 색 버퍼 | 화면 | `POINTS` × N (3D: 인스턴스 구) |

프레임당 드로우: `L(L+1)/2 + 5`. 기본값 N = 2^14 (GUI `N` = 7, :612-614)이면 105 + 5 = 110, 최대 N = 2^16이면 141.
정렬이 드로우의 95% 이상이다.

### 셀 키 (읽음)

- 균일 격자, 해시 아님. 셀 한 변 = `2 * viewRadius` (지름). 시뮬레이션 공간은 [0,1]².
- `bucketIndex = cx + cy * bucketNum.x`, `bucketNum = int(1 / (2r)) + 1` (`getBucketIndex`, :252-256). 3D는 `+ cz * nx * ny` (gpu-3d.js:274-277).
- 텍셀에 `uvec2(셀 번호, 입자 번호)`를 쓴다 (:263). 입자 번호는 위치 텍스처의 `x + y * width`.

### 정렬 (읽음)

2장과 같은 네트워크. 다른 점은 비교 한 줄이다 (gpu-2d.js:307):

```glsl
if (a.x == b.x || (a.x >= b.x) == up) { o_bucket = b; } else { o_bucket = a; }
```

- 키만 비교하고 입자 번호는 따라간다.
- `a.x == b.x ||`가 중요하다. 키가 같을 때 쌍의 양쪽이 **둘 다** 짝의 값을 가져가서 맞바꾼다.
  이 절이 없으면 한쪽만 가져가 한 입자가 두 번 나오고 다른 입자가 사라진다 (추정: 2장의 `(a > b) == up`에 payload를 붙이면 그렇게 된다).
  대가로 같은 키끼리는 패스마다 자리를 바꾸므로 정렬은 안정적이지 않다. 셀 안 순서는 쓰지 않으니 여기서는 문제가 없다.

### 셀 범위 표: scatter 없이 이분 탐색 (읽음: gpu-2d.js:339-405)

- 셀 텍스처의 텍셀 하나가 셀 하나다. 그 프래그먼트가 **정렬된 배열 전체를 이분 탐색**해 자기 셀 번호의 첫 인덱스와 마지막 인덱스를 찾는다.
- `binarySearchMinIndex`(:344-362)가 하한, `binarySearchMaxIndex`(:364-382)가 상한. 각각 최대 `u_particleNumN + 1` = L + 1번 돈다.
- 없는 셀과 셀 수를 넘는 텍셀은 `(-1, -1)` (:396-399, :353-358).
- 비용: 셀당 `texelFetch` 약 2(L+1)번, 드로우 1번. 점 드로우도 블렌딩도 없다.
- 셀 텍스처 한 변: 2D는 `ceil(1/(2r))`보다 큰 최소의 2의 거듭제곱 (:639-646), 3D는 한 변의 제곱이 셀 수(세제곱)를 넘는 최소의 2의 거듭제곱 (gpu-3d.js:687-691).

### 이웃 열거 (읽음: `findNeighbors`와 `main`, gpu-2d.js:101-172)

- 셀이 지름 크기라서 자기 셀과, 셀 안에서 자기가 치우친 쪽의 이웃만 본다: `fract(pos / 2r) < 0.5 ? -1 : 1` (:154-161).
  2D는 2×2 = **4셀**, 3D는 2×2×2 = **8셀** (gpu-3d.js:171-190). 9/27셀이 아니다.
- 셀마다 범위 표에서 `(시작, 끝)`을 읽고 `for (i = 시작; i <= 끝; i++)`로 정렬된 쌍 → 입자 번호 → 위치를 읽는다 (:115-127).
  이웃 하나에 `texelFetch` 2번.
- **셀당 입자 수 상한이 없다.** 반복 횟수가 자료에 달려 있다.
- 결과는 가중합 `(r - d) / r`의 합이고 히트맵 색으로 바꿔 transform feedback으로 버퍼에 쓴다 (프로그램은 `createFindNeighborsProgram`, :479-483; varying `o_color`).
- 2D는 색 버퍼 하나를 TF 타깃과 정점 속성으로 번갈아 쓰고, 3D는 버퍼 둘을 맞바꾼다 (`swapColorVbo`, gpu-3d.js:711-717).

### 2D와 3D의 차이 (읽음: `diff js/gpu-2d.js js/gpu-3d.js`)

- 위치·속도 `RG32F` → `RGBA32F`, 셀 번호에 z 항, 4셀 → 8셀, 점 → 인스턴스 구(`gl_InstanceID`로 위치 텍스처를 읽음), 깊이 테스트.
- 파이프라인과 정렬·이분 탐색 셰이더는 같다.
- 3D의 정렬 셰이더는 출력을 `uvec3`으로 선언하지만(gpu-3d.js:296) 타깃은 여전히 `RG32UI`다(gpu-3d.js:565). 셋째 성분은 쓰이지 않는다.

### CPU 페이지 (읽음: `js/cpu-2d.js`, `js/cpu-3d.js`)

- 입자 이동은 transform feedback으로 버퍼에 하고(`updateParticles`, cpu-2d.js:251-272), 매 프레임 `getBufferSubData`로 **동기 리드백**한다 (:196-197).
- JS 배열의 배열로 셀을 만들고(:199-212) 같은 2×2 규칙으로 가중합을 구해(:230-245) `bufferSubData`로 올린다 (:247-248).
- 기본 입자 수가 2^10으로 GPU 페이지(2^14)보다 작다 (cpu-2d.js:145-146).
- GPU 결과와 자동으로 비교하는 코드는 없다. README 말대로 눈으로 견주는 용도다.

## 4. 수치적 선택과 한계

| 항목 | 내용 | 근거 |
|---|---|---|
| 키 형식 | 독립 정렬은 `R32F`, 이웃 탐색은 `RG32UI`. 정수 키는 비교가 정확하고 float 렌더 타깃 확장이 필요 없다 | 읽음 |
| N | 4^k만. 독립 정렬 최대 2^18, 이웃 탐색 최대 2^16 (GUI 범위) | 읽음 |
| 동률 | 독립 정렬은 처리 없음(키만 있어 무해), 이웃 탐색은 맞바꾸기. 결정적인 순서는 어느 쪽도 주지 않는다 | 읽음 + 추정 |
| 셀당 입자 수 | 상한 없음. 초기 위치가 `sqrt(random)`이라 (1,1) 쪽이 빽빽하다 (gpu-2d.js:28-31): 최악 셀이 프레임 시간을 정한다 | 읽음 + 추정 |
| 셀 크기 | 탐색 반지름의 2배. 보는 셀은 4/8개로 줄지만, 한 변이 반지름인 셀에 견주면 셀당 입자는 2D에서 4배다 | 읽음 + 추정 |
| 경계 | 벽을 넘으면 속도 부호를 뒤집고 그 스텝을 되돌린다 (gpu-2d.js:59-74). 셀 수가 `int(1/2r) + 1`이라 위치 1.0도 범위 안이다. 음수 위치를 `uint`로 바꾸는 경우의 방어는 없다 | 읽음 |
| 매 프레임 전체 재정렬 | 이전 프레임의 순서를 재사용하지 않는다. 입자는 원래 자리에 있고 (셀, 번호) 쌍만 정렬한다 | 읽음 |
| 정확성 검증 | 없음 | 읽음 |

## 5. glcb로 옮기면

### 정렬은 지금 있는 것만으로 된다 (나중에 실행해 확인: `checks.md`, `demo/sort.h`)

`repeat`는 스텝마다 같은 파라미터를 주고 `iter`만 바꾼다 (`CommandBuffer::repeat`, glcb/glcb.h:412-441).
그래서 스테이지 i와 스텝 j가 둘 다 변하는 네트워크를 **한 `repeat` 명령으로** 돌리려면 커널이 `iter`에서 (i, j)를 직접 구해야 한다.
세 가지 길이 있고 모두 새 라이브러리 코드가 필요 없다.

| 방식 | 명령 수 (N = 2^20) | 비고 |
|---|---|---|
| `iter`에서 (i, j)를 루프로 계산 | `repeat` 1개, 스텝 210 | 원소마다 최대 L번 도는 정수 루프가 붙는다 |
| (i, j) 표를 작은 배열로 gather: `load_plan(iter)` | `repeat` 1개 | 일정이 자료가 된다. gather 하나 추가 |
| 패스마다 `dispatch` + 파라미터 `{stage, step}` | `setBindGroup` + `dispatch` 210쌍 | aadebdeb 방식 그대로. 파라미터 블록 210개 |

첫째 방식의 스케치. glcb API에 맞춰 내가 쓴 것이고 **컴파일도 실행도 하지 않았다**:

```cpp
// (key, payload) 쌍의 오름차순 정렬. 원소 수는 2의 거듭제곱.
glcb::kernel::Kernel bitonic() {
    using glcb::kernel::Scalar;
    const glcb::kernel::Type pair{Scalar::U32, 2};  // x: 키, y: 원소 번호
    glcb::kernel::Kernel k;
    k.name = "bitonic";
    k.in = k.out = {{"item", pair}};
    k.gather = {{"items", pair}};  // 같은 배열을 짝의 인덱스로 읽는다 (쓰는 배열과 이름이 달라야 함)
    k.body =
        "int stage = 0, first = 0;\n"  // 패스 iter는 스테이지 stage의 (iter - first)번째 스텝
        "while (first + stage + 1 <= iter) { first += stage + 1; ++stage; }\n"
        "int d = 1 << (stage - (iter - first));\n"
        "bool low = (gid & d) == 0;\n"
        "bool up = (((gid >> stage) & 2) == 0) == low;\n"
        "uvec2 other = load_items(low ? gid | d : gid & ~d);\n"
        // 키가 같으면 번호로 가른다: 전순서라 동률 처리가 따로 필요 없고 결과가 결정적이다.
        "bool greater = s.item.x > other.x || (s.item.x == other.x && s.item.y > other.y);\n"
        "if (greater == up) s.item = other;";
    return k;
}
// 구동: 배열 둘을 오가는 바인드 그룹 there/back, 둘 다 gather에 자기 입력 배열을 건다.
//   cb.setComputePipeline(sort);
//   cb.repeat(L * (L + 1) / 2, {there, back}, n, 1);   // L = log2 n
```

aadebdeb와 다르게 한 것:

- **전순서 비교** (키, 번호). 동률 맞바꾸기 절이 필요 없고, CPU의 `std::sort`와 비트 단위로 같은 결과가 나온다. glcb의 "CPU와 비교" 관례에 맞는다.
- **정수만** (`U32`). Grid 백엔드에서 float 타깃 확장 없이 돈다 (`gridLimit`은 `F32` 출력만 `floatTargets`를 요구, glcb/kernel.h:638-640).
- 배열은 **`Home::Texture`**. 버퍼에 두면 패스마다 gather 복사가 한 번씩 생긴다 (210회): `gatherCopies()`가 0이어야 한다.

주의할 것:

- `repeat`가 홀수 스텝이면 결과가 첫 그룹이 쓰는 쪽에, 짝수면 원래 배열에 있다 (glcb.h:415-417). L(L+1)/2의 홀짝은 L에 따라 다르다.
- 2의 거듭제곱이 아니면 최대 키(`0xFFFFFFFF`)로 채워야 한다. 텍스처 접기는 `load_`가 마스크와 시프트로 하므로(kernel.h:425-433) 정사각일 필요는 없다: aadebdeb의 "4^k만" 제약은 없다.
- 비용 감: 벤치의 `gather/grid` 100만 원소가 Radeon에서 스텝당 약 205 µs였다. 같은 속도라면 210패스는 약 43 ms다. 측정이 아니라 곱셈이다.
  **나중에 잰 값은 약 100 ms다** (`checks.md`): 이 추정은 2.3배 낙관적이었다.

### 셀 범위 표는 scatter가 필요 없다 (추정)

- aadebdeb처럼 **이분 탐색 커널**이면 gather만으로 된다: 셀 수만큼 디스패치하고, 원소(=셀)가 정렬된 `items`를 `load_`로 탐색해 `ivec2(시작, 끝)`을 쓴다.
  디스패치 크기(셀 수)와 gather 배열 크기(입자 수)가 달라도 된다: 크기 검사는 in/out 배열에만 있다 (glcb.h `dispatch`의 `c.count <= g.count`, 바인드 그룹의 count는 in/out의 최솟값, glcb.h:685-687).
- 대안인 "정렬된 배열에서 앞 원소와 키가 다르면 셀의 시작"은 그 사실을 셀의 텍셀에 써야 해서 scatter(점 래스터)가 든다. 이분 탐색이 더 싸고 glcb에 이미 맞는다.
- 이웃 열거는 gather 셋(`ranges`, `items`, `pos`)과 자료에 따라 도는 루프다. 텍스처 유닛 한도(16) 안이다. aadebdeb가 TF 정점 셰이더로 한 것은 glcb의 Feedback 백엔드 + gather와 같은 모양이다.

### glcb에 없는 것, 정확히

| 없는 것 | 영향 |
|---|---|
| 입력 배열이 없는 커널이 되는지 모름 | 셀 범위 표 커널은 읽을 입력이 없다. 안 되면 출력 배열을 입력으로도 걸면 된다 (미확인) |
| 텍스처 배열을 커맨드 버퍼로 리드백하는 길 | `readPixels`는 RGBA8뿐이다 (glcb.h:1323). 벤치는 라이브러리 밖에서 `glReadPixels(GL_RGBA_INTEGER, GL_UNSIGNED_INT)`를 직접 부른다 (bench/stories.h:132). 정렬 검증도 그렇게 하거나 Feedback 커널로 버퍼에 옮겨 `readBuffer` 해야 한다 |
| 가변 길이 출력 | 필요 없었다: 이웃 리스트를 만들지 않고 그 자리에서 열거한다 |
| scatter | 필요 없었다 |

정렬과 이웃 탐색을 위해 라이브러리에 **새 기능을 넣을 필요는 없어 보인다.** 빠진 것은 검증용 리드백 한 가지다.

### 어느 후보에 닿는가

| 후보 | 이 사례가 주는 것 |
|---|---|
| bitonic 정렬 | 커널 하나 + `repeat` 한 개로 가능. 후보 표의 "100만 개에 약 210패스"가 맞다 (L = 20) |
| SPH / boids | 정렬 → 이분 탐색 표 → 열거의 세 커널. 프레임당 패스의 95%가 정렬이라 정렬 비용이 곧 데모의 비용이다 |
| 입자-격자 중력(PM), PIC/FLIP | 격자→입자 gather 쪽은 같은 표로 된다. 입자→격자 누적은 "셀이 자기 범위의 입자를 gather해 합산"으로 scatter 없이도 쓸 수 있다 (추정: 셀당 입자 수만큼 도는 루프, 최근접 셀 누적에 한함. 여러 셀에 걸치는 가중치는 이웃 셀 범위까지 돌아야 한다) |
| Life / Flecs boids | 3D 페이지의 "위치 텍스처를 `gl_InstanceID`로 읽는 인스턴스 드로우"가 계산 결과를 복사 없이 그리는 또 한 가지 모양이다 |

## 6. 확인하지 못한 것

- 두 리포 모두 실행하지 않았다. 패스 수와 드로우 수는 소스의 루프에서 센 것이다.
- 3D 정렬 셰이더의 `uvec3` 출력을 `RG32UI` 타깃에 쓰는 것이 모든 드라이버에서 문제없는지.
- 위 커널 스케치: 컴파일, `while` 루프의 드라이버별 비용, `gid`/`iter`의 부호 있는 시프트가 의도대로인지.
- 입력 없는 커널을 glcb의 `plan`이 받는지 (거절 문구는 "no kernel of the program writes an array"뿐임을 kernel.h:651-684에서 봤지만 입력 0개 경로를 돌려 보지 않았다).
- README가 가리키는 Qiita 글(일본어)은 읽지 않았다.
- 43 ms 추정은 다른 워크로드(벤치의 `gather/grid`)의 수치를 빌린 것이다.

## 7. 읽은 파일

`/home/user/aadebdeb/WebGL2_BitonicSort` @ 9a91013: `main.js`, `index.html`, `README.md` (전부).

`/home/user/aadebdeb/WebGL2_GPGPU_NeighborSearch` @ dbff09c:

- 전부: `js/gpu-2d.js`, `js/util.js`, `js/cpu-2d.js`, `gpu-2d.html`, `gpu-3d.html`, `cpu-2d.html`, `README.md`
- `js/gpu-3d.js`: `gpu-2d.js`와의 diff 전체와 그 주변
- `js/cpu-3d.js`, `js/math.js`, `cpu-3d.html`: 구조와 2D와 다른 줄만
- `lib/`: 머리말만 (무엇인지 확인)

glcb 쪽: `glcb/kernel.h`(커널 필드, `addGather`, `gatherSource`, `gridLimit`, `plan`의 거절), `glcb/glcb.h`(`repeat`, `on(Repeat)`, `dispatch`, `createBindGroup`, `readPixels`), `bench/stories.h:132`.
