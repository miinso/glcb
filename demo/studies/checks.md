# 스터디에서 확인하지 못했던 것의 확인

다섯 스터디의 "확인하지 못한 것" 절에 남은 항목을 2026-11-18에 다시 본 기록이다.
돌려서 확인한 것은 `demo/checks_test.cc`(`//demo:checks_test`, 헤드리스 ANGLE + WebGL 검증, llvmpipe)와
`demo/sort.html`(브라우저)에 있다. 대상 리포의 코드는 여기서도 실행하지 않았다.

## glcb에서 돌려 확인한 것

| 항목 | 출처 | 결과 | 어디서 |
|---|---|---|---|
| 정렬 커널 스케치가 컴파일되고 맞는가 (`while`, 시프트, `iter`에서 단계 계산) | aadebdeb | 된다. `repeat` 하나로 55패스(1,024쌍)와 210패스(1,048,576쌍), 결과가 `std::sort`와 같다. gather 복사 0 | `Checks.ANetworkOfComparesInOneRepeatSortsAsTheCpuDoes`, `TheNetworkSortsAnArrayOfManyRows` |
| 같은 커널이 그래픽카드의 Direct3D 11에서도 맞는가 | aadebdeb | 맞다. Radeon, Brave와 Firefox 둘 다 PASS | `demo/sort.html`, 임시 프로브 run 44233741333의 `gpu` 잡 |
| 2^20 정렬 "약 43 ms" 추정 | aadebdeb | **틀렸다. 실측 약 100 ms** (Brave 102.7 / 96.5, Firefox 116 / 108). 패스당 약 0.47 ms로, 추정에 빌린 `gather/grid`(0.205 ms)의 2.3배다. 65,536쌍은 5.0–5.5 ms | 같은 프로브 |
| 입력 배열이 없는 커널을 `plan`이 받는가 | aadebdeb, tfjs | 받는다. 계획·바인드·실행 모두 됨 | `Checks.AKernelWithNoInputFindsEachKeysRunBySearching` |
| 셀 범위 표를 scatter 없이 이진 탐색으로 | aadebdeb | 된다. CPU의 `lower_bound`와 전부 일치. Radeon에서도 (262,144개 키) | 위 테스트, `demo/sort.html` |
| 래스터 패스가 배열의 텍스처를 타깃으로 삼고 그 뒤 커널이 gather | dli, austinEng, gpu-io | 된다. 호출자가 만든 FBO를 `PassDesc::fbo`에. 가산 블렌드 점 100개의 합이 정확하고, 이어지는 커널이 그 값을 읽는다 | `Checks.PointsAddedIntoAnArraysTextureAreWhatAKernelGathers` |
| float·정수 텍스처의 `readPixels` (`RGBA/FLOAT`, `RGBA_INTEGER/INT·UNSIGNED_INT`) | gpu-io, tfjs | WebGL 검증이 켜진 컨텍스트에서 된다. R32F 1레인 배열도 `RGBA/FLOAT`로 읽힌다 | 위 테스트들. Radeon의 두 브라우저에서는 벤치 페이지의 `blend/grid`가 이미 이 경로로 읽고 있었다 |
| 같은 배열을 두 gather 이름에 묶기, 원소 하나짜리 실행, 1원소 배열을 `load_alpha(0)`으로 | tfjs | 셋 다 된다. 256개 제곱합 5,559,680이 정확하고 그 스칼라로 스케일한 결과도 정확 | `Checks.ASumFoldedDownToOneElementIsAScalarTheNextKernelGathers` |
| 기기에서 접은 합과 내적이 CPU의 fold와 비트 단위로 같은가 (그래픽카드) | tfjs | 같다. 패턴 없는 float 1,048,576개, 윈도 64. Radeon(Direct3D 11)의 Brave와 Firefox, SwiftShader 모두 합 `0xcc6fda30`, 내적 `0x5425630e`. 곱은 덧셈 전에 float로 반올림된다: 융합(FMA)했다면 `0x54256310`이었을 것 | `test/wasm/smoke.html`의 14번째 시나리오 (main, miinso/glcb#47), run 44247606926의 `gpu` 잡 |
| CG 한 반복을 스칼라 readback 없이 명령 시퀀스로 | austinEng, tfjs | 된다. 커널 셋(`apply`, `advance`, `direct`)과 리덕션 넷, 128 x 128에서 반복당 드로우 9번. 10반복 뒤 x 16,384개와 r·r이 CPU와 비트 단위로 같다 (llvmpipe). 16 x 16에서 40반복이면 잔차가 b의 1/10000 아래 | `test/real_gl/solver_test.cc` (miinso/glcb#48) |
| CG 반복의 그래픽카드에서의 결과 | austinEng, tfjs | 돈다. 비트까지 같지는 않다. Radeon 네이티브(Direct3D 11과 OpenGL 드라이버 둘 다)에서 16반복 뒤 x가 CPU 기준에서 최대 원소의 3, 5, 4 ulp(32², 256², 1024²), llvmpipe와 Direct3D 소프트웨어 래스터라이저는 0. 허용치는 256. Jacobi는 어디서나 비트까지 같다. 반복당 73 us(32²), 274 us(256²), 2.94 ms(1024², Jacobi 5.8스텝) | `bench/solvers.h`, `//bench:dispatch_bench`의 `cg/grid`·`relax/grid`, pull request 50의 `gpu` 잡 |
| Radeon의 CG가 CPU와 3~7 ulp 다른 원인 | (glcb 벤치) | 나눗셈 하나뿐이다. 반복 하나를 연산별로 떼어 65,536원소로 돌리면 A p, 두 내적의 64개짜리 창 전부, 갱신 셋(`x + αp`, `r − αq`, `r + βp`)은 모든 원소가 CPU와 비트까지 같고(곱을 덧셈에 융합했다면 드러났을 13,442~16,174원소 포함), `a / b`만 다르다: 구분되는 16,150개 중 13,347개가 "반올림한 역수와의 곱", 2,120개가 반올림한 몫, 전체 65,536개 중 3,982개는 둘 다 아니고 반올림한 몫에서 최대 2 ulp. 카드는 역수를 곱하는데 그 역수도 늘 반올림 값은 아니다. 그래서 어떤 CPU 모델도 카드의 풀이와 비트가 같지 않다(역수 나눗셈·융합 갱신·융합 내적의 8개 조합과 32²에서 2~4 ulp, 256²에서 3~5 ulp; 소프트웨어 래스터라이저는 "모두 반올림"과 0). Brave와 Firefox가 같고, 브라우저에서의 거리는 네이티브와 같은 3, 5, 4이며 2048²에서 7 | 벤치 페이지 표 아래 줄 (miinso/glcb#52의 `gpu` 잡), `bench/solvers.h`의 `probe`, `taken` |

처음부터 통과한 테스트들이라 결함을 심어 봤다: 10개 중 10개가 잡혔다
(동률 비교, 짝 거리, 방향, 범위 끝, 블렌드 끔, 패스 하나 부족, 둘째 gather 무시, 마지막 부분합 누락, 스칼라 값, 한 원소 실행 누락).

## 소스와 명세를 다시 읽어 확인한 것

| 항목 | 출처 | 결과 | 근거 |
|---|---|---|---|
| Jacobi 반복에 묵은 압력이 남는다 | dli | 맞다 | `simulator.js:499-512`: 루프 앞에서 `pressureTexture`만 지운다. `tempSimulationTexture`는 Jacobi 루프에서만 쓰이고(`:100,261,506,511`) 지워지지 않는다. `jacobi.frag`는 공기 셀에서 `discard`. 그래서 예전 프레임에 유체였다가 지금 공기인 셀의 옛 압력이 한 번 걸러 한 번 읽힌다 |
| 구 세분 루프가 한 번만 돈다 | dli | 맞다 | `renderer.js:96-99`: 안팎 루프가 같은 `var i` |
| physarum 침착은 겹치면 한 번만 더해진다 | gpu-io | 맞다 | `examples/physarum/index.js:385`의 주석이 그렇게 적고 있다 ("merged together and only count once") |
| 전처리자 1단계의 덮어쓰기 | austinEng | README의 식과 다르다 | `pressure-ipp-frag.glsl:42,45,48`의 세 분기가 각각 `curr[2] = curr[1] - …`라 마지막 항만 남는다. README:75의 식은 행렬 곱(세 항의 합)이고 2단계(`:53-59`)는 `-=`로 누적한다. 의도인지는 알 수 없다 |
| IC(0) 파면 패스는 정확한 삼각 풀이인가 | austinEng | 근사다 | `sim.js`의 패스 수는 `max(cx, cy, cz)`, `pressure-precondition-frag.glsl:25`는 `idx.x, y, z <= u_iter`인 셀을 매 패스 다시 계산한다. 셀 (x, y, z)의 값이 정해지려면 선행 셀이 먼저 정해져야 해서 x + y + z 패스가 필요하다 (읽고 따진 것) |
| float 타깃의 가산 블렌드에 `EXT_float_blend`가 필요한가 | austinEng, dli | 필요하지만, 지원하는 기기에서는 `EXT_color_buffer_float`를 켤 때 암묵적으로 켜진다. 지원하지 않는 기기에서는 블렌드 드로우가 `INVALID_OPERATION` | KhronosGroup/WebGL `extensions/EXT_float_blend/extension.xml:24-48`. Radeon의 두 브라우저는 둘 다 지원한다 (`tools/gpu/renderer.html`의 출력) |

## 확인하지 않은 채 둔 것

- 대상 리포의 페이지를 실행해 보는 것: fps, 수렴 정도, half-float 누적 오차, 배포된 번들이 소스와 같은지.
- gpu-io에서 크기가 다른 레이어 사이의 `step`으로 reduction을 짤 수 있는지: glcb 쪽 설계에는 필요 없어졌다.
- 가산 블렌드 scatter(래스터 패스가 배열의 텍스처에 점을 더하는 것)의 그래픽카드에서의 결과: llvmpipe에서만 돌렸다. gather 합산은 위 표의 스모크 시나리오로 Radeon에서 확인됐다.
- 정렬 페이지의 시간은 프로그램의 첫 드로우(드라이버의 컴파일)를 포함한다. 2^20을 두 번 돌린 값이 비슷해 지배적이지는 않다.
