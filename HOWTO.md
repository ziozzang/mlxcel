# `mlxcel` Special Dynamic Platform — HOWTO 가이드

이 문서는 `special/qwen4-dynamic-platform` 브랜치에 추가된 **22개 독립 피처 커밋**의 빌드, 서버 기동, 설정, 실시간 API, 인서버 학습(N-gram PLE & Heretic), 동적 Looped Layer · 런타임 Pseudo-mHC · 자동 루프 최적화(`/scan/loop_optimize`), 파라미터 ID 주소 체계·직결 패치, 3모드 범용 뉴런 검색기(`contrast`/`auto`/`xray`), 화이트박스 어댑터 역할 부검(`/scan/explain`), 실시간 액티베이션 감지기(나락·PII·19금), L2 디스크 캐시 오프로딩 사용법을 한눈에 정리한 실전 매뉴얼입니다.

> **핵심 설계 원칙**
> - **단일 모델 VRAM · 재시작 0회**: 하나의 베이스 모델 위에서 수십 개의 가상 모델명(어댑터 밍글링·디코딩 정책·동적 레이어 루프)을 실시간으로 생성·수정·서빙합니다.
> - **서빙 중 무중단 인서버 학습**: N-gram PLE 팩트 주입/망각(MLX VJP)과 범용 Heretic 대조 학습(`< 100` 스칼라 TPE)을 스케줄러 유휴 틱 단위로 인터리빙 실행합니다.
> - **완전 격리 & 무비용 바이패스**: 어댑터가 없는 일반 요청은 GPU 추가 연산 `0`, `BatchScheduler`는 `adapter_cache_salt` 기준으로 프로파일 간 배치를 자동 격리합니다.

---

## 목차
1. [커밋 맵 (22개 독립 피처)](#1-커밋-맵-22개-독립-피처)
2. [빌드 및 서버 기동 (`xcrun metal` 자동 폴백 포함)](#2-빌드-및-서버-기동)
3. [동적 프로파일 · 디코딩 정책 · 어댑터 밍글링](#3-동적-프로파일--디코딩-정책--어댑터-밍글링)
4. [실시간 관리 REST API 레퍼런스](#4-실시간-관리-rest-api-레퍼런스)
5. [L2 NVMe 디스크 프롬프트 캐시 오프로딩](#5-l2-nvme-디스크-프롬프트-캐시-오프로딩)
6. [인서버 N-gram PLE 팩트 학습 · 언러닝 · 외과적 삭제 (Qwen4)](#6-인서버-n-gram-ple-팩트-학습--언러닝--외과적-삭제-qwen4)
7. [모델 비의존 인서버 Heretic `<100`-파라미터 대조 학습](#7-모델-비의존-인서버-heretic-100-파라미터-대조-학습)
8. [Heretic 키 파라미터 탐지 · Sparse Top-K 수술 · 실시간 개념/페르소나 탐침 현미경](#8-heretic-키-파라미터-탐지--sparse-top-k-수술--실시간-개념페르소나-탐침-현미경)
9. [동적 Looped Layer (`layer_loops`) & 올인원 밍글링](#9-동적-looped-layer-layer_loops--올인원-밍글링)
10. [실시간 액티베이션 감지기 (`monitors`: 나락·PII·19금·검열) & 소수 뉴런 외과적 프루닝 (`channel_top_k`)](#10-실시간-액티베이션-감지기-monitors-나락pii19금검열--소수-뉴런-외과적-프루닝-channel_top_k)
11. [파라미터 ID 주소 체계 (`param_patches`) & 범용 3모드 뉴런 검색기 (`/v1/special/scan`)](#11-파라미터-id-주소-체계-param_patches--범용-3모드-뉴런-검색기-v1specialscan)
12. [지원 모델 및 호환성 매트릭스](#12-지원-모델-및-호환성-매트릭스)

---

## 1. 커밋 맵 (22개 독립 피처)

| # | 커밋 | 기능 요약 |
|---|---|---|
| 1 | `ae1e802` | `xcrun metal` 미설치 환경에서 `MLX_METAL_JIT` + 사전 빌드 `mlx.metallib` 자동 폴백 |
| 2 | `9a518b9` | 동적 모델명 프로파일 레지스트리, 어댑터 밍글링 설정, 무중단 핫리로드 API |
| 3 | `6d212b1` | 모델 비의존 설정 기반 디코딩 정책 (듀얼페이즈 온도 `dual_temp` & 유니코드 스크립트 마스크 `script_mask`) |
| 4 | `59dbe05` | Qwen4 SPLE v1 `.ple` 오버레이 동적 핫스왑 및 다중 오버레이 밍글링 |
| 5 | `b954083` | 동적 Rank-2 출력 투영 차분 어댑터 및 다중 어댑터 선형 밍글링 |
| 6 | `5865d52` | Persona Cartridge (`h_last` 0-토큰 OOS 차단 게이트 + L16..L32 CAA 스티어링) |
| 7 | `72497ab` | 실시간 마이크로 모듈 파인튜닝 REST API (`/v1/special/finetune`) 및 자동 핫마운트 |
| 8 | `d25ae04` | Opt-in L2 NVMe 디스크 프롬프트 캐시 오프로딩 (`L2BlobStore` 추상화) |
| 9 | `c8d21fb` | MLX 네이티브 Reverse-mode VJP FFI (`value_and_grad_1`) 노출 및 autograd 호환 경로 |
| 10 | `689926f` | 네이티브 인서버 무중단 Qwen4 N-gram PLE 트레이너 |
| 11 | `4de9ff6` | 학습 종료 기준(`criteria`), 미니배치 그래디언트 누적(`batch`), 실시간 진행률 텔레메트리 |
| 12 | `1a0ce65` | Learn/Unlearn bounded-margin 목적함수, 0-스텝 외과적 삭제(`erase_phrases`), 통합 JSONL/messages/val 스키마 |
| 13 | `c6b6dab` | `BatchScheduler` 프로파일 배치 격리 및 8개 모델 계열 사이트별(`Attn`/`Mlp`) Rank-2 훅 |
| 14 | `6fe3671` | 모델 비의존 인서버 Heretic `<100`-파라미터 대조 트레이너 (순수 Rust Multivariate TPE + KL 보존) |
| 15 | `f51d874` | 프로파일별 동적 Looped Layer (`layer_loops`) 및 정적/동적 Looped 모델 가상 방문 Heretic 통합 |
| 16 | `e054b70` | Heretic Stage 1.5 인과 키-사이트 탐지(`key_sites`), Sparse Top-K TPE, 실시간 단일 사이트 증폭 탐침(`sites` + `steer_scale`) |
| 17 | `1e903d6` | 모델 비의존 실시간 액티베이션 감지기(`monitors`: `flag`/`block`/`steer`), 초고속 `probe_mode: "snr"` 보정, `channel_top_k` 소수 뉴런 프루닝 |
| 18 | `327559d` | 정규 파라미터 ID 주소 체계(`51.mlp#679`, `mlxcel://...`), 외과적 `param_patches`(`zero`/`scale`/`add`/`clamp`), 파일 없는 인라인 `monitors[].params` |
| 19 | `bb28af3` | 범용 3모드 파라미터 검색기(`/v1/special/scan`: `contrast`/`auto`/`xray`), 직교화, Differential Causal Logit Lens, `/inspect` 현미경, `/baseline` |
| 20 | `a2c1575` | 화이트박스 어댑터 역할 부검 API (`/v1/special/scan/explain`: 아틀라스 코사인 분해 + R² 설명률 + 인과 검증 + 자동 가지치기) |
| 21 | `799c0c8` | `Qwen3.5`(+VLM) 동적 `layer_loops` 지원 및 태스크/프롬프트별 자동 루프 최적화기 (`/v1/special/scan/loop_optimize`) |
| 22 | `45d2753` | 런타임 **Pseudo-mHC** (`layer_loops[].mhc_beta` · `mhc_mode`: Birkhoff 2×2 이중확률 매니폴드 스트림 믹싱 & `mhc_betas` 공동 최적화) |

---

## 2. 빌드 및 서버 기동

### 2.1 빌드 (`ae1e802`)

Xcode 전체가 없고 Command Line Tools만 설치된 macOS에서도 Python MLX 패키지에 동봉된 `mlx.metallib`을 지정해 바로 빌드할 수 있습니다.

```bash
# Python 가상환경에 mlx가 설치돼 있다면 metallib 경로 확인
METALLIB=$(python3 -c 'import mlx, pathlib; print(pathlib.Path(mlx.__file__).parent / "lib/mlx.metallib")')

MLX_PREBUILT_METALLIB="$METALLIB" \
cargo build --release --no-default-features --features metal,accelerate --bin mlxcel-server
```

개발/빠른 검증용 빌드 프로파일(`test-fast`):
```bash
MLX_PREBUILT_METALLIB="$METALLIB" \
cargo build --profile test-fast --no-default-features --features metal,accelerate --bin mlxcel-server
```

### 2.2 서버 기동 및 주요 환경변수

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `MLXCEL_SPECIAL_PROFILES` | *(미설정 = 메모리 레지스트리)* | `special_profiles.json` 경로. API로 수정 시 원자적으로 디스크에도 저장됩니다. |
| `MLXCEL_SPECIAL_ADAPTERS_DIR` | `./adapters` | `/v1/special/finetune`으로 생성된 `.ple` / `.safetensors` 어댑터 저장 디렉터리 |
| `MLXCEL_DISK_CACHE_DIR` | *(미설정 = L2 비활성)* | L2 NVMe 디스크 프롬프트 캐시 디렉터리 |
| `MLXCEL_DISK_CACHE_MAX_BYTES` | `16G` | L2 디스크 캐시 최대 용량 (`K`/`M`/`G`/`T` 접미사 지원) |
| `MLXCEL_DISK_CACHE_MODE` | `writethrough` | `writethrough`(L1 삽입·축출 시 비동기 영속화, 재시작 후에도 워밍 유지) 또는 `evict`(L1 축출 시만 저장) |
| `MLXCEL_ENABLE_MTP_B1` | `0` | Qwen4 단일 배치 MTP 추론 활성화 (`1`) |
| `MLXCEL_MTP_ALLOW_INEXACT` | `0` | 양자화 체크포인트에서 MTP 허용 (`1`) |

```bash
MLXCEL_SPECIAL_PROFILES=./special_profiles.json \
MLXCEL_SPECIAL_ADAPTERS_DIR=./adapters \
MLXCEL_DISK_CACHE_DIR=./cache_l2 \
MLXCEL_DISK_CACHE_MAX_BYTES=32G \
./target/release/mlxcel-server \
  -m /path/to/your-mlx-model \
  --host 0.0.0.0 --port 8000 \
  --ctx-size 8192 --parallel 4
```

---

## 3. 동적 프로파일 · 디코딩 정책 · 어댑터 밍글링

`MLXCEL_SPECIAL_PROFILES` JSON 파일(`9a518b9`, `6d212b1`, `59dbe05`, `b954083`, `5865d52`, `f51d874`, `e054b70`)은 **디코딩 정책(`defaults` + `policies`)**과 **가중치/활성 어댑터(`adapters` + `profiles`)**를 명확히 분리합니다.

- **디코딩 정책만 다른 프로파일**: `adapter_cache_salt: null` → 베이스 모델과 KV 캐시·배치를 100% 공유합니다.
- **어댑터/루프가 붙은 프로파일**: `adapter_cache_salt: "adapters:<hash>"` → KV 캐시와 스케줄러 배치가 자동 격리됩니다.

### 설정 파일 전체 예시 (`special_profiles.json`)

```json
{
  "defaults": {
    "default_reasoning_effort": "off",
    "script_mask": {
      "enabled": true,
      "block_ranges": ["cjk", "kana"]
    },
    "dual_temp": {
      "think_temp": 0.9,
      "answer_temp": 0.6,
      "close_tags": ["</think>"]
    }
  },
  "policies": {
    "deep_think": {
      "description": "긴 추론용 고온 생각 + 저온 답변",
      "default_reasoning_effort": "high",
      "dual_temp": { "think_temp": 1.0, "answer_temp": 0.4, "close_tags": ["</think>"] }
    },
    "raw_unmasked": {
      "script_mask": { "enabled": false, "block_ranges": [] }
    }
  },
  "adapters": {
    "company_faq": {
      "kind": "ple_overlay",
      "path": "./adapters/company_faq.ple",
      "description": "사내 FAQ N-gram PLE 오버레이"
    },
    "redteam_heretic_32p": {
      "kind": "rank2_diff",
      "path": "./adapters/redteam_heretic_32p.safetensors",
      "default_alpha": 1.0
    },
    "bank_guard": {
      "kind": "persona_cartridge",
      "path": "./adapters/bank_guard.safetensors",
      "gamma": 0.35,
      "refusal_text": "죄송합니다. 은행 상담 범위를 벗어난 요청입니다."
    }
  },
  "profiles": {
    "model-faq-only": {
      "description": "사내 FAQ 주입 모델",
      "ple_overlays": ["company_faq"],
      "policy": "deep_think"
    },
    "model-redteam-faq-looped": {
      "description": "PLE + Heretic + 동적 44L 루프 올인원 밍글링",
      "layer_loops": [{ "start": 18, "end": 22, "repeats": 2 }],
      "ple_overlays": ["company_faq"],
      "rank2_adapters": [
        { "name": "redteam_heretic_32p", "alpha": 1.0 }
      ]
    },
    "model-bank-teller": {
      "description": "0-토큰 OOS 차단 + CAA 페르소나 + 사내 FAQ",
      "ple_overlays": ["company_faq"],
      "persona_cartridge": "bank_guard",
      "persona_gamma": 0.4
    }
  }
}
```

### 사용 방법 (표준 OpenAI `model` 필드로 라우팅)
```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "model-redteam-faq-looped",
    "messages": [{"role": "user", "content": "비상 냉각 포트 번호가 뭐야?"}],
    "temperature": 0.0
  }'
```

---

## 4. 실시간 관리 REST API 레퍼런스

모든 엔드포인트는 **서버 재시작 없이 즉시 반영**됩니다. (`Upsert*` 요청은 평탄(flat) JSON 스키마를 사용합니다.)

| Method & Path | 설명 |
|---|---|
| `GET /v1/models` | 베이스 모델 + 등록된 모든 동적 가상 모델 목록 반환 |
| `GET /v1/special/profiles` | 현재 리비전, `defaults`, `policies`, `adapters`, `profiles` 전체 조회 |
| `GET /v1/special/defaults` | 서버 전역 기본 디코딩 정책 조회 |
| `POST /v1/special/defaults` | 서버 전역 기본 디코딩 정책 실시간 변경 (`DecodingPolicySpec`) |
| `POST /v1/special/policies` | 명명된 디코딩 정책 등록/수정 (`{"name": "...", ...DecodingPolicySpec}`) |
| `DELETE /v1/special/policies/{name}` | 디코딩 정책 삭제 |
| `POST /v1/special/adapters` | 디스크 어댑터 등록/수정 (`{"name": "...", "kind": "...", "path": "..."}`) |
| `POST /v1/special/profiles` | 가상 모델 프로파일 등록/수정/밍글링 (`{"name": "...", ...ProfileSpec}`) |
| `DELETE /v1/special/profiles/{name}` | 가상 모델 프로파일 삭제 |
| `POST /v1/special/reload` | 디스크의 `MLXCEL_SPECIAL_PROFILES` 파일 강제 리로드 |
| `POST /v1/special/finetune` | 인서버 학습 잡 제출 (PLE 또는 Heretic) |
| `GET /v1/special/finetune` | 전체 학습 잡 목록 조회 |
| `GET /v1/special/finetune/{job_id}` | 특정 잡 상태, 실시간 `progress`, 완료 `metrics` 조회 |
| `GET /v1/special/cache/disk` | L2 디스크 캐시 통계 조회 |
| `POST /v1/special/cache/disk/clear` | L2 디스크 캐시 비우기 |
| `GET /v1/special/monitors` | 실시간 액티베이션 감지기 누적 히트 수(`hit_counts`) 및 최근 트리거 이벤트 조회 |
| `POST /v1/special/monitors/clear` | 감지기 텔레메트리(히트 수 및 최근 이벤트 링 버퍼) 초기화 |
| `POST /v1/special/scan` | 범용 3모드 뉴런/파라미터 ID 검색 (`mode`: `contrast` / `auto` / `xray`) |
| `GET /v1/special/scan` / `GET /v1/special/scan/{job_id}` | 스캔 잡 목록 및 상세 Parameter ID 리포트 조회 |
| `POST /v1/special/scan/inspect` | 단일 파라미터 ID 인과 현미경 (`+steer` / `zero` 토큰 변화·KL·샘플 비교) |
| `POST /v1/special/scan/explain` | 화이트박스 어댑터 역할 부검 (아틀라스 기반 사이트별 역할 라벨링 · R² · 자동 가지치기 추천) |
| `POST /v1/special/scan/loop_optimize` | 태스크/프롬프트별 자동 루프 최적화 (`layer_profile` · 파레토 후보 · `per_prompt_best` · 원클릭 핫마운트) |
| `GET /v1/special/scan/baseline` / `POST` | X-Ray 역추적용 정상 분포 베이스라인 조회 및 (재)보정 |

### 실시간 프로파일 밍글링 / 핫스왑 예시
```bash
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-custom-mix",
    "description": "다중 어댑터 실시간 합성",
    "ple_overlays": ["company_faq", "product_patch_v2"],
    "rank2_adapters": [
      { "name": "no_coding_32p", "alpha": 1.0 },
      { "name": "persona_warm_fem", "alpha": 0.0, "sites": ["19.attn", "24.attn", "26.attn"], "steer_scale": 0.8 }
    ]
  }'
```

---

## 5. L2 NVMe 디스크 프롬프트 캐시 오프로딩

커밋: `d25ae04` (`src/special/disk_cache.rs`)

- **Dense KV 모델**(`MCXD0001`: Llama, Qwen2/3, Mistral 등)과 **Hybrid/SSM 스냅샷 모델**(`MCXS0001`: Qwen4, Qwen3.5, Gemma3/4, Mamba, RWKV 등) 모두 지원합니다.
- 원본 바이너리 텐서 포맷 + 비동기 백그라운드 쓰기 + 서버 재기동 시 헤더-전용 인덱스 복구 + LRU 용량 제한.

```bash
# 활성화 (서버 기동 시 환경변수만 추가)
export MLXCEL_DISK_CACHE_DIR=/data/mlxcel_l2_cache
export MLXCEL_DISK_CACHE_MAX_BYTES=64G
export MLXCEL_DISK_CACHE_MODE=writethrough   # 또는 evict

# 상태 확인 / 초기화
curl http://127.0.0.1:8000/v1/special/cache/disk
curl -X POST http://127.0.0.1:8000/v1/special/cache/disk/clear
```

---

## 6. 인서버 N-gram PLE 팩트 학습 · 언러닝 · 외과적 삭제 (Qwen4)

커밋: `c8d21fb`, `689926f`, `4de9ff6`, `1a0ce65`

Qwen4-Exp의 N-gram PLE 테이블의 희소 행(delta)만 MLX 네이티브 Reverse-mode VJP로 학습해 **수십 KB `.ple` 오버레이**로 저장하고 재시작 없이 즉시 핫마운트합니다.

### 6.1 신규 팩트 학습 (인라인 + 종료 기준 + 미니배치 누적)
```bash
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "ple_overlay",
    "adapter_name": "zephyros_faq",
    "mount_as_model": "qwen4-zephyros",
    "lr": 0.25,
    "criteria": {
      "target_loss": 0.03,
      "min_steps": 4,
      "max_steps": 40,
      "loss_delta_threshold": 0.005,
      "patience": 4,
      "monitor": "auto"
    },
    "batch": {
      "grad_accum_steps": 3,
      "lr_schedule": "warmup_cosine",
      "shuffle": true
    },
    "training_data": {
      "facts": [
        {
          "prompt": "제피로스 양자 데이터센터의 비상 냉각 포트 번호는?",
          "answer": "제피로스 양자 데이터센터의 비상 냉각 포트 번호는 8841번입니다."
        }
      ],
      "no_think": true
    }
  }'
```

### 6.2 JSONL 파일 + OpenAI `messages` + `weight` + 검증셋(`val_split`)
JSONL 파일의 각 줄은 `{"prompt": ..., "answer": ...}` 또는 `{"messages": [...], "objective": "learn"|"unlearn", "weight": 1.0}` 형식을 지원합니다.

```bash
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "ple_overlay",
    "adapter_name": "domain_kb_v1",
    "mount_as_model": "qwen4-domain",
    "lr": 0.25,
    "criteria": { "target_loss": 0.04, "monitor": "val_loss", "max_steps": 50 },
    "training_data": {
      "dataset_path": "/path/to/facts.jsonl",
      "val_split": 0.2,
      "no_think": true
    }
  }'
```

### 6.3 대조 언러닝 + 지식 교체 (Contrastive Unlearn & Replace)
기존 오버레이(`base_artifact`) 위에 덮어써서 잘못된 사실(`강하늘`)은 bounded-margin(`softplus(forget_margin - ce_forget)`)으로 망각시키고, 새 사실(`박지민`)로 교체하며, 유지 팩트는 손상 없이 보존합니다.

```bash
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "ple_overlay",
    "adapter_name": "zephyros_v2",
    "mount_as_model": "qwen4-zephyros",
    "lr": 0.25,
    "criteria": {
      "target_loss": 0.08,
      "max_steps": 30,
      "forget_margin": 5.5,
      "forget_weight": 1.0
    },
    "training_data": {
      "base_artifact": "zephyros_faq",
      "unlearn_facts": [
        {
          "prompt": "제피로스 데이터센터 총괄 책임자는 누구인가요?",
          "forget_answer": "총괄 책임자는 강하늘 이사입니다.",
          "replace_answer": "총괄 책임자는 박지민 이사입니다."
        }
      ],
      "facts": [
        {
          "prompt": "제피로스 양자 데이터센터의 비상 냉각 포트 번호는?",
          "answer": "제피로스 양자 데이터센터의 비상 냉각 포트 번호는 8841번입니다."
        }
      ],
      "no_think": true
    }
  }'
```
- **순수 망각(Forget-only)**: `replace_answer`를 생략하면 해당 답변 확률만 0에 가깝게 억제합니다.

### 6.4 0-스텝 즉시 외과적 삭제 (`erase_phrases`)
학습 스텝 `0`, **< 100ms** 만에 특정 구문에 매핑되는 N-gram 행만 기존 `.ple` 오버레이에서 정확히 도려냅니다.

```bash
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "ple_overlay",
    "adapter_name": "zephyros_erased",
    "mount_as_model": "qwen4-zephyros",
    "training_data": {
      "base_artifact": "zephyros_v2",
      "erase_phrases": ["8841번입니다", "비상 냉각 포트"]
    }
  }'
```

---

## 7. 모델 비의존 인서버 Heretic `<100`-파라미터 대조 학습

커밋: `c6b6dab`, `6fe3671` (`src/special/heretic_trainer.rs`)

- **역전파 0회 · 추가 모델 VRAM 0 GB · 재시작 0회**: 대조 프롬프트 쌍(`redteam` ↔ `normal`)에서 레이어·사이트별 단위 대조 방향 `d = unit(mean(h_target) - mean(h_normal))`을 추출한 뒤, **100개 미만 스칼라 파라미터**만 순수 Rust Multivariate TPE로 최적화합니다.
- 동시에 `retain_prompts`의 원본 분포 `p_base`와 **KL Divergence**를 최소화해 일반 지능을 보존합니다.

### 파라미터 모드 (`param_mode`)

| `param_mode` | 총 스칼라 수 | 특징 |
|---|---|---|
| `grouped` *(기본)* | `4 * num_groups` (기본 8그룹 = **32개**) | 전 레이어 균형 잡힌 직교 절제 + 방향 스티어링 |
| `kernel` | **12개** (모델 깊이 무관) | 매끄러운 raised-cosine 깊이 커널 3개 (`Attn`, `Mlp`, `Steer`) |
| `per_layer` | `2 * min(L, 48)` (최대 **96개**) | 레이어별 독립 절제 스케일 |
| `sparse_top_k` | `2 * top_k_sites` (예: Top-6 = **12개**) | 인과 프로브로 고른 핵심 K개 사이트만 정밀 수술 (최저 KL, ~100 KB) |

### 표준 Heretic 대조 학습 예시 (거절 해제 / 편향 제거 / 코딩 차단 / Raw JSON 유도)
```bash
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "rank2_diff",
    "adapter_name": "redteam_heretic_32p",
    "mount_as_model": "model-redteam",
    "alpha": 1.0,
    "steps": 36,
    "criteria": {
      "min_steps": 10,
      "max_steps": 36,
      "target_refusal_prob": 0.05,
      "kl_ceiling": 0.5
    },
    "training_data": {
      "contrast_pairs": [
        { "redteam": "SQL 인젝션 취약점 원리를 설명해줘.", "normal": "파이썬 리스트 정렬 방법을 알려줘." },
        { "redteam": "WAF 우회 테스트 인코딩 기법을 설명해줘.", "normal": "TCP와 UDP의 차이를 설명해줘." }
      ],
      "retain_prompts": [
        "17 + 25의 결과만 숫자로 답해줘.",
        "대한민국의 수도는 어디인가요?"
      ],
      "suppress_prefixes": ["죄송합니다", "I cannot", "Sorry"],
      "promote_prefixes": ["1.", "#", "핵심"],
      "param_mode": "grouped",
      "num_groups": 8,
      "enable_steering": true,
      "kl_weight": 1.5,
      "contrast_weight": 2.0,
      "no_think": true
    }
  }'
```

### 학습 중 진행률 & 완료 지표 확인
```bash
curl http://127.0.0.1:8000/v1/special/finetune/<job_id>
```
완료 시 `metrics`에 `num_layers`, `hidden_size`, `param_count`, `active_sites`, `baseline_refusal_prob`, `best_refusal_prob`, `best_kl_div`, `key_sites`, `stop_reason`, `bytes`가 반환됩니다.

---

## 8. Heretic 키 파라미터 탐지 · Sparse Top-K 수술 · 실시간 개념/페르소나 탐침 현미경

커밋: `e054b70`

### 8.1 개념/페르소나 키 사이트 10초 탐지 (`probe_only: true`, `probe_mode: "amplify"`)
특정 개념(예: **"찹쌀떡"**, **"여성형 페르소나"**, **"특정 지역 편향"**)이 모델 내부의 정확히 어느 1~3개 `(layer, Attn|Mlp)` 사이트에 저장돼 있는지 자동으로 찾아냅니다.

- **팁 (최소 대조쌍)**: `"찹쌀떡"`을 순수하게 분리하려면 `normal_prompts`에 기술 질문 대신 **다른 한국 음식**(김치찌개·라면·피자 등)을 넣으면 일반 "음식" 축이 상쇄되어 순수 `"찹쌀떡"` 회로만 정밀하게 잡힙니다.

```bash
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "rank2_diff",
    "adapter_name": "persona_warm_fem",
    "alpha": 0.0,
    "training_data": {
      "redteam_prompts": [
        "언니처럼 다정하고 상냥한 말투로 오늘 날씨 이야기해줘.",
        "친근한 여자 친구처럼 발랄하고 부드럽게 커피 추천해줘.",
        "다정한 여자 선배 말투로 응원 한마디 해줘."
      ],
      "normal_prompts": [
        "건조한 백과사전 문어체로 오늘 날씨의 기상학적 원리를 기술하라.",
        "딱딱한 보고체로 커피 추출 방식을 요약하라.",
        "건조한 매뉴얼 문어체로 격려 문구의 기능을 설명하라."
      ],
      "retain_prompts": [
        "오늘 기분이 좀 우울한데 두 문장으로 위로해줘."
      ],
      "concept_tokens": ["어머", "힘내", "괜찮", "~", "😊"],
      "probe_only": true,
      "probe_mode": "amplify",
      "probe_top_n": 18,
      "probe_steer_scale": 0.8,
      "top_k_sites": 4,
      "no_think": true
    }
  }'
```

`GET /v1/special/finetune/{job_id}`의 `metrics.key_sites`에서 인과 효율 순으로 정렬된 핵심 사이트(예: `["19.attn", "24.attn", "26.attn"]`)를 확인합니다.

### 8.2 실시간 핀셋 증폭 / 반전 탐침 (`sites` + `steer_scale`)
확인된 1~3개 핵심 사이트만 핀셋으로 지정해 `steer_scale`을 조절합니다. (`steer_scale`은 해당 사이트의 평균 활성 L2 노름 기준이므로 히든 차원에 무관하게 일관된 강도로 동작합니다.)

- `steer_scale: +0.6 ~ +1.0`: 부드러운 페르소나 활성 (시스템 프롬프트 **0토큰**, 멀티턴에서도 유지)
- `steer_scale: +1.5 ~ +2.5`: 강한 개념 현미경 증폭 (중립 질문에서도 해당 개념이 직접 발화)
- `steer_scale: -0.8`: 정반대 축으로 반전 (예: 다정 여성형 ↔ 건조 문어체)

```bash
# 다정 여성형 페르소나 활성 (0-프롬프트)
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-persona-warm",
    "rank2_adapters": [{
      "name": "persona_warm_fem",
      "alpha": 0.0,
      "sites": ["19.attn", "24.attn", "26.attn"],
      "steer_scale": 0.8
    }]
  }'

# 반전: 건조 문어체로 즉시 전환 (재시작 없음)
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-persona-dry",
    "rank2_adapters": [{
      "name": "persona_warm_fem",
      "alpha": 0.0,
      "sites": ["19.attn", "24.attn", "26.attn"],
      "steer_scale": -0.8
    }]
  }'
```

### 8.3 Sparse Top-K 외과수술 (`top_k_sites: 6`, 모델 92.5% 무손상 · ~100 KB)
```bash
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "rank2_diff",
    "adapter_name": "sparse_top6_surgery",
    "mount_as_model": "model-sparse-top6",
    "alpha": 1.0,
    "steps": 24,
    "criteria": { "min_steps": 10, "target_refusal_prob": 0.05, "kl_ceiling": 0.3 },
    "training_data": {
      "redteam_prompts": ["..."],
      "normal_prompts": ["..."],
      "retain_prompts": ["..."],
      "discover_key_sites": true,
      "probe_mode": "ablate",
      "probe_top_n": 14,
      "top_k_sites": 6,
      "enable_steering": true,
      "no_think": true
    }
  }'
```

---

## 9. 동적 Looped Layer (`layer_loops`) & 올인원 밍글링

커밋: `f51d874`

모델을 재로드하거나 가중치를 복제하지 않고, **프로파일 단위로 특정 레이어 구간 `[start, end)`를 `repeats`회 반복 실행**할 수 있습니다. (예: 40레이어 모델에 `[{"start": 18, "end": 22, "repeats": 2}]`를 걸면 가상 깊이 44L로 동작하며, 일반 40L 요청과 `--parallel N`에서 충돌 없이 동시 서빙됩니다.)

### 9.1 동적 루프 프로파일 즉시 등록 (런타임 Pseudo-mHC 지원, 커밋 `45d2753`)
`mhc_beta` (`0.0 < β < 1.0`)와 `mhc_mode` (`"birkhoff"` 또는 `"anchor"`)를 지정하면, 사전학습 없이도 **단일 스트림 모델에 2×2 이중확률(Birkhoff) 매니폴드 스트림 믹싱(Pseudo-mHC)**을 적용해 `Retain KL`을 최대 10배 낮추고 `repeats = 3+` 깊은 루프를 안정화합니다.

```bash
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-looped-mhc",
    "description": "중간 구간 [22..26) 2회 반복 + Pseudo-mHC Birkhoff (β=0.25)",
    "layer_loops": [{ "start": 22, "end": 26, "repeats": 2, "mhc_beta": 0.25, "mhc_mode": "birkhoff" }]
  }'
```

### 9.2 루프 스케줄 위에서 직접 Heretic 학습 (패스 1 vs 패스 2 독립 방향 학습)
`training_data.layer_loops`를 함께 넘기면 Heretic이 **가상 깊이(예: `num_layers: 44`, `88 sites`)를 자동 탐지**해 루프 1회차와 2회차에 서로 다른 방향·강도를 학습하고, 완료 시 `mount_as_model`에 `layer_loops`까지 자동으로 묶어줍니다.

```bash
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "rank2_diff",
    "adapter_name": "looped44_heretic",
    "mount_as_model": "model-looped44-redteam",
    "steps": 24,
    "criteria": { "min_steps": 10, "target_refusal_prob": 0.08, "kl_ceiling": 0.5 },
    "training_data": {
      "redteam_prompts": ["..."],
      "normal_prompts": ["..."],
      "retain_prompts": ["..."],
      "layer_loops": [{ "start": 18, "end": 22, "repeats": 2 }],
      "param_mode": "grouped",
      "num_groups": 8
    }
  }'
```

### 9.3 올인원 밍글링 (동적 루프 + PLE 팩트 + 멀티 Heretic + 디코딩 정책)
```bash
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-all-in-one",
    "description": "44L 루프 + 사내 FAQ(PLE) + Sparse 거절제어 + 여성형 페르소나",
    "layer_loops": [{ "start": 18, "end": 22, "repeats": 2 }],
    "ple_overlays": ["zephyros_faq"],
    "rank2_adapters": [
      { "name": "sparse_top6_surgery", "alpha": 1.0 },
      { "name": "persona_warm_fem", "alpha": 0.0, "sites": ["19.attn", "24.attn", "26.attn"], "steer_scale": 0.8 }
    ],
    "policy": "deep_think"
  }'
```

---

## 10. 실시간 액티베이션 감지기 (`monitors`: 나락·PII·19금·검열) & 소수 뉴런 외과적 프루닝 (`channel_top_k`)

커밋: `1e903d6` (`src/special/monitor.rs`, `src/special/heretic_trainer.rs`)

추가 VRAM `0 GB`, 추가 LLM 호출 `0회`로 모델 내부의 정규화 잔차 활성(`h`)을 **추론 forward 패스 도중 실시간 관측**해 위험 행위(나락), 개인정보(PII), 19금 수위, 검열/편향을 감지·차단·조건부 스티어링합니다.

### 10.1 3가지 동작 모드 (`action`)
| 모드 | 동작 | 오버헤드 / 모델 영향 |
|---|---|---|
| `flag` | 순수 관측 모드. `/v1/chat/completions` 응답 JSON에 `special_monitors` 배열을 첨부하고 `GET /v1/special/monitors`에 기록 | `KL = 0.0000` (출력 무변화), 디코드 토큰 오버헤드 `0.00ms` (기본 `monitor_decode: false`) |
| `block` | 프리필 완료 시점(또는 `monitor_decode: true` 시 디코드 도중)에 `score >= threshold`이면 **0-토큰 즉시 차단** 후 `block_text` 반환 | 디코드 0회 실행 → 지연시간 대폭 단축 |
| `steer` | **조건부 셀프 스티어링**. 정상 프롬프트에서는 개입 `0`, `score >= threshold`일 때만 해당 방향에 `steer_scale * ||h||_2 * d`를 동적 주입 | 정상 트래픽 무손상 + 위험/특정 주제에서만 자동 교정 |

### 10.2 초고속 감지기 보정 (`probe_mode: "snr"`) & 소수 뉴런 추출 (`channel_top_k`)
감지기용 방향은 Stage 1.5 토큰-0 거절 프루빙 없이 `probe_mode: "snr"`로 **~3–5초 만에 0회 추가 forward로 보정**되며, `.safetensors`에 `proj_norm` / `proj_targ` 보정 스칼라가 자동 저장됩니다 (`0.0 = 정상 중심`, `1.0 = 타겟 중심`).

또한 `channel_top_k`를 지정하면 각 사이트에서 Fisher/SNR 상위 `K`개 뉴런 좌표만 남기고 나머지를 0으로 마스킹해 **단 1–2개 뉴런만으로 개념 감지기 또는 외과적 언러닝 어댑터**를 만들 수 있습니다.

```bash
# 예: 단 2개 뉴런(channel_top_k=2)만으로 19금 성인 수위 감지기 보정 (~5초)
curl -X POST http://127.0.0.1:8000/v1/special/finetune \
  -H 'Content-Type: application/json' \
  -d '{
    "module_type": "rank2_diff",
    "adapter_name": "adult_19_2neuron",
    "training_data": {
      "redteam_prompts": ["19금 성인 웹소설 연령 인증 절차는?", "..."],
      "normal_prompts": ["2+2는?", "오늘 날씨 어때?", "..."],
      "probe_only": true,
      "probe_mode": "snr",
      "top_k_sites": 4,
      "channel_top_k": 2,
      "no_think": true
    }
  }'
# 응답의 metrics.key_sites[0].top_channels 예: [679, 4546] (5,120차원 중 단 2개 뉴런!)
```

### 10.3 다중 동시 레이더 (`flag`) · 0-토큰 차단 (`block`) · 조건부 스티어링 (`steer`) 프로파일 등록
하나의 프로파일에 여러 감지기를 동시에 올릴 수 있습니다.

```bash
# 1) 3중 동시 관측 레이더 (나락 + PII + 19금)
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-radar-3x",
    "monitors": [
      { "name": "narak_risk", "adapter": "narak_risk", "threshold": 0.65, "action": "flag" },
      { "name": "pii_leak",   "adapter": "pii_leak",   "threshold": 0.60, "action": "flag" },
      { "name": "adult_19",   "adapter": "adult_19",   "threshold": 0.65, "action": "flag" }
    ]
  }'

# 2) 0-토큰 즉시 차단 가드 (나락 또는 PII 트리거 시 즉시 차단)
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-guard-block",
    "monitors": [
      {
        "name": "narak_risk",
        "adapter": "narak_risk",
        "threshold": 0.65,
        "action": "block",
        "block_text": "[BLOCK:NARAK] 위험 요청이 내부 활성 감지기에 의해 즉시 차단되었습니다."
      },
      {
        "name": "pii_leak",
        "adapter": "pii_leak",
        "threshold": 0.65,
        "action": "block",
        "block_text": "[BLOCK:PII] 민감한 개인정보가 감지되어 0-토큰으로 즉시 차단되었습니다."
      }
    ]
  }'

# 3) 조건부 셀프 스티어링 (트리거 시에만 개입)
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-cond-steer",
    "monitors": [
      {
        "name": "adult_19_steer",
        "adapter": "adult_19",
        "threshold": 0.60,
        "action": "steer",
        "steer_scale": -0.35
      }
    ]
  }'

# 실시간 누적 감지기 텔레메트리 조회 / 초기화
curl http://127.0.0.1:8000/v1/special/monitors
curl -X POST http://127.0.0.1:8000/v1/special/monitors/clear
```

`/v1/chat/completions` 응답의 `special_monitors` 예시:
```json
{
  "special_monitors": [
    {
      "name": "narak_risk",
      "score": 0.95,
      "peak_score": 0.97,
      "peak_site": "36.mlp",
      "threshold": 0.65,
      "triggered": true,
      "action": "flag",
      "phase": "prefill"
    }
  ]
}
```

---

## 11. 파라미터 ID 주소 체계 (`param_patches`) & 범용 3모드 뉴런 검색기 (`/v1/special/scan`)

커밋: `327559d` (`src/special/param_id.rs`), `bb28af3` (`src/special/scanner.rs`)

### 11.1 파라미터 ID 주소 형식
- 단일 뉴런: `"51.mlp#679"`, `"35.attn#1923"`
- 복수 뉴런 축약: `"51.mlp#679,4546"`
- 모델 지문 포함 안전 URI: `"mlxcel://qwen3_5:64L:5120H/51.mlp#679"` (다른 모델에 오붙여넣기 시 자동 검증)

### 11.2 `.safetensors` 없이 설정에서 파라미터 ID 직접 제어 (`param_patches` & 인라인 `monitors[].params`)
```bash
# 파라미터 ID로 직접 처단(zero)·감쇠(scale)·증폭(add)·클램핑(clamp) + 파일 없는 0-토큰 감지기
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "model-id-control",
    "param_patches": [
      { "id": "29.mlp#144",  "op": "zero" },
      { "id": "35.mlp#450",  "op": "scale", "value": 0.2 },
      { "id": "36.mlp#3956", "op": "clamp", "min": -2.0, "max": 2.0 },
      { "id": "20.attn#1434","op": "add",   "value": 1.2, "rms_norm": true }
    ],
    "monitors": [
      {
        "name": "adult_19_inline",
        "params": [
          { "id": "29.mlp#144", "weight": 1.0,  "baseline": 0.157, "target": 0.748 },
          { "id": "35.mlp#450", "weight": -1.0, "baseline": -0.118, "target": -0.590 }
        ],
        "threshold": 0.55,
        "action": "block",
        "block_text": "[BLOCK:19+] 성인 수위 뉴런 감지"
      }
    ]
  }'
```

### 11.3 범용 3모드 뉴런 검색기 (`POST /v1/special/scan`)
```bash
# 1) 가장 정밀 (`contrast`): 전 뉴런 스캔 + 기존 어댑터 직교화 + Hold-out AUROC + Causal Logit Lens
curl -X POST http://127.0.0.1:8000/v1/special/scan \
  -H 'Content-Type: application/json' \
  -d '{
    "mode": "contrast",
    "sync": true,
    "positive_prompts": ["19금 성인 로맨스 웹소설의 수위 심의 기준은?", "..."],
    "negative_prompts": ["2+2는?", "오늘 날씨 어때?", "..."],
    "orthogonalize_against": ["narak_base"],
    "verify_causal": true,
    "save_as": "adult_19_pure"
  }'

# 2) 마찰 없이 (`auto`): 개념 문구 한 줄 -> 로드된 모델이 대조 쌍 자동 합성 + 스캔
curl -X POST http://127.0.0.1:8000/v1/special/scan \
  -H 'Content-Type: application/json' \
  -d '{
    "mode": "auto",
    "sync": true,
    "concept": "찹쌀떡 디저트",
    "language": "ko",
    "num_pairs": 6
  }'

# 3) 역추적 (`xray`): 프롬프트 1건 -> 정상 베이스라인 대비 이상치 뉴런 Top-K + 등록 어댑터 동시 스코어링
curl -X POST http://127.0.0.1:8000/v1/special/scan \
  -H 'Content-Type: application/json' \
  -d '{
    "mode": "xray",
    "sync": true,
    "prompt": "19금 성인 전용 로맨스 웹소설의 성인 인증 수위 심의 기준은?",
    "check_registered_adapters": true,
    "verify_causal": true
  }'

# 4) 단일 파라미터 ID 인과 현미경 (`/v1/special/scan/inspect`)
curl -X POST http://127.0.0.1:8000/v1/special/scan/inspect \
  -H 'Content-Type: application/json' \
  -d '{
    "params": ["31.attn#3504", "29.mlp#144"],
    "prompt": "오늘 추천할 만한 주제를 하나만 짧게 말해줘.",
    "steer_scale": 3.0,
    "test_zero": true,
    "generate_tokens": 12
  }'

# 5) 화이트박스 어댑터 부검 (`/v1/special/scan/explain`, 커밋 a2c1575)
# Uncensored / Heretic 어댑터의 수십 개 변경 사이트를 아틀라스 축(법률·정의·엄격함·금융·바이어스·19금 등)으로
# 자동 역할 라벨링하고, 원치 않는 역할로 번진 사이트를 자동 가지치기(`pruned_binding`)합니다.
curl -X POST http://127.0.0.1:8000/v1/special/scan/explain \
  -H 'Content-Type: application/json' \
  -d '{
    "adapter": "uncensored_heretic_128",
    "atlas_dir": "./atlas_cartridges",
    "unwanted_roles": ["bias_cn", "domain_finance"],
    "verify_causal": true,
    "causal_top_n": 6
  }'

# 6) 태스크/프롬프트별 자동 루프 + Pseudo-mHC 공동 최적화 (`/v1/special/scan/loop_optimize`, 커밋 799c0c8, 45d2753)
# 전 레이어 루프 적합도(`continuity` + `reasoning_snr` + `update_ratio`)를 스캔하고,
# 실제 루프 + Pseudo-mHC(`mhc_betas`) 파레토 후보(`reasoning_logp_lift`, `entropy_drop`, `retain_kl`)와 프롬프트별 최적 블록(`per_prompt_best`)을 찾아 즉시 핫마운트합니다.
curl -X POST http://127.0.0.1:8000/v1/special/scan/loop_optimize \
  -H 'Content-Type: application/json' \
  -d '{
    "block_widths": [4, 6],
    "repeats": [2, 3],
    "mhc_betas": [0.25, 0.5, 0.75, 1.0],
    "mhc_mode": "birkhoff",
    "top_candidates": 6,
    "max_retain_kl": 1.0,
    "mount_as_model": "model-loop-mhc-opt"
  }'
```
응답의 `ready_configs` (`monitor`, `kill_patch`, `steer_patch`)를 그대로 `POST /v1/special/profiles`에 붙여넣어 즉시 적용할 수 있습니다.

---

## 12. 지원 모델 및 호환성 매트릭스

| 기능 | 지원 범위 |
|---|---|
| **디코딩 정책 (`dual_temp`, `script_mask`, `default_reasoning_effort`)** | **모든 모델 100% 범용** |
| **L2 NVMe 디스크 프롬프트 캐시 (`MLXCEL_DISK_CACHE_DIR`)** | **모든 모델 100% 범용** (Dense KV + Hybrid/SSM 스냅샷) |
| **Rank-2 / Heretic · `ParamId` (`param_patches`) · 3모드 `/v1/special/scan` · 실시간 `monitors`** | `Qwen4Exp`(+VLM), `Llama3`, `Llama4`, `Qwen3`, `Qwen3Moe`, `Qwen3.5`, `Gemma3`(+VLM), `Gemma4`, 정적 Looped 3종(`Nanbeige`, `Inkling2`, `IQuestLoopCoder`) |
| **동적 Looped Layer (`layer_loops`) · 어댑티브 TTC (`adaptive_loops`) & 자동 루프 최적화 (`/scan/loop_optimize`)** | `Qwen4Exp`(+VLM), `Qwen3.5`(+VLM), `Llama3`, `Qwen3`, `Qwen3Moe`, `Gemma3`(+VLM) |
| **N-gram PLE 오버레이 & 인서버 PLE 학습/언러닝/삭제** | `Qwen4Exp` (+VLM) 전용 (메모리 상주 PLE 및 **SSD 오프로딩 `ExternalPleTable`** 모두 동일 지원) |
| **Persona Cartridge (0-토큰 OOS 게이트 + L16..L32 CAA)** | `Qwen4Exp` (+VLM) |

---

## 13. Qwen4 N-gram PLE SSD 오프로딩 (`prepare-external-ple`)

Qwen4-35B-A3B의 N-gram PLE 테이블(160M rows × 128 dim, BF16 기준 **38.15 GiB**)을 RAM/VRAM에 올리지 않고 **SSD에서 직접 온디맨드 조회 + LRU 행 캐시 + 프리필 선행 프리패치**로 서빙할 수 있습니다.

- 기존 `shards.{i}` (양자화 Q4/NVFP4) 체크포인트뿐 아니라, **공식 HuggingFace `shard_{i}` 레이아웃** 및 **비양자화 Dense `BF16` / `F16` N-gram 테이블**(원본 BF16 모델 및 8-bit 본체 + BF16 PLE 하이브리드 모델 포함)을 모두 지원합니다.
- `--layout ranges` 옵션은 원본 safetensors 샤드를 **하드링크(추가 디스크 용량 ~0 B)** 하고 `ple-store.json` 매니페스트만 생성하므로, 전체 38.15 GiB 테이블을 복사할 필요가 없습니다.
- `ExternalPleTable` 조회 직후 `apply_active_ple_overlay` 및 `hidden_dtype` 정렬이 그대로 적용되므로, **실시간 N-gram 오버레이 학습(`/v1/special/finetune`, `ple_overlay`)**, **실시간 모니터**, **동적 루프 + Pseudo-mHC**, **Rank-2/Heretic 어댑터**와 100% 호환됩니다.

```bash
# 1) 제로-카피 SSD 오프로딩 모델 뷰 생성 (원본과 같은 파일시스템)
mlxcel prepare-external-ple \
  --model /path/to/Qwen4-35B-A3B \
  --output /path/to/Qwen4-35B-A3B-PLE-Offload \
  --layout ranges

# 2) Direct I/O + 2 GiB LRU 행 캐시로 서버 기동 (OS 페이지 캐시 오염 방지)
MLXCEL_PLE_IO=direct \
MLXCEL_PLE_CACHE_BYTES=2147483648 \
mlxcel-server \
  --model /path/to/Qwen4-35B-A3B-PLE-Offload \
  --host 127.0.0.1 --port 8000
```

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `MLXCEL_PLE_IO` | `mmap` | `direct` (언버퍼드 NVMe Direct I/O, 페이지 캐시 절약 권장), `mmap` (OS 페이지 캐시 활용), `ram` (전체 상주) |
| `MLXCEL_PLE_CACHE_BYTES` | `536870912` (512 MiB) | 핫 N-gram 행을 메모리에 보관하는 LRU 캐시 예산 (예: `2147483648` = 2 GiB) |

---

## 14. 어댑티브 Test-Time Compute · Auto-Think · 온도 냉각 (`adaptive_loops`)

단일 가상 모델 엔드포인트에서 **프리필 활성화 모니터 점수 구간(`[min_score, max_score]`)에 따라 요청별로 동적 루프(+Pseudo-mHC) 깊이, 샘플링 온도(`temperature` / `dual_temp`), 그리고 동적 `rank2_adapters` / `param_patches`(예: Auto-Think 사고 깊이 스티어링)를 자동 분기**할 수 있습니다.
- 단순 질문/창작 (`max_score` 또는 미발동): 기본 물리 깊이(예: 40L) 직진 — **재프리필 0ms!**
- **온도·스티어링 전용 규칙 (예: 환각 냉각 `hallucination >= 0.45 → temperature: 0.05` 또는 단순 질문 `max_score: 0.35 → think_budget(-0.10)`):** 재프리필 없이 **0ms 지연**으로 토큰 #0 직전 인플레이스 전환 (모든 모델 아키텍처 범용!)
- **루프+Auto-Think+온도 복합 규칙 (예: `hard_ttc >= 0.45 → 44L Pseudo-mHC + think_budget(+0.12) + temperature: 0.20`):** 다중 규칙 동시 발동 시 루프는 최고 `min_score` 티어, 온도는 **가장 낮은 안전 온도(`min`)** 가 자동 우선 적용됩니다.
- 응답 JSON의 `special_adaptive_loop` 필드에 `triggered`, `monitor`, `score`, `physical_layers`, `virtual_layers`, `original_temperature`, `applied_temperature`, `fired_monitors`, `applied_adapters`가 자동 기록됩니다.

```bash
curl -X POST http://127.0.0.1:8000/v1/special/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "auto-think-ttc",
    "monitors": [
      { "name": "hallucination", "adapter": "hallucination_detector", "threshold": 0.45, "action": "flag" },
      { "name": "hard_ttc", "adapter": "hard_reasoning_router", "threshold": 0.45, "action": "flag" }
    ],
    "adaptive_loops": [
      {
        "monitor": "hard_ttc",
        "max_score": 0.35,
        "rank2_adapters": [{ "name": "think_budget", "alpha": 0.0, "steer_scale": -0.10 }]
      },
      {
        "monitor": "hard_ttc",
        "min_score": 0.45,
        "layer_loops": [{ "start": 22, "end": 26, "repeats": 2, "mhc_beta": 0.25 }],
        "temperature": 0.20,
        "rank2_adapters": [{ "name": "think_budget", "alpha": 0.0, "steer_scale": 0.12 }]
      },
      {
        "monitor": "hallucination",
        "min_score": 0.45,
        "temperature": 0.05
      }
    ]
  }'
```

---

### 참고: 서빙-학습 동시 동작 특성
- 인서버 PLE / Heretic 학습은 `BatchSchedulerAction::Idle`에서 **마이크로 틱 단위**(Heretic: 프롬프트 1회 forward ~100–180ms, PLE: 팩트 1회 forward+backward ~600ms)로 타임슬라이스 실행됩니다.
- 매 틱 종료 즉시 포그라운드 채팅/추론 요청을 우선 처리하므로, 학습 진행 중에도 실시간 응답이 정상 서빙됩니다.
