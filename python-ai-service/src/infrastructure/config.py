"""Markazlashgan konfiguratsiya (environment variable orqali boshqariladi)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default).strip()


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- Server ---
    # HTTP (FastAPI) — hujjatlar, debug va qo'lda tekshirish uchun.
    host: str = field(default_factory=lambda: _env_str("AI_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("AI_PORT", 8000))
    # gRPC — Golang backend aynan shu orqali ulanadi.
    grpc_host: str = field(default_factory=lambda: _env_str("GRPC_HOST", "0.0.0.0"))
    grpc_port: int = field(default_factory=lambda: _env_int("GRPC_PORT", 50051))
    grpc_enabled: bool = field(default_factory=lambda: _env_bool("GRPC_ENABLED", True))
    # gRPC TLS (ixtiyoriy). Sertifikat + kalit berilsa server TLS bilan
    # tinglaydi; CA ham berilsa mijozdan sertifikat TALAB qilinadi (mTLS) —
    # ya'ni faqat face-backend ulana oladi. Bo'sh bo'lsa: avvalgidek ochiq
    # port, faqat ichki docker tarmog'ida xavfsiz.
    grpc_tls_cert_file: str = field(default_factory=lambda: _env_str("GRPC_TLS_CERT_FILE", ""))
    grpc_tls_key_file: str = field(default_factory=lambda: _env_str("GRPC_TLS_KEY_FILE", ""))
    grpc_tls_client_ca_file: str = field(default_factory=lambda: _env_str("GRPC_TLS_CLIENT_CA_FILE", ""))
    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO").upper())

    # --- Qurilma (GPU/CPU avto-moslashuv) ---
    # "auto" -> CUDA bo'lsa GPU, aks holda CPU.
    device: str = field(default_factory=lambda: _env_str("DEVICE", "auto").lower())
    gpu_id: int = field(default_factory=lambda: _env_int("GPU_ID", 0))

    # --- InsightFace ---
    insightface_model: str = field(default_factory=lambda: _env_str("INSIGHTFACE_MODEL", "buffalo_l"))
    insightface_root: str = field(default_factory=lambda: _env_str("INSIGHTFACE_ROOT", "/root/.insightface"))
    det_size: int = field(default_factory=lambda: _env_int("DET_SIZE", 640))
    # Adaptiv detektsiya: avval shu o'lchamda (0 — o'chiq). Natija faqat
    # BITTA yuz bo'lsa va u kadr qisqa tomonining DET_FAST_MIN_FACE_RATIO
    # ulushidan katta bo'lsa qabul qilinadi, aks holda DET_SIZE da qayta.
    # Batafsil: insightface_adapter.InsightFaceDetector._boxes.
    det_size_fast: int = field(default_factory=lambda: _env_int("DET_SIZE_FAST", 320))
    det_fast_min_face_ratio: float = field(
        default_factory=lambda: _env_float("DET_FAST_MIN_FACE_RATIO", 0.30))
    # Oqimda (va passiv anti-spoofda) bir nechta yuz bo'lsa, eng kattasi
    # keyingisidan shuncha baravar katta (maydon bo'yicha) bo'lgandagina olinadi.
    # 1.0 (standart) — doim kameraga eng yaqin yuz olinadi, kadrda nechta odam
    # bo'lishidan qat'i nazar. 0 — bir nechta yuz doim rad etiladi.
    stream_dominant_face_ratio: float = field(
        default_factory=lambda: _env_float("STREAM_DOMINANT_FACE_RATIO", 1.0)
    )

    # ONNX Runtime oqimlari soni (bitta inference uchun).
    #
    # 0 = avtomatik: yadrolar / parallel inference soni.
    #
    # Standart ORT qiymati — BARCHA yadro. Bir vaqtda bir nechta inference
    # ketayotganda bu ortiqcha bandlik (oversubscription) beradi: 4 ta
    # inference × 32 oqim = 128 oqim 32 ta apparat oqimida. Ular bir-birini
    # siqib chiqaradi, kesh buziladi, va o'tkazuvchanlik TUSHADI.
    #
    # Shu mashinada o'lchandi (w600k_r50, 4 parallel, i9-14900KF):
    #   intra=0 (standart)  p50=229 ms  p99=322 ms   16.6/s
    #   intra=8 (sozlangan) p50= 91 ms  p99=112 ms   39.8/s   <- 2.4x
    #   intra=16            p50=225 ms  p99=499 ms   16.3/s
    ort_intra_op_threads: int = field(
        default_factory=lambda: _env_int("ORT_INTRA_OP_THREADS", 0))
    # Qolgan ORT sessiya sozlamalari (faqat CPU). inter_op 1 — CNN'da
    # tugunlar parallelligi deyarli foyda bermaydi. Graf: disable|basic|extended|all.
    ort_inter_op_threads: int = field(
        default_factory=lambda: _env_int("ORT_INTER_OP_THREADS", 1))
    ort_graph_opt_level: str = field(
        default_factory=lambda: _env_str("ORT_GRAPH_OPT_LEVEL", "all").lower())
    # true — bo'sh ORT oqimlari kutishda AYLANADI (busy-wait). Standart false:
    # det va rec sessiyalarining 8 tadan oqimi + torch bir-birining yadrosini
    # band qilardi. Shu mashinada (i9-14900KF, scripts/bench_pipeline.py)
    # kiosk kadri verify p50 ~149 -> ~63 ms, p95 ~447 -> ~88 ms.
    ort_allow_spinning: bool = field(
        default_factory=lambda: _env_bool("ORT_ALLOW_SPINNING", False))
    # VERIFY oqimida liveness va embedding PARALLEL hisoblanadi (bir-biriga
    # bog'liq emas). Soxta kadrda vektor baribir qaytarilmaydi.
    pipeline_parallel: bool = field(
        default_factory=lambda: _env_bool("PIPELINE_PARALLEL", True))
    det_score_threshold: float = field(default_factory=lambda: _env_float("DET_SCORE_THRESHOLD", 0.60))

    # --- Sifat filtri (liveness aniqligini oshiradi) ---
    min_face_size: int = field(default_factory=lambda: _env_int("MIN_FACE_SIZE", 80))
    min_blur_score: float = field(default_factory=lambda: _env_float("MIN_BLUR_SCORE", 45.0))
    max_image_side: int = field(default_factory=lambda: _env_int("MAX_IMAGE_SIDE", 1920))
    max_upload_bytes: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_BYTES", 10 * 1024 * 1024))

    # --- Liveness / Anti-Spoofing ---
    liveness_enabled: bool = field(default_factory=lambda: _env_bool("LIVENESS_ENABLED", True))
    liveness_model_dir: str = field(
        default_factory=lambda: _env_str("LIVENESS_MODEL_DIR", "./resources/anti_spoof_models")
    )
    # Ansambl "real" ehtimoli shu qiymatdan katta bo'lsa -> tirik inson.
    liveness_threshold: float = field(default_factory=lambda: _env_float("LIVENESS_THRESHOLD", 0.75))
    # True bo'lsa ansambldagi HAR BIR model "real" deyishi shart (FAR pasayadi, FRR biroz oshadi).
    liveness_require_unanimous: bool = field(
        default_factory=lambda: _env_bool("LIVENESS_REQUIRE_UNANIMOUS", True)
    )
    # Model yuklanmasa: True -> so'rovni rad etamiz (fail-closed, xavfsiz standart).
    liveness_fail_closed: bool = field(default_factory=lambda: _env_bool("LIVENESS_FAIL_CLOSED", True))

    # Passiv-birinchi liveness (LIVENESS_PASSIVE_FIRST). Qarorni Golang chiqaradi;
    # bu yerda u faqat 106 nuqtali modelni (2d106det, buffalo_l ichida) yoqadi.
    # Nega flag ostida: model har bir yuz uchun qo'shimcha inference qiladi.
    dense_landmarks: bool = field(default_factory=lambda: _env_bool("LIVENESS_PASSIVE_FIRST", False))

    # --- Embedding ---
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 512))

    @property
    def allowed_mime_types(self) -> List[str]:
        return ["image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"]


settings = Settings()
