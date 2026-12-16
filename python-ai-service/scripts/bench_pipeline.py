#!/usr/bin/env python3
"""Servisning HAQIQIY oqimini o'lchaydi: bosqichlar + use-case'lar uchidan-uchiga.

`benchmark.py` dan farqi: u modellarni alohida o'lchaydi, bu esa `Container`
ni (servis ishlatadigan aynan o'sha kod) yuklab, `verify_frame`, `embed_face`,
`probe_liveness`, `verify_stream_frame` ni o'lchaydi. Shu tufayli pipeline
o'zgarishi (adaptiv DET_SIZE, liveness || embedding) BEFORE/AFTER da ko'rinadi.

Rasmlar: insightface paketidagi namunalar (Tom_Hanks_54745.png, t1.jpg) va
ulardan yasalgan sintetik kiosk kadrlari; `--images` bilan o'zingiznikini
qo'shing. Tarmoq kerak emas.

    python scripts/bench_pipeline.py --iters 50 --json /out/after.json

`--force-real` (standart yoqilgan): liveness to'liq hisoblanadi, lekin natija
"real" deb olinadi — fotosurat namunalarida verify oqimi spoof'da to'xtab
qolmasligi va embedding bosqichi ham o'lchanishi uchun. Bu faqat O'LCHOV.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import statistics
import sys
import time

SERVICE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SERVICE_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def sample_images(extra_dir: str | None) -> dict[str, np.ndarray]:
    import insightface

    data = os.path.join(os.path.dirname(insightface.__file__), "data", "images")
    hanks = cv2.imread(os.path.join(data, "Tom_Hanks_54745.png"))
    group = cv2.imread(os.path.join(data, "t1.jpg"))

    rng = np.random.default_rng(7)

    def kiosk(face_h: int) -> np.ndarray:
        # 1280x720 kadr, fon — shovqin; yuz markazda berilgan balandlikda.
        frame = rng.integers(60, 120, size=(720, 1280, 3), dtype=np.uint8)
        scale = face_h / hanks.shape[0]
        face = cv2.resize(hanks, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        y, x = (720 - face.shape[0]) // 2, (1280 - face.shape[1]) // 2
        frame[y:y + face.shape[0], x:x + face.shape[1]] = face
        return frame

    # Qabul/registratsiya fotosi: yuz kadrning katta qismi (320x320, chekkasi bilan).
    crop = np.full((320, 320, 3), 110, dtype=np.uint8)
    crop[40:280, 40:280] = cv2.resize(hanks, (240, 240), interpolation=cv2.INTER_LINEAR)

    images = {
        "crop_112": hanks,           # tekislangan 112x112 (yuz butun kadr)
        "crop_320": crop,            # yuzga qirqilgan (registratsiya/qabul)
        "kiosk_near": kiosk(560),    # kiosk: odam kameraga yaqin
        "kiosk_far": kiosk(180),     # kiosk: odam uzoqda — katta det kerak
        "group_t1": group,           # bir nechta yuz
    }
    for path in sorted(glob.glob(os.path.join(extra_dir or "", "*"))) if extra_dir else []:
        img = cv2.imread(path)
        if img is not None:
            images[os.path.basename(path)] = img
    return images


def pct(samples: list[float], q: float) -> float:
    s = sorted(samples)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def timed(fn, iters: int, warmup: int) -> tuple[dict, str]:
    outcome = "ok"
    for _ in range(warmup):
        try:
            fn()
        except Exception as exc:  # o'lchov: xato ham natija
            outcome = type(exc).__name__
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        try:
            fn()
        except Exception as exc:
            outcome = type(exc).__name__
        times.append((time.perf_counter() - t) * 1000)
    return {"p50": round(pct(times, 0.5), 2), "p95": round(pct(times, 0.95), 2),
            "mean": round(statistics.fmean(times), 2)}, outcome


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", help="qo'shimcha rasmlar papkasi")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--no-force-real", action="store_true")
    ap.add_argument("--json", help="natijani JSON ga yozish")
    args = ap.parse_args()

    from insightface.app.common import Face

    from src.container import Container
    from src.infrastructure.config import Settings

    container = Container(Settings())
    container.load()
    checker = container._checker
    if checker is not None and not args.no_force_real:
        real_check = checker.check
        checker.check = lambda img, bbox: dataclasses.replace(real_check(img, bbox), is_real=True)

    app = container._detector._app
    det, rec = app.det_model, app.models["recognition"]

    report: dict = {"settings": {k: getattr(container.settings, k) for k in (
        "det_size", "ort_intra_op_threads")}, "env": {k: os.getenv(k) for k in (
            "DET_SIZE_FAST", "DET_FAST_MIN_FACE_RATIO", "ORT_GRAPH_OPT_LEVEL",
            "ORT_INTER_OP_THREADS", "MAX_CONCURRENT_INFERENCE")}, "cpu": os.cpu_count(), "images": {}}

    for name, img in sample_images(args.images).items():
        img = container.decoder._limit_size(img)
        bboxes, kpss = det.detect(img, input_size=(640, 640))
        row: dict = {"shape": list(img.shape[:2]), "faces_640": int(len(bboxes)),
                     "faces_320": int(len(det.detect(img, input_size=(320, 320))[0]))}
        stages: dict = {}
        stages["det_640"], _ = timed(lambda: det.detect(img, input_size=(640, 640)), args.iters, args.warmup)
        stages["det_320"], _ = timed(lambda: det.detect(img, input_size=(320, 320)), args.iters, args.warmup)
        if len(bboxes):
            biggest = int(np.argmax((bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])))
            ref = Face(bbox=bboxes[biggest, :4], kps=kpss[biggest], det_score=bboxes[biggest, 4])
            stages["embed_1face"], _ = timed(lambda: rec.get(img, ref), args.iters, args.warmup)
            ref_emb = ref.normed_embedding
            if checker is not None:
                from src.domain.entities import BoundingBox
                x1, y1, x2, y2 = (int(v) for v in ref.bbox)
                bb = BoundingBox(x1=max(0, x1), y1=max(0, y1), x2=x2, y2=y2)
                stages["liveness"], _ = timed(lambda: checker.check(img, bb), args.iters, args.warmup)
        else:
            ref_emb = None
        row["stages"] = stages

        e2e: dict = {}
        for uc in ("embed_face", "verify_frame", "verify_stream_frame", "probe_liveness"):
            stats, outcome = timed(lambda: getattr(container, uc).execute(img), args.iters, args.warmup)
            stats["outcome"] = outcome
            e2e[uc] = stats
        row["e2e"] = e2e

        # Aniqlik: servis qaytargan vektor va 640 detektsiyadan olingan
        # mos yozuv vektori orasidagi cosine (1.0 = aynan bir xil).
        if ref_emb is not None:
            try:
                emb = container.verify_stream_frame.execute(img).face.embedding
                row["cosine_vs_640"] = round(float(np.dot(emb, ref_emb)), 5)
            except Exception as exc:
                row["cosine_vs_640"] = type(exc).__name__
        report["images"][name] = row

    for name, row in report["images"].items():
        print(f"\n== {name} {row['shape']}  faces@640={row['faces_640']} faces@320={row['faces_320']}"
              f"  cosine_vs_640={row.get('cosine_vs_640')}")
        for k, v in row["stages"].items():
            print(f"   stage {k:<20} p50={v['p50']:>8.2f}  p95={v['p95']:>8.2f} ms")
        for k, v in row["e2e"].items():
            print(f"   e2e   {k:<20} p50={v['p50']:>8.2f}  p95={v['p95']:>8.2f} ms  ({v['outcome']})")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
