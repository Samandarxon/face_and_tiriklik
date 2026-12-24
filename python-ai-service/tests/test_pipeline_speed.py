"""Tezlik o'zgarishlari xatti-harakatni buzmasligi kerak. Model kerak emas.

    python -m pytest tests/test_pipeline_speed.py -v
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.application.use_cases import CheckLiveness, ExtractFace, ProbeLiveness, VerifyFrame
from src.domain.entities import BoundingBox, DetectedFace, LivenessResult
from src.domain.errors import SpoofDetectedError
from src.infrastructure.device import DeviceSelection
from src.infrastructure.insightface_adapter import InsightFaceDetector

KPS = [[60, 80], [140, 80], [100, 120], [70, 160], [130, 160]]


class _Det:
    """Har bir input_size uchun oldindan berilgan qutilar; chaqiruvlarni yozadi."""

    def __init__(self, by_size):
        self.by_size, self.calls = by_size, []

    def detect(self, image, input_size=None):
        self.calls.append(input_size[0])
        boxes = self.by_size[input_size[0]]
        return np.array(boxes, dtype=float).reshape(-1, 5), np.array([KPS] * len(boxes), dtype=float)


class _Rec:
    def __init__(self):
        self.calls = 0

    def get(self, image, face):
        self.calls += 1
        face.embedding = np.full(512, 2.0, dtype=np.float32)


def _detector(by_size, fast=320, ratio=0.3):
    d = InsightFaceDetector(
        model_name="buffalo_l", model_root="/tmp", det_size=640, det_score_threshold=0.6,
        device=DeviceSelection.__new__(DeviceSelection), expected_dim=512,
        det_size_fast=fast, fast_min_face_ratio=ratio,
    )
    rec = _Rec()
    d._app = SimpleNamespace(det_model=_Det(by_size), models={"recognition": rec})
    return d, rec


FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)
BIG = [400, 100, 800, 560, 0.9]     # qisqa tomoni 400 >= 0.3*720
SMALL = [600, 300, 700, 420, 0.9]   # 100 < 216
OTHER = [100, 100, 300, 300, 0.8]


def test_katta_yagona_yuz_kichik_olchamda_qabul_qilinadi():
    d, _ = _detector({320: [BIG], 640: [BIG]})
    assert len(d.detect(FRAME)) == 1
    assert d._app.det_model.calls == [320]


@pytest.mark.parametrize("fast_boxes", [[SMALL], [BIG, OTHER], []])
def test_kichik_kop_yoki_yoq_bolsa_toliq_olchamga_qaytadi(fast_boxes):
    d, _ = _detector({320: fast_boxes, 640: [BIG, OTHER]})
    assert len(d.detect(FRAME)) == 2
    assert d._app.det_model.calls == [320, 640]


@pytest.mark.parametrize("full, score", [(0.77, 0.77), (0.61, 0.66), (None, 0.66)])
def test_tez_otishda_ball_past_bolsa_yaxshisi_olinadi(full, score):
    d, _ = _detector({320: [BIG[:4] + [0.66]], 640: [BIG[:4] + [full]] if full else []})
    assert d.detect(FRAME)[0].det_score == pytest.approx(score)
    assert d._app.det_model.calls == [320, 640]


def test_ochirilganda_faqat_toliq_olcham():
    d, _ = _detector({640: [BIG]}, fast=0)
    d.detect(FRAME)
    assert d._app.det_model.calls == [640]


def test_embed_normallashtiradi_va_uzunlikni_saqlaydi():
    d, rec = _detector({320: [BIG], 640: [BIG]})
    face = d.detect(FRAME, embed=False)[0]
    assert face.embedding is None and rec.calls == 0
    face = d.embed(FRAME, face)
    assert np.isclose(np.linalg.norm(face.embedding), 1.0)
    assert np.isclose(face.embedding_norm, 2.0 * np.sqrt(512))


# ------------------------------------------------------------- use-case'lar


def _face():
    return DetectedFace(bbox=BoundingBox(0, 0, 200, 200), det_score=0.9, embedding=None)


class _FakeDetector:
    def __init__(self, faces):
        self.faces, self.embedded = faces, []

    def detect(self, image, embed=True):
        return self.faces

    def embed(self, image, face):
        self.embedded.append(face.bbox)
        return replace(face, embedding=np.ones(512, dtype=np.float32))


class _Quality:
    def inspect(self, image, bbox):
        return None


class _Checker:
    def __init__(self, real):
        self.real = real

    def check(self, image, bbox):
        return LivenessResult(is_real=self.real, real_probability=0.9 if self.real else 0.1,
                              spoof_probability=0.1, threshold=0.75, per_model={})


def _liveness(real):
    return CheckLiveness(_Checker(real), enabled=True, fail_closed=True, threshold=0.75)


@pytest.mark.parametrize("executor", [None, ThreadPoolExecutor(2)])
def test_verify_tirik_kadrda_vektor_qaytadi(executor):
    det = _FakeDetector([_face()])
    out = VerifyFrame(ExtractFace(det, _Quality()), _liveness(True), executor).execute(FRAME)
    assert out.face.embedding is not None and out.liveness.is_real


@pytest.mark.parametrize("executor", [None, ThreadPoolExecutor(2)])
def test_verify_soxta_kadrda_vektor_berilmaydi(executor):
    det = _FakeDetector([_face()])
    with pytest.raises(SpoofDetectedError):
        VerifyFrame(ExtractFace(det, _Quality()), _liveness(False), executor).execute(FRAME)


def test_probe_vektor_hisoblamaydi():
    det = _FakeDetector([_face()])
    ProbeLiveness(ExtractFace(det, _Quality()), _liveness(True)).execute(FRAME)
    assert det.embedded == []


def test_faqat_tanlangan_yuz_vektorlanadi():
    near = DetectedFace(bbox=BoundingBox(0, 0, 300, 300), det_score=0.9, embedding=None)
    far = DetectedFace(bbox=BoundingBox(400, 0, 500, 100), det_score=0.9, embedding=None)
    det = _FakeDetector([far, near])
    ExtractFace(det, _Quality(), dominant_ratio=1.0).execute(FRAME)
    assert det.embedded == [near.bbox]
