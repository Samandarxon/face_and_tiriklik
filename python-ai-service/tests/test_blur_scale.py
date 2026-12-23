"""Xiralik bahosi rasm kattaligiga bog'liq bo'lmasin (tayyor portretlar)."""

import cv2
import numpy as np
import pytest

from src.domain.entities import BoundingBox
from src.domain.errors import LowQualityFaceError
from src.infrastructure.imaging import LaplacianQualityInspector

SMALL = cv2.GaussianBlur(np.random.default_rng(1).integers(0, 255, (120, 120, 3), np.uint8), (0, 0), 1.2)
BIG = cv2.resize(SMALL, (600, 600), interpolation=cv2.INTER_CUBIC)
BOX = BoundingBox(0, 0, 600, 600)


def test_katta_aniq_portret_otadi_kamera_yoli_qattiq_qoladi():
    LaplacianQualityInspector(80, 45, blur_side=112).inspect(BIG, BOX)
    with pytest.raises(LowQualityFaceError):
        LaplacianQualityInspector(80, 45).inspect(BIG, BOX)


def test_haqiqatan_xira_portret_rad_etiladi():
    with pytest.raises(LowQualityFaceError) as e:
        LaplacianQualityInspector(80, 45, blur_side=112).inspect(cv2.GaussianBlur(BIG, (0, 0), 24), BOX)
    assert "blur_score" in e.value.details


def test_kichik_yuz_kattalashtirilmaydi():
    box = BoundingBox(0, 0, 100, 100)
    assert (LaplacianQualityInspector(80, 0, blur_side=112).inspect(SMALL, box)
            == LaplacianQualityInspector(80, 0).inspect(SMALL, box))
