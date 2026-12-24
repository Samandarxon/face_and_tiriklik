"""`FaceDetector` portining InsightFace (buffalo_l) implementatsiyasi."""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from typing import List, Optional, Tuple

import numpy as np

from ..domain.entities import BoundingBox, DetectedFace
from ..domain.entities import HeadPose as DomainHeadPose
from ..domain.errors import ModelNotReadyError
from . import headpose
from .device import DeviceSelection
from .model_integrity import verify_dir

logger = logging.getLogger(__name__)


def _cpu_thread_budget(requested: int) -> int:
    """Bitta inference uchun nechta oqim.

    0 so'ralsa: apparat oqimlari / parallel inference soni. Ya'ni har bir
    inference o'z ulushini oladi va qo'shnisining oqimlari bilan
    urishmaydi.
    """
    if requested > 0:
        return requested
    cores = os.cpu_count() or 4
    concurrent = max(1, int(os.getenv("MAX_CONCURRENT_INFERENCE", "4")))
    return max(1, cores // concurrent)


_GRAPH_LEVELS = {
    "disable": "ORT_DISABLE_ALL",
    "basic": "ORT_ENABLE_BASIC",
    "extended": "ORT_ENABLE_EXTENDED",
    "all": "ORT_ENABLE_ALL",
}


def _tune_cpu_threads(
    app, requested: int, inter_op: int = 1, graph_level: str = "all", allow_spinning: bool = True,
) -> None:
    """Sessiyalarni oqim chegarasi bilan qayta quradi.

    # Nima uchun qayta qurish kerak

    ONNX Runtime oqim sonini faqat `SessionOptions` orqali qabul qiladi,
    insightface 0.7.3 esa uni o'tkazishga yo'l bermaydi (`get_model` faqat
    `providers` va `provider_options` ni uzatadi). Shuning uchun sessiya
    yuklangandan keyin almashtiriladi — model fayli o'sha, faqat oqim
    byudjeti boshqacha.

    # Nima uchun umuman kerak

    ORT standarti — barcha yadro. Bir vaqtda 4 ta inference ketayotganda
    bu 4x ortiqcha bandlik beradi va o'tkazuvchanlik 2.4x tushadi
    (o'lchov config.py da). GPU'da bu muammo yo'q, shuning uchun faqat
    CPU yo'lida qo'llanadi.
    """
    import onnxruntime as ort

    threads = _cpu_thread_budget(requested)
    level = getattr(ort.GraphOptimizationLevel,
                    _GRAPH_LEVELS.get(graph_level, "ORT_ENABLE_ALL"))
    inter_op = max(1, inter_op)
    tuned = []
    for task, model in app.models.items():
        path = getattr(model, "model_file", None)
        if not path:
            continue
        try:
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            # Tugunlarni parallel bajarish CNN'da deyarli foyda bermaydi,
            # lekin yana bir oqim havzasini yaratadi — standart 1.
            so.inter_op_num_threads = inter_op
            so.execution_mode = (ort.ExecutionMode.ORT_PARALLEL if inter_op > 1
                                 else ort.ExecutionMode.ORT_SEQUENTIAL)
            # Bu ikkisi ORT standarti ham — bu yerda aniq yozilgan, sozlama
            # o'zgarsa ham shunday qolishi uchun.
            so.graph_optimization_level = level
            so.enable_mem_pattern = True
            so.enable_cpu_mem_arena = True
            if not allow_spinning:
                # Bo'sh oqimlar kutishda aylanmaydi: bir nechta sessiya
                # (det, rec) va torch bir vaqtda ishlaganda bir-birining
                # yadrosini band qilmaydi.
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            model.session = ort.InferenceSession(
                path, sess_options=so, providers=["CPUExecutionProvider"])
            tuned.append(task)
        except Exception as exc:  # sozlash muvaffaqiyatsiz bo'lsa ham servis ishlaydi
            logger.warning("'%s' sessiyasini sozlab bo'lmadi: %s", task, exc)

    if tuned:
        logger.info(
            "CPU oqimlari sozlandi: intra_op=%d, inter_op=%d, graph=%s, spinning=%s (%s). "
            "Standart qiymat barcha yadroni oladi va parallel so'rovlarda "
            "o'tkazuvchanlikni tushiradi.",
            threads, inter_op, graph_level, allow_spinning, ", ".join(tuned),
        )


# Tez o'tish balli shundan past bo'lsa to'liq o'lchamda qayta tekshiriladi
# (Go servisdagi ENROLL_DET_SCORE bilan bir xil).
FAST_MIN_SCORE = 0.70


def _is_face_dominant(box, shape, ratio: float) -> bool:
    """Yuzning qisqa tomoni kadrning qisqa tomonidan kamida `ratio` ulushmi."""
    face_side = min(float(box[2] - box[0]), float(box[3] - box[1]))
    return face_side >= ratio * min(shape[0], shape[1])


class InsightFaceDetector:
    """buffalo_l: SCRFD detektsiya + ArcFace (w600k_r50) 512-dim embedding."""

    def __init__(
        self,
        model_name: str,
        model_root: str,
        det_size: int,
        det_score_threshold: float,
        device: DeviceSelection,
        expected_dim: int,
        intra_op_threads: int = 0,
        dense_landmarks: bool = False,
        det_size_fast: int = 0,
        fast_min_face_ratio: float = 0.30,
        inter_op_threads: int = 1,
        graph_opt_level: str = "all",
        allow_spinning: bool = False,
    ) -> None:
        self._model_name = model_name
        self._model_root = model_root
        self._det_size = det_size
        self._det_score_threshold = det_score_threshold
        self._device = device
        self._expected_dim = expected_dim
        self._intra_op_threads = intra_op_threads
        self._dense_landmarks = dense_landmarks
        self._det_size_fast = det_size_fast
        self._fast_min_face_ratio = fast_min_face_ratio
        self._inter_op_threads = inter_op_threads
        self._graph_opt_level = graph_opt_level
        self._allow_spinning = allow_spinning
        self._app = None

    def load(self) -> None:
        from insightface.app import FaceAnalysis

        logger.info("InsightFace '%s' yuklanmoqda (device=%s, providers=%s)...",
                    self._model_name, self._device.name, self._device.providers)

        pack = os.path.join(os.path.expanduser(self._model_root), "models", self._model_name)
        if os.path.isdir(pack):
            # FaceAnalysis katalogdagi HAR bir .onnx ni yuklaydi — shuning uchun
            # hammasi tekshiriladi, faqat ishlatiladiganlari emas.
            verify_dir(pack, ".onnx")

        modules = ["detection", "recognition"]
        if self._dense_landmarks:
            # Nega 3D-68 emas: uning chuqurligi yuz haqidagi o'rganilgan taxmin,
            # suratga ham "chuqurlik" chizib beradi. 2D nuqtalar esa kadrda
            # ko'ringan narsani kuzatadi — tekislik testiga shu kerak.
            modules.append("landmark_2d_106")

        app = FaceAnalysis(
            name=self._model_name,
            root=self._model_root,
            providers=self._device.providers,
            allowed_modules=modules,
        )
        app.prepare(ctx_id=self._device.ctx_id, det_size=(self._det_size, self._det_size))
        if not self._device.is_gpu:
            _tune_cpu_threads(app, self._intra_op_threads, self._inter_op_threads,
                              self._graph_opt_level, self._allow_spinning)
        self._app = app
        logger.info("InsightFace tayyor.")

    @property
    def loaded(self) -> bool:
        return self._app is not None

    @property
    def embedding_dim(self) -> int:
        return self._expected_dim

    def _boxes(self, image: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """SCRFD: avval kichik o'lchamda, kerak bo'lsa to'liq o'lchamda.

        # Nima uchun ikki o'tish

        Detektsiya CPU'dagi eng qimmat bosqich (640 da ~28 ms, 320 da ~8 ms
        shu mashinada). Kiosk/qabul kadrida odatda BITTA katta yuz bo'ladi —
        uni 320 ham aniq topadi. 320 ning yo'qotadigani faqat MAYDA yuzlar
        (kirish o'lchamida ~16 px dan kichik).

        Shuning uchun 320 natijasi faqat ikki shart bilan qabul qilinadi:
          * aynan BITTA yuz topilgan — bir nechta bo'lsa, kim kirayotganini
            hal qiluvchi qoidalar (bir nechta yuz / eng yaqin yuz) to'liq
            o'lchamdagi ro'yxatni ko'rishi kerak;
          * u kadrning qisqa tomonidan kamida DET_FAST_MIN_FACE_RATIO ulushini
            egallaydi — ya'ni yuz katta va 320 da ham ishonchli topiladi.
        Aks holda (yuz yo'q, kichik, yoki bir nechta) — odatdagi DET_SIZE.
        Yo'qolishi mumkin bo'lgan yagona narsa: katta yuz yonidagi juda mayda
        (masalan 1280 kenglikda < ~64 px) begona yuz.
        """
        det = self._app.det_model
        fast = self._det_size_fast
        if 0 < fast < self._det_size:
            bboxes, kpss = det.detect(image, input_size=(fast, fast))
            if len(bboxes) == 1 and _is_face_dominant(bboxes[0], image.shape, self._fast_min_face_ratio):
                if bboxes[0][4] >= FAST_MIN_SCORE:
                    return bboxes, kpss
                # Kadrni to'ldirgan tiniq portretga 320 da ball past chiqadi
                # (0.66-0.68; 640 da 0.73-0.77). Ikkalasidan yaxshisi olinadi.
                full = det.detect(image, input_size=(self._det_size, self._det_size))
                return full if len(full[0]) > 1 or (len(full[0]) == 1 and full[0][0][4] > bboxes[0][4]) else (bboxes, kpss)
        return det.detect(image, input_size=(self._det_size, self._det_size))

    def detect(self, image: np.ndarray, embed: bool = True) -> List[DetectedFace]:
        """Yuzlarni topadi; `embed=False` da vektor hisoblanmaydi (keyin `embed()`).

        Vektor faqat TANLANGAN yuz uchun kerak: kadrda 6 kishi bo'lsa ArcFace
        6 marta ishlashi shart emas, va liveness-probe'ga vektor umuman kerak emas.
        """
        if self._app is None:
            raise ModelNotReadyError("InsightFace modeli hali yuklanmagan.")
        from insightface.app.common import Face

        height, width = image.shape[:2]
        landmark_model = self._app.models.get("landmark_2d_106") if self._dense_landmarks else None
        bboxes, kpss = self._boxes(image)
        faces: List[DetectedFace] = []

        for i, row in enumerate(bboxes):
            if float(row[4]) < self._det_score_threshold:
                continue
            kps = kpss[i] if kpss is not None else None
            raw = Face(bbox=row[0:4], kps=kps, det_score=float(row[4]))

            x1, y1, x2, y2 = (int(v) for v in raw.bbox)
            bbox = BoundingBox(
                x1=max(0, x1), y1=max(0, y1),
                x2=min(width, x2), y2=min(height, y2),
            )

            # Kalit nuqtalar aktiv liveness uchun. Detektor ularni ba'zan
            # bermaydi (juda kichik yuz, kuchli burchak) — estimate() bunday
            # holatda available=False qaytaradi va aktiv tekshiruv kadrni
            # e'tiborsiz qoldiradi.
            pose = headpose.estimate(kps)

            dense = None
            if landmark_model is not None:
                landmark_model.get(image, raw)
                dense = raw.get("landmark_2d_106")

            face = DetectedFace(
                bbox=bbox,
                det_score=float(raw.det_score),
                embedding=None,
                pose=DomainHeadPose(
                    yaw=pose.yaw, pitch=pose.pitch, roll=pose.roll,
                    available=pose.available,
                ),
                landmarks=None if dense is None else np.asarray(dense, dtype=np.float32),
                kps=None if kps is None else np.asarray(kps, dtype=np.float32),
            )
            faces.append(self.embed(image, face) if embed else face)

        return faces

    def embed(self, image: np.ndarray, face: DetectedFace) -> DetectedFace:
        """ArcFace: bitta yuz uchun 512-dim vektor (kps bo'yicha tekislanadi)."""
        if self._app is None:
            raise ModelNotReadyError("InsightFace modeli hali yuklanmagan.")
        from insightface.app.common import Face

        raw = Face(bbox=np.asarray(face.bbox.as_tuple(), dtype=np.float32),
                   kps=face.kps, det_score=face.det_score)
        self._app.models["recognition"].get(image, raw)
        vec = np.asarray(raw.embedding, dtype=np.float32)

        # Normallashtirilmagan vektorning UZUNLIGI — sifat signali.
        #
        # MagFace (CVPR 2021) ning asosiy kuzatuvi: margin-loss bilan
        # o'qitilgan modelda ||f|| tasvir sifati va shaxsiyat ishonchi
        # bilan korrelyatsiya qiladi. ArcFace bu xossani ataylab o'rgatmaydi,
        # lekin u qisman baribir paydo bo'ladi — ALOHIDA MODEL YUKLAMASDAN
        # qo'shimcha signal. Bu QAROR emas, o'lchov.
        norm = float(np.linalg.norm(vec))
        if vec.shape[0] != self._expected_dim:
            raise ModelNotReadyError(
                f"Kutilgan embedding o'lchami {self._expected_dim}, "
                f"olindi {vec.shape[0]}."
            )
        # L2-normalizatsiyalangan — Qdrant'dagi Cosine masofa aynan shuni kutadi.
        normed = vec / norm if norm > 0 else vec
        return replace(face, embedding=normed, embedding_norm=norm)
