"""Inference backend for the bill-detection YOLO model.

Provides a standalone ONNX Runtime detector that reproduces ultralytics' YOLOv8
detections (no torch, no ultralytics at runtime) and is a drop-in replacement for
a loaded ``ultralytics.YOLO`` object: it is callable as
``detector(img, verbose=False, conf=X)`` and returns results whose ``.boxes``
iterate boxes exposing ``.cls[0]`` / ``.conf[0]`` / ``.xyxy[0]`` — the exact
interface every call site in process_production.py uses.

``load_detector()`` prefers the ONNX path when a sibling ``.onnx`` model and
onnxruntime are present, and transparently falls back to ultralytics/torch
otherwise (or when ``DBP_FORCE_TORCH=1``).

NOTE: dropping torch from the shipped package also requires replacing EasyOCR
(which imports torch); this backend removes torch only from YOLO inference.
"""

import ast
import os
from pathlib import Path

import cv2
import numpy as np

# Ultralytics defaults we must match for parity.
_MAX_WH = 7680      # class offset for class-aware (agnostic=False) NMS
_MAX_NMS = 30000    # candidate cap before NMS
_DEFAULT_IMGSZ = 1792


# --- ultralytics-compatible result shim (so call sites don't change) ---
class _Box:
    __slots__ = ("cls", "conf", "xyxy")

    def __init__(self, x1, y1, x2, y2, cls_id, conf):
        self.cls = (cls_id,)
        self.conf = (conf,)
        self.xyxy = ((x1, y1, x2, y2),)


class _Result:
    __slots__ = ("boxes",)

    def __init__(self, boxes):
        self.boxes = boxes


class OnnxYoloDetector:
    """Standalone onnxruntime YOLOv8 detector, callable like ultralytics YOLO."""

    def __init__(self, model_path, providers=None, imgsz=None, use_gpu=True):
        import onnxruntime as ort  # local import so the module loads without ORT

        self.session, self.backend = self._make_session(ort, str(model_path), providers, use_gpu)
        self.providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.imgsz = imgsz or self._parse_imgsz(meta) or _DEFAULT_IMGSZ
        self.names = self._parse_names(meta)

    @staticmethod
    def _label(prov, opts):
        """Human-readable backend label, e.g. 'OpenVINO:GPU', 'CUDA', 'CPU'."""
        p0 = prov[0]
        if p0 == "OpenVINOExecutionProvider":
            return f"OpenVINO:{(opts[0] or {}).get('device_type', '?')}"
        return {"CUDAExecutionProvider": "CUDA",
                "DmlExecutionProvider": "DirectML"}.get(p0, "CPU")

    @staticmethod
    def _make_session(ort, model_path, providers, use_gpu):
        # Explicit provider list (tests / force-CPU): use verbatim.
        if providers is not None:
            sess = ort.InferenceSession(model_path, providers=providers)
            return sess, OnnxYoloDetector._label(providers, [{}])
        prov, opts = OnnxYoloDetector._auto_providers(ort, use_gpu)
        try:
            sess = ort.InferenceSession(model_path, providers=prov, provider_options=opts)
            return sess, OnnxYoloDetector._label(prov, opts)
        except Exception:
            # OpenVINO iGPU (device GPU) can be unavailable -> retry OpenVINO CPU, then plain CPU.
            if "OpenVINOExecutionProvider" in prov:
                try:
                    sess = ort.InferenceSession(
                        model_path,
                        providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
                        provider_options=[{"device_type": "CPU"}, {}],
                    )
                    return sess, "OpenVINO:CPU (iGPU unavailable)"
                except Exception:
                    pass
            return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"]), "CPU"

    @staticmethod
    def _auto_providers(ort, use_gpu=True):
        """Return (providers, provider_options). Prefers OpenVINO when its wheel is
        installed (it accelerates the CPU path ~2x); else CUDA/DirectML when GPU is
        requested; always CPU last as a fallback."""
        avail = ort.get_available_providers()
        # Gate acceleration on the "Use GPU acceleration" toggle so unchecking it
        # still gives a plain-CPU baseline for comparison (works on every build).
        if use_gpu and "OpenVINOExecutionProvider" in avail:
            # YOLO is the heavy model and runs well on the Intel iGPU, so default to
            # GPU (falls back to OpenVINO CPU then plain CPU if no iGPU/driver).
            # DBP_OPENVINO_DEVICE overrides (CPU / GPU / NPU).
            dev = os.environ.get("DBP_OPENVINO_DEVICE", "GPU")
            return (["OpenVINOExecutionProvider", "CPUExecutionProvider"],
                    [{"device_type": dev}, {}])
        prov, opts = [], []
        if use_gpu:
            for p in ("CUDAExecutionProvider", "DmlExecutionProvider"):
                if p in avail:
                    prov.append(p); opts.append({})
        prov.append("CPUExecutionProvider"); opts.append({})
        return prov, opts

    @staticmethod
    def _parse_imgsz(meta):
        try:
            v = ast.literal_eval(meta.get("imgsz", ""))
            return int(v[0]) if isinstance(v, (list, tuple)) else int(v)
        except Exception:
            return None

    @staticmethod
    def _parse_names(meta):
        try:
            names = ast.literal_eval(meta.get("names", "{}"))
            return {int(k): v for k, v in names.items()}
        except Exception:
            return {}

    # -- ultralytics-equivalent rectangular letterbox (auto=True, scaleup, center) --
    def _letterbox(self, img, stride=32):
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        new_w, new_h = round(w * r), round(h * r)
        dw = (self.imgsz - new_w) % stride
        dh = (self.imgsz - new_h) % stride
        dw /= 2.0
        dh /= 2.0
        if (w, h) != (new_w, new_h):
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return img, r, dw, dh

    @staticmethod
    def _nms(boxes, scores, iou_thres):
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[1:][iou <= iou_thres]
        return keep

    def detect(self, img_bgr, conf=0.25, iou=0.7, max_det=300):
        """Return a list of (x1, y1, x2, y2, cls_id, conf) in original pixels."""
        lb, r, dw, dh = self._letterbox(img_bgr)
        blob = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0

        out = self.session.run(None, {self.input_name: blob})[0]  # [1, 4+nc, N]
        pred = out[0].T
        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        cls_ids = cls_scores.argmax(1)
        confs = cls_scores.max(1)

        m = confs >= conf
        boxes_xywh, confs, cls_ids = boxes_xywh[m], confs[m], cls_ids[m]
        if boxes_xywh.shape[0] == 0:
            return []
        if confs.shape[0] > _MAX_NMS:
            top = confs.argsort()[::-1][:_MAX_NMS]
            boxes_xywh, confs, cls_ids = boxes_xywh[top], confs[top], cls_ids[top]

        xy, wh = boxes_xywh[:, :2], boxes_xywh[:, 2:4]
        xyxy = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1)

        keep = self._nms(xyxy + cls_ids[:, None] * _MAX_WH, confs, iou)[:max_det]
        xyxy, confs, cls_ids = xyxy[keep], confs[keep], cls_ids[keep]

        xyxy[:, [0, 2]] -= dw
        xyxy[:, [1, 3]] -= dh
        xyxy /= r
        h0, w0 = img_bgr.shape[:2]
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w0)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h0)

        return [
            (float(a), float(b), float(c), float(d), int(cid), float(cf))
            for (a, b, c, d), cid, cf in zip(xyxy, cls_ids, confs)
        ]

    # -- drop-in ultralytics call interface --
    def __call__(self, img_bgr, conf=0.25, verbose=False, **_ignored):
        dets = self.detect(img_bgr, conf=conf)
        return [_Result([_Box(*d) for d in dets])]


def load_detector(yolo_model_path, use_gpu=False, onnx_path=None):
    """Load the ONNX detector when possible, else fall back to ultralytics YOLO.

    Returns (detector, is_onnx). ONNX is chosen when the model exists and
    onnxruntime imports, unless ``DBP_FORCE_TORCH=1`` is set.

    ``onnx_path`` may be given explicitly to load an ONNX model from an arbitrary
    path/name (e.g. an obscured ``detector.bin`` in a packaged build); otherwise
    the sibling ``.onnx`` of ``yolo_model_path`` is used. onnxruntime loads by
    content, so the file extension is irrelevant.
    """
    pt_path = Path(yolo_model_path)
    onnx_path = Path(onnx_path) if onnx_path else pt_path.with_suffix(".onnx")
    force_torch = os.environ.get("DBP_FORCE_TORCH") == "1"

    if onnx_path.exists() and not force_torch:
        try:
            # use_gpu True -> auto-select best provider (OpenVINO/CUDA/DirectML/CPU);
            # False -> plain CPU so acceleration can be compared in one build.
            det = OnnxYoloDetector(onnx_path, use_gpu=use_gpu)
            return det, True
        except Exception as e:  # onnxruntime missing / bad model -> fall back
            print(f"  ONNX backend unavailable ({type(e).__name__}: {e}); using torch.")

    # Ultralytics sends anonymous usage analytics (Google Analytics) and does
    # DNS "am I online" probes unless told it is offline. This app never wants
    # either: the model is local. Must be set before ultralytics is imported.
    os.environ["YOLO_OFFLINE"] = "true"   # assign, not setdefault: an inherited "false" must not win
    from ultralytics import YOLO
    return YOLO(str(pt_path)), False
