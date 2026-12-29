"""
PROJECT NOVA / JELLY - ESP32-S3 Camera Face Detection & Recognition Stream
==========================================================================
- Receives raw JPEG frames from ESP32-S3 via POST /v1/camera/frame
- Runs fast OpenCV Haar Cascade face detection on Raspberry Pi 5 CPU
- Optional plug-and-play known-face recognition from data/faces/<name>.jpg|png
- Streams annotated MJPEG video to the Tailscale web dashboard (GET /v1/camera/stream)
- Never pushes camera frames onto the ESP32-S3 1.8" TFT display
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger("jelly.camera")

try:
    import cv2
    import numpy as np

    _CV2_AVAILABLE = True
except Exception as _cv_err:  # pragma: no cover
    cv2 = None  # type: ignore
    np = None  # type: ignore
    _CV2_AVAILABLE = False
    logger.warning("OpenCV unavailable (%s); camera stream will relay raw JPEGs without boxes.", _cv_err)


def _safe_face_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9 _\-]", "", (name or "").strip())
    return re.sub(r"\s+", " ", cleaned)[:32] or "Person"


class CameraVisionManager:
    """Thread-safe ESP32-S3 JPEG frame ingest, face detection/recognition, and MJPEG broadcaster."""

    def __init__(self, faces_dir: Optional[Path] = None, detect_every_n: int = 1) -> None:
        default_dir = Path(__file__).resolve().parent.parent / "data" / "faces"
        self.faces_dir = Path(faces_dir) if faces_dir else default_dir
        self.detect_every_n = max(1, int(detect_every_n))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_jpeg: Optional[bytes] = None
        self._latest_seq: int = 0
        self._last_frame_ts: float = 0.0
        self._fps_ema: float = 0.0
        self._total_frames: int = 0
        self._faces_detected: int = 0
        self._recognized_names: List[str] = []
        self._last_boxes: List[Tuple[int, int, int, int, str]] = []
        self._placeholder_jpeg: Optional[bytes] = None

        self._cascade = None
        self._yunet = None
        self._yunet_model_path = (
            Path(__file__).resolve().parent.parent / "data" / "models" / "face_detection_yunet_2023mar.onnx"
        )
        self._known_faces: List[Tuple[str, Any]] = []
        if _CV2_AVAILABLE:
            self._init_detectors()
            self.reload_known_faces()

    def _init_detectors(self) -> None:
        # 1) Preferred: OpenCV YuNet (FaceDetectorYN) — works on OpenCV 4.8+ and 5.x, much better on indoor OV2640
        if hasattr(cv2, "FaceDetectorYN"):
            try:
                if not self._yunet_model_path.exists():
                    import urllib.request

                    self._yunet_model_path.parent.mkdir(parents=True, exist_ok=True)
                    url = (
                        "https://github.com/opencv/opencv_zoo/raw/main/models/"
                        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
                    )
                    urllib.request.urlretrieve(url, str(self._yunet_model_path))
                if self._yunet_model_path.exists():
                    self._yunet = cv2.FaceDetectorYN.create(
                        str(self._yunet_model_path), "", (320, 240), score_threshold=0.65, nms_threshold=0.3
                    )
            except Exception as exc:
                logger.warning("YuNet detector init skipped: %s", exc)
        # 2) Fallback: legacy Haar Cascade (OpenCV 4.x)
        if self._yunet is None and hasattr(cv2, "CascadeClassifier"):
            try:
                xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
                cascade = cv2.CascadeClassifier(xml_path)
                if not cascade.empty():
                    self._cascade = cascade
            except Exception as exc:
                logger.warning("Failed loading Haar cascade: %s", exc)

    def _detect_faces_raw(self, frame_bgr: Any) -> List[Tuple[int, int, int, int]]:
        h, w = frame_bgr.shape[:2]
        if self._yunet is not None:
            try:
                self._yunet.setInputSize((w, h))
                _, faces = self._yunet.detect(frame_bgr)
                out: List[Tuple[int, int, int, int]] = []
                if faces is not None:
                    for f in faces:
                        x, y, fw, fh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
                        x = max(0, x)
                        y = max(0, y)
                        fw = min(w - x, max(0, fw))
                        fh = min(h - y, max(0, fh))
                        if fw >= 20 and fh >= 20:
                            out.append((x, y, fw, fh))
                return out
            except Exception as exc:
                logger.debug("YuNet detect error: %s", exc)
        if self._cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray_eq = cv2.equalizeHist(gray)
            detected = self._cascade.detectMultiScale(
                gray_eq, scaleFactor=1.15, minNeighbors=5, minSize=(28, 28)
            )
            return [(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in detected]
        return []

    def _build_placeholder(self) -> bytes:
        if self._placeholder_jpeg is not None:
            return self._placeholder_jpeg
        if not _CV2_AVAILABLE:
            # Minimal 1x1 JPEG fallback
            return (
                b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
                b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c"
                b"\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c"
                b"\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01"
                b"\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00"
                b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xda\x00\x08\x01\x01\x00\x00"
                b"?\x00\xd2\xcf \xff\xd9"
            )
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (18, 22, 30)
        cv2.rectangle(img, (24, 24), (616, 336), (52, 72, 102), 1)
        cv2.putText(img, "JELLY LIVE CAMERA STREAM", (130, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 215, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "Waiting for ESP32-S3 camera frames...", (158, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (185, 198, 215), 1, cv2.LINE_AA)
        cv2.putText(img, "POST /v1/camera/frame  |  Face Detection: READY", (128, 238), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 235, 155), 1, cv2.LINE_AA)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        self._placeholder_jpeg = enc.tobytes() if ok else b""
        return self._placeholder_jpeg

    def reload_known_faces(self) -> int:
        """Load optional reference face images from data/faces/<name>.jpg|png."""
        loaded: List[Tuple[str, Any]] = []
        if not _CV2_AVAILABLE or (self._yunet is None and self._cascade is None) or not self.faces_dir.exists():
            self._known_faces = loaded
            return 0
        for p in sorted(self.faces_dir.iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img_bgr is None:
                    continue
                img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                faces = self._detect_faces_raw(img_bgr)
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                    roi = img[y : y + h, x : x + w]
                else:
                    roi = img
                norm = cv2.equalizeHist(cv2.resize(roi, (96, 96)))
                label = _safe_face_name(p.stem.replace("_", " "))
                loaded.append((label, norm))
            except Exception as exc:
                logger.warning("Skipping face reference %s: %s", p.name, exc)
        self._known_faces = loaded
        return len(loaded)

    def enroll_face_bytes(self, name: str, image_bytes: bytes) -> Dict[str, Any]:
        """Save a reference photo under data/faces/<safe_name>.jpg and reload known faces."""
        safe = _safe_face_name(name)
        if not image_bytes:
            return {"ok": False, "error": "Empty image"}
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        fname = re.sub(r"\s+", "_", safe.lower()) + ".jpg"
        out_path = self.faces_dir / fname
        if _CV2_AVAILABLE:
            arr = np.frombuffer(image_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return {"ok": False, "error": "Invalid image bytes"}
            cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        else:
            out_path.write_bytes(image_bytes)
        count = self.reload_known_faces()
        return {"ok": True, "name": safe, "file": out_path.name, "known_faces_count": count}

    def _identify_roi(self, gray_roi: Any, fallback_idx: int) -> str:
        if not self._known_faces:
            return f"Face #{fallback_idx}"
        try:
            probe = cv2.equalizeHist(cv2.resize(gray_roi, (96, 96)))
            best_name = f"Face #{fallback_idx}"
            best_score = 0.0
            for label, ref in self._known_faces:
                res = cv2.matchTemplate(probe, ref, cv2.TM_CCOEFF_NORMED)
                score = float(res[0][0])
                if score > best_score:
                    best_score = score
                    best_name = label
            if best_score >= 0.42:
                return f"{best_name} ({int(best_score * 100)}%)"
        except Exception:
            pass
        return f"Face #{fallback_idx}"

    def ingest_frame(self, jpeg_bytes: bytes) -> Dict[str, Any]:
        """Accept raw JPEG from ESP32-S3, run face detection/recognition, broadcast annotated frame."""
        if not jpeg_bytes:
            return {"ok": False, "error": "Empty frame"}

        now = time.time()
        faces_count = 0
        names: List[str] = []
        annotated_bytes = jpeg_bytes

        if _CV2_AVAILABLE:
            try:
                arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    h, w = frame.shape[:2]
                    do_detect = (self._total_frames % self.detect_every_n == 0)
                    boxes: List[Tuple[int, int, int, int, str]] = []
                    if do_detect and (self._yunet is not None or self._cascade is not None):
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        detected = self._detect_faces_raw(frame)
                        for idx, (x, y, fw, fh) in enumerate(detected, start=1):
                            roi = gray[y : y + fh, x : x + fw]
                            label = self._identify_roi(roi, idx)
                            boxes.append((int(x), int(y), int(fw), int(fh), label))
                        self._last_boxes = boxes
                    else:
                        boxes = list(self._last_boxes)

                    faces_count = len(boxes)
                    names = [b[4] for b in boxes]

                    for x, y, fw, fh, label in boxes:
                        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 230, 118), 2)
                        ty = max(18, y - 6)
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                        cv2.rectangle(frame, (x, ty - th - 4), (x + tw + 8, ty + 4), (0, 150, 75), -1)
                        cv2.putText(frame, label, (x + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

                    # Top HUD overlay
                    fps_disp = self._fps_ema
                    ts_str = datetime.now().strftime("%H:%M:%S")
                    hud = f"JELLY CAM | FACES: {faces_count} | {fps_disp:.1f} FPS | {ts_str}"
                    cv2.rectangle(frame, (0, 0), (w, 22), (10, 14, 22), -1)
                    cv2.circle(frame, (10, 11), 4, (0, 230, 118), -1)
                    cv2.putText(frame, hud, (20, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 252), 1, cv2.LINE_AA)

                    ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok:
                        annotated_bytes = enc.tobytes()
            except Exception as exc:
                logger.warning("Camera frame processing error: %s", exc)

        with self._cond:
            if self._last_frame_ts > 0:
                dt = max(0.01, now - self._last_frame_ts)
                inst_fps = 1.0 / dt
                self._fps_ema = inst_fps if self._fps_ema <= 0 else (0.8 * self._fps_ema + 0.2 * inst_fps)
            self._last_frame_ts = now
            self._total_frames += 1
            self._latest_jpeg = annotated_bytes
            self._latest_seq += 1
            self._faces_detected = faces_count
            self._recognized_names = names
            self._cond.notify_all()

        return {
            "ok": True,
            "seq": self._latest_seq,
            "faces_detected": faces_count,
            "recognized_names": names,
        }

    def get_snapshot(self) -> bytes:
        with self._lock:
            if self._latest_jpeg is not None and (time.time() - self._last_frame_ts) <= 10.0:
                return self._latest_jpeg
        return self._build_placeholder()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            age = round(now - self._last_frame_ts, 2) if self._last_frame_ts > 0 else None
            active = age is not None and age <= 5.0
            return {
                "active": active,
                "opencv_available": _CV2_AVAILABLE,
                "face_detection_ready": (self._yunet is not None or self._cascade is not None),
                "detector_backend": "yunet" if self._yunet is not None else ("haar" if self._cascade is not None else "none"),
                "known_faces_count": len(self._known_faces),
                "known_faces": [n for n, _ in self._known_faces],
                "faces_detected": self._faces_detected if active else 0,
                "recognized_names": list(self._recognized_names) if active else [],
                "fps": round(self._fps_ema, 1) if active else 0.0,
                "total_frames": self._total_frames,
                "last_frame_age_s": age,
                "stream_url": "/v1/camera/stream",
                "snapshot_url": "/v1/camera/snapshot",
            }

    def iter_mjpeg(self) -> Iterator[bytes]:
        """Yield continuous MJPEG multipart frames for browsers on the Tailscale link."""
        last_seq = -1
        while True:
            with self._cond:
                if self._latest_seq == last_seq:
                    self._cond.wait(timeout=1.5)
                if self._latest_jpeg is not None and (time.time() - self._last_frame_ts) <= 10.0:
                    frame = self._latest_jpeg
                    last_seq = self._latest_seq
                else:
                    frame = self._build_placeholder()
                    last_seq = self._latest_seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame)).encode("ascii") + b"\r\n\r\n"
                + frame
                + b"\r\n"
            )
            if frame is self._placeholder_jpeg:
                time.sleep(0.5)
