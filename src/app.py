#!/usr/bin/env python3
"""Локальный прототип: USB/webcam или Picamera2 -> YOLO -> аудио."""
from __future__ import annotations
import argparse, queue, subprocess, threading, time
from pathlib import Path
import cv2
import yaml
from ultralytics import YOLO

AUDIO: queue.Queue[str | None] = queue.Queue(maxsize=4)

def audio_worker() -> None:
    while True:
        text = AUDIO.get()
        try:
            if text is None:
                return
            subprocess.run(["espeak-ng", "-v", "ru", text], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            AUDIO.task_done()

def side(x: float, width: int) -> str:
    if x < width / 3: return "слева"
    if x > width * 2 / 3: return "справа"
    return "по центру"

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/device.yaml")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--camera", choices=["auto", "webcam", "picamera"], default="auto",
                    help="auto выбирает USB-вебкамеру на ноутбуке, Picamera2 на Raspberry Pi")
    ap.add_argument("--camera-index", type=int, default=0)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    model_path = root / cfg["model"]
    # Для .pt сохраняем скачанную модель в models/, а не в домашний кэш.
    # NCNN-каталог, напротив, должен существовать заранее.
    if str(model_path).endswith("_model") and not model_path.exists():
        raise SystemExit(f"NCNN-модель не найдена: {model_path}")
    if not model_path.exists() and model_path.suffix == ".pt":
        model_path.parent.mkdir(parents=True, exist_ok=True)
        import os
        os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".yolo"))
        import urllib.request
        url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
        print(f"Скачиваю модель в {model_path} ...")
        try:
            urllib.request.urlretrieve(url, model_path)
        except Exception as exc:
            raise SystemExit(f"Не удалось скачать модель: {exc}") from exc
        
    model = YOLO(str(model_path))
    use_picamera = args.camera == "picamera"
    if args.camera == "auto":
        try:
            from picamera2 import Picamera2  # type: ignore
            use_picamera = True
        except ImportError:
            use_picamera = False
    if use_picamera:
        try:
            from picamera2 import Picamera2  # type: ignore
        except ImportError as exc:
            raise SystemExit("Для Picamera2 установите python3-picamera2 или запустите --camera webcam") from exc
        camera = Picamera2()
        camera.configure(camera.create_video_configuration(main={"size": (cfg["camera_width"], cfg["camera_height"]), "format": "RGB888"}, buffer_count=4))
        camera.start(); time.sleep(1)
    else:
        camera = cv2.VideoCapture(args.camera_index)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera_width"])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera_height"])
        if not camera.isOpened():
            raise SystemExit(f"Не удалось открыть веб-камеру с индексом {args.camera_index}")
    threading.Thread(target=audio_worker, daemon=True).start()
    last: dict[tuple[str, int], float] = {}
    frame_no = detections = 0; started = time.monotonic(); last_report = started
    skip = max(1, int(cfg.get("frame_skip", 2)))
    try:
        while True:
            if use_picamera:
                frame = camera.capture_array()
            else:
                ok, bgr = camera.read()
                if not ok: continue
                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame_no += 1
            if frame_no % skip: continue
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=int(cfg["imgsz"]), conf=float(cfg["confidence"]), verbose=False)[0]
            now = time.monotonic(); detections += 1
            boxes = result.boxes
            people = []
            if boxes is not None:
                for i, box in enumerate(boxes):
                    cls_id = int(box.cls[0]); name = str(model.names[cls_id])
                    xyxy = box.xyxy[0].tolist(); center = (xyxy[0] + xyxy[2]) / 2
                    track_id = int(box.id[0]) if box.id is not None else i
                    if name == "person": people.append((xyxy[2]-xyxy[0], center, track_id))
                    if name in {"person", "car", "bus", "truck", "bicycle", "motorcycle", "traffic light"}:
                        key = (name, track_id)
                        if now - last.get(key, 0) >= float(cfg.get("cooldown_s", 3)):
                            label = "человек" if name == "person" else name
                            msg = f"{label}, {side(center, frame.shape[1])}"
                            if not AUDIO.full(): AUDIO.put_nowait(msg)
                            last[key] = now
                    if not args.headless and not cfg.get("headless", False):
                        cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0, 220, 0), 2)
            if len(people) >= 3 and now - last_report > float(cfg.get("cooldown_s", 3)):
                if not AUDIO.full(): AUDIO.put_nowait(f"Впереди как минимум {min(3, len(people))} человека")
                last_report = now
            if now - started >= 5:
                print(f"detector_fps={detections/(now-started):.1f}; people={len(people)}")
                started = now; detections = 0
            if not args.headless and not cfg.get("headless", False):
                cv2.imshow("glasses", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) == 27: break
    except KeyboardInterrupt:
        pass
    finally:
        if use_picamera: camera.stop()
        else: camera.release()
        cv2.destroyAllWindows()
        if not AUDIO.full(): AUDIO.put_nowait(None)
    return 0

if __name__ == "__main__": raise SystemExit(main())
