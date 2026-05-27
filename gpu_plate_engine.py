"""
gpu_plate_engine.py
====================
GPU-accelerated batch inference engine for vehicle violation & plate detection.

Consumes vehicle entry messages from RabbitMQ queue1_name, runs YOLO detection
in configurable batches (bike_model / car_model), and publishes structured
results to queue2_name.

Message Schema (input):
    {
        "vehicle_id":    str  (unique),
        "camera_id":     str,
        "vehicle_type":  str  ("motorcycle" | "car" | "truck" | ...),
        "detected_at":   str  (ISO-8601 timestamp),
        "vehicle_crops": list[str]  (file paths to images)
    }

Message Schema (output):
    {
        "vehicle_id":        str,
        "camera_id":         str,
        "vehicle_type":      str,
        "detected_at":       str,
        "best_vehicle_crop": str | null  (file path to highest-confidence crop),
        "plate_crops":       list[str]   (file paths to crops, up to max_plate_crops),
        "violations":        list[str]   (detected violation class names)
    }

Threading model
---------------
* Main thread        : pika consumer loop – sole owner of the INPUT connection.
* BatchAccumulator   : daemon timer threads → _process_batch().
* ThreadPoolExecutor : per-vehicle YOLO inference workers.
* Publisher thread   : sole owner of the OUTPUT connection.
                       Drains self._results_queue and calls basic_publish.

pika.BlockingConnection is NOT thread-safe.  Every connection is owned by
exactly one thread and never shared.
"""

from __future__ import annotations

import base64
import json
import logging
import logging.handlers
import os
import queue
import shutil
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pika
import pika.exceptions
import torch
from PIL import Image
from ultralytics import YOLO

from logger_utils import setup_logging

# ---------------------------------------------------------------------------
# IST timezone constant
# ---------------------------------------------------------------------------
IST = timezone(timedelta(hours=5, minutes=30))

# Detect base directory (works for both script and PyInstaller frozen binary)
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).parent
else:
    BASE_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# Log a single vehicle result to results.log
# ---------------------------------------------------------------------------

def log_result(result: dict) -> None:
    """
    Write a structured result entry to the single log file.
    Followed by 5 newlines as requested.
    """
    # Ordered keys as per system design
    ordered_result = {
        "camera_id":         result.get("camera_id"),
        "vehicle_id":        result.get("vehicle_id"),
        "vehicle_type":      result.get("vehicle_type"),
        "detected_at":       result.get("detected_at"),
        "best_vehicle_crop": result.get("best_vehicle_crop"),
        "best_full_frame":   result.get("best_full_frame"),
        "best_time_crop":    result.get("best_time_crop"),
        "plate_crops":       result.get("plate_crops", []),
        "violations":        result.get("violations", []),
        "logs":              result.get("logs", {}),
    }

    res_log = logging.getLogger("PLATE_ENGINE.RESULT")
    res_log.info("%s\n\n\n\n\n", json.dumps(ordered_result, indent=4))


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
CONFIG_PATH = Path(__file__).parent / "config.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as fh:
        return json.load(fh)


log = logging.getLogger("PLATE_ENGINE")



# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def b64_to_pil(b64_str: str) -> Image.Image:
    """Decode a base-64 string (possibly with data-URI prefix) to a PIL image."""
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    return Image.open(BytesIO(raw)).convert("RGB")


def pil_to_b64(img: Image.Image, fmt: str = "JPEG", quality: int = 85) -> str:
    """Encode a PIL image to a base-64 string."""
    buf = BytesIO()
    img.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def crop_box(img: Image.Image, box: list[float]) -> Image.Image:
    """Crop a PIL image to a xyxy bounding box (float pixels)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    return img.crop((x1, y1, x2, y2))


# ---------------------------------------------------------------------------
# Model manager – loads each model once and keeps it on GPU
# ---------------------------------------------------------------------------

class ModelManager:
    """Thread-safe holder for YOLO models."""

    def __init__(self, cfg: dict) -> None:
        self._log = logging.getLogger("PLATE_ENGINE.MODEL_MANAGER")
        m_cfg = cfg["models"]
        self.device: str = m_cfg.get("device", "cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA not available – falling back to CPU.")
            self.device = "cpu"

        self.conf: float = m_cfg.get("conf", 0.35)
        self.iou: float  = m_cfg.get("iou", 0.45)
        self.imgsz: int  = m_cfg.get("imgsz", 640)

        base = Path(__file__).parent
        self._bike_path = str(base / m_cfg["bike_model"])
        self._car_path  = str(base / m_cfg["car_model"])

        self._log.info("Loading bike model from %s …", self._bike_path)
        self.bike_model: YOLO = YOLO(self._bike_path)
        self.bike_model.to(self.device)   # Strictly FP32 for maximum precision
        # self.bike_model.half()  # Explicitly NOT using half() per user requirement

        self._log.info("Loading car model from %s …", self._car_path)
        self.car_model: YOLO = YOLO(self._car_path)
        self.car_model.to(self.device)   # Strictly FP32 for maximum precision
        # self.car_model.half()  # Explicitly NOT using half() per user requirement

        # Class-name look-ups (index → name)
        self.bike_classes: dict[int, str] = {
            v: k for k, v in cfg["bike_model_classes"].items()
        }
        self.car_classes: dict[int, str] = {
            v: k for k, v in cfg["car_model_classes"].items()
        }

        self.violation_classes: dict[str, list[str]] = cfg.get(
            "violation_classes",
            {"bike": ["no_helmet", "mobile_phone_usage"],
             "car":  ["no_seatbelt", "mobile_phone_usage", "drinking"]},
        )

        self._lock = threading.Lock()   # single-GPU serialisation

    def _model_for(self, vehicle_type: str):
        if vehicle_type.lower() in ("motorcycle", "bike", "motorbike"):
            return self.bike_model, self.bike_classes, "bike"
        return self.car_model, self.car_classes, "car"

    def infer_batch(
        self,
        vehicle_type: str,
        pil_images: list[Image.Image],
    ) -> list[dict]:
        """
        Run YOLO on a batch of PIL images.
        Returns a list of per-image dicts:
            {
                "boxes":       list[list[float]],  # xyxy
                "scores":      list[float],
                "class_ids":   list[int],
                "class_names": list[str],
                "kind":        str,
            }
        """
        model, class_map, kind = self._model_for(vehicle_type)

        with self._lock:
            results = model.predict(
                source=pil_images,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
                stream=False,
            )

        out = []
        for r in results:
            boxes       = r.boxes.xyxy.cpu().numpy().tolist()            if r.boxes is not None else []
            scores      = r.boxes.conf.cpu().numpy().tolist()            if r.boxes is not None else []
            class_ids   = r.boxes.cls.cpu().numpy().astype(int).tolist() if r.boxes is not None else []
            class_names = [class_map.get(c, str(c)) for c in class_ids]
            out.append({
                "boxes":       boxes,
                "scores":      scores,
                "class_ids":   class_ids,
                "class_names": class_names,
                "kind":        kind,
            })
        return out


# ---------------------------------------------------------------------------
# Per-vehicle processing
# ---------------------------------------------------------------------------

def process_vehicle(
    msg: dict,
    model_mgr: ModelManager,
    output_cfg: dict,
    storage_dir: str,
) -> dict:
    """Process a single vehicle entry message end-to-end."""
    camera_id    = msg.get("camera_id", "")
    camera_name  = msg.get("camera_name", "")
    vehicle_id   = msg["vehicle_id"]
    vehicle_type = msg.get("vehicle_type", "car")
    crops_paths  = msg.get("vehicle_crops", [])
    full_frame_paths = msg.get("full_frame_paths", [])
    time_crop_paths  = msg.get("time_crop_paths", [])
    detected_at  = msg.get("detected_at", "")

    plate_fmt       = output_cfg.get("plate_crop_format", "JPEG")
    plate_quality   = output_cfg.get("plate_crop_quality", 85)

    if not crops_paths:
        log.warning("[%s] No vehicle crops – skipping inference.", vehicle_id)
        return _empty_result(camera_id, vehicle_id, vehicle_type, detected_at)

    # Optimization: Load images one-by-one to reduce RAM spikes
    det_results = []
    pil_images: list[Image.Image] = []
    
    for crop_path in crops_paths:
        try:
            with Image.open(crop_path) as img:
                pil_img = img.convert("RGB")
                # Inference per image if batch is 1, otherwise accumulate
                # NOTE: For YOLO batching, we need them all, but let's at least
                # ensure we close the file handles.
                pil_images.append(pil_img)
        except Exception as exc:
            log.warning("[%s] Failed to load crop %s: %s", vehicle_id, crop_path, exc)

    if not pil_images:
        return _empty_result(camera_id, vehicle_id, vehicle_type, detected_at)

    det_results = model_mgr.infer_batch(vehicle_type, pil_images)

    kind = det_results[0]["kind"] if det_results else "car"
    violation_confidences: dict[str, float] = {}
    viol_classes  = model_mgr.violation_classes.get(kind, [])

    image_best_score: list[float] = []
    all_plate_detections: list[tuple[float, Image.Image]] = []

    for img, det in zip(pil_images, det_results):
        img_max_score = 0.0

        for box, score, name in zip(det["boxes"], det["scores"], det["class_names"]):
            if score > img_max_score:
                img_max_score = score

            if name == "plate":
                try:
                    all_plate_detections.append((score, crop_box(img, box)))
                except Exception as exc:
                    log.debug("[%s] Plate crop failed: %s", vehicle_id, exc)

            # --- Violation Detection ---
            SYNTHETIC_VIOLATIONS = {"triples"}
            if name in viol_classes and name not in SYNTHETIC_VIOLATIONS:
                # Keep highest confidence found in batch
                violation_confidences[name] = max(violation_confidences.get(name, 0.0), float(score))

        # --- Synthetic: Triples (3+ riders) ---
        if "triples" in viol_classes:
            riders = [(s, n) for s, n in zip(det["scores"], det["class_names"]) if n in ("helmet", "no_helmet")]
            if len(riders) >= 3:
                # Use max confidence of riders as violation confidence
                max_rider_conf = max(float(r[0]) for r in riders)
                violation_confidences["triples"] = max(violation_confidences.get("triples", 0.0), max_rider_conf)

        image_best_score.append(img_max_score)

    best_idx = int(np.argmax(image_best_score)) if image_best_score else 0
    best_vehicle_path = crops_paths[best_idx]
    best_full_frame = full_frame_paths[best_idx] if best_idx < len(full_frame_paths) else None
    best_time_crop = time_crop_paths[best_idx] if best_idx < len(time_crop_paths) else None

    if crops_paths:
        base_dir = Path(crops_paths[0]).parent
    else:
        base_dir = Path(storage_dir) / vehicle_id
        base_dir.mkdir(parents=True, exist_ok=True)

    all_plate_detections.sort(key=lambda x: x[0], reverse=True)
    plate_crops_paths = []
    # Save ALL plates – no min or max limit per user requirement
    for i, (_, crop) in enumerate(all_plate_detections, start=1):
        crop_path = str(base_dir / f"plate_{i}.jpg")
        crop.save(crop_path, format=plate_fmt, quality=plate_quality)
        plate_crops_paths.append(crop_path)
    
    # Build the standardized logs object with inheritance
    input_logs = msg.get("logs", {})
    
    # Internal float-based timing for accuracy
    ts_recv = msg.get("_internal_received_at_ts", time.time())
    ts_send = time.time()
    
    # Calculate processing duration using float math
    duration_ms = int((ts_send - ts_recv) * 1000)
    
    # Standardised strings for traceability (matching streamer precision)
    received_at_str = _ist_str(datetime.fromtimestamp(ts_recv, tz=IST))
    send_at_str     = _ist_now_str()

    new_logs = dict(input_logs)
    new_logs["gpu_plate_engine"] = {
        "exact_received_time":    received_at_str,
        "exact_send_time":        send_at_str,
        "processing_duration_ms": duration_ms,
    }

    return {
        "camera_id":         camera_id,
        "vehicle_id":        vehicle_id,
        "vehicle_type":      vehicle_type,
        "detected_at":       detected_at,
        "best_vehicle_crop": best_vehicle_path,
        "best_full_frame":   best_full_frame,
        "best_time_crop":    best_time_crop,
        "plate_crops":       plate_crops_paths,
        "violations":        violation_confidences,
        "logs":              new_logs,
    }


def _empty_result(camera_id: str, vehicle_id: str, vehicle_type: str, detected_at: str) -> dict:
    return {
        "vehicle_id":        vehicle_id,
        "camera_id":         camera_id,
        "vehicle_type":      vehicle_type,
        "detected_at":       detected_at,
        "best_vehicle_crop": None,
        "best_full_frame":   None,
        "best_time_crop":    None,
        "plate_crops":       [],
        "violations":        [],
    }


# ---------------------------------------------------------------------------
# Timing Helpers (Synchronised with streamer.py)
# ---------------------------------------------------------------------------

def _ist_now() -> datetime:
    return datetime.now(IST)

def _ist_str(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"

def _ist_now_str() -> str:
    return _ist_str(_ist_now())

class BatchAccumulator:
    """
    Thread-safe accumulator that groups incoming messages into batches,
    flushing when either max_batch_size or batch_timeout_seconds is reached.
    """

    def __init__(self, max_size: int, timeout: float, flush_callback) -> None:
        self._max_size = max_size
        self._timeout  = timeout
        self._flush_cb = flush_callback
        self._lock     = threading.Lock()
        self._batch: list[tuple[dict, Any]] = []
        self._timer: threading.Timer | None = None
        self._start_timer()
        # Use a dedicated thread from the global pool or a small flush pool 
        # to prevent explosion.
        self._flush_executor = ThreadPoolExecutor(max_workers=4)

    def add(self, msg: dict, delivery_tag: Any) -> None:
        with self._lock:
            self._batch.append((msg, delivery_tag))
            if len(self._batch) >= self._max_size:
                self._flush_locked()

    def _start_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(self._timeout, self._timer_flush)
        self._timer.daemon = True
        self._timer.start()

    def _timer_flush(self) -> None:
        with self._lock:
            if self._batch:
                self._flush_locked()
            self._start_timer()

    def _flush_locked(self) -> None:
        """Must be called with self._lock held."""
        if not self._batch:
            return
        batch, self._batch = self._batch, []
        self._start_timer()
        # Safer flush via executor
        self._flush_executor.submit(self._flush_cb, batch)

    def stop(self) -> None:
        if self._timer:
            self._timer.cancel()
        self._flush_executor.shutdown(wait=True)
        with self._lock:
            if self._batch:
                self._flush_locked()


# ---------------------------------------------------------------------------
# RabbitMQ connection factory
# ---------------------------------------------------------------------------

def make_connection(rmq_cfg: dict) -> pika.BlockingConnection:
    creds = pika.PlainCredentials(rmq_cfg["username"], rmq_cfg["password"])
    params = pika.ConnectionParameters(
        host=rmq_cfg["host"],
        port=rmq_cfg["port"],
        credentials=creds,
        heartbeat=600,
        blocked_connection_timeout=300,
    )
    return pika.BlockingConnection(params)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def _get_ordinal(n: int) -> str:
    """Return number as ordinal string (e.g., 1st, 2nd, 3rd, 4th)."""
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"

class GPUPlateEngine:
    """
    Main engine: consumes queue1_name, batches, infers, publishes to queue2_name.
    """

    def __init__(self, cfg: dict) -> None:
        self.cfg        = cfg
        self.rmq_cfg    = cfg["rabbitmq"]
        # Strictly use gpu_plate_engine top-level key
        eng_cfg         = cfg["gpu_plate_engine"]
        self.batch_cfg  = eng_cfg["batch_processing"]
        self.output_cfg = eng_cfg.get("output", {})
        self.storage_dir = cfg.get("event_storage_dir", "/tmp/itms_events")

        self._log = logging.getLogger("PLATE_ENGINE")
        self._log.info("Initialising model manager …")
        import gc
        self.model_mgr = ModelManager(eng_cfg)

        self.executor = ThreadPoolExecutor(
            max_workers=self.batch_cfg.get("num_workers", 2),
            thread_name_prefix="plate_worker",
        )

        # Thread-safe hand-off queues (no pika object crosses thread boundaries)
        self._results_queue: queue.Queue = queue.Queue()  # inference → publisher
        self._ack_queue:     queue.Queue = queue.Queue()  # workers   → consumer loop
        self._nack_queue:    queue.Queue = queue.Queue()  # workers   → consumer loop

        self._running = True
        self._published_count = 0
        signal.signal(signal.SIGINT,  self._handle_stop)
        signal.signal(signal.SIGTERM, self._handle_stop)

    # ------------------------------------------------------------------
    def _handle_stop(self, *_):
        self._log.info("Shutdown signal received – stopping.")
        self._running = False

    def check_rotation(self) -> None: pass

    # ------------------------------------------------------------------
    # Publisher thread – the ONLY thread that touches the OUTPUT connection
    # ------------------------------------------------------------------
    def _publisher_thread(self) -> None:
        reconnect_delay = self.rmq_cfg.get("reconnect_delay_seconds", 5)
        _log = logging.getLogger("PLATE_ENGINE.RabbitMQ")
        conn    = None
        channel = None

        def ensure_connected():
            nonlocal conn, channel
            if conn is None or conn.is_closed:
                _log.info("Connecting to RabbitMQ …")
                conn    = make_connection(self.rmq_cfg)
                channel = conn.channel()
                channel.queue_declare(
                    queue=self.rmq_cfg["queue2_name"], durable=True
                )
                _log.info("Ready → '%s'", self.rmq_cfg["queue2_name"])
            return channel

        while self._running or not self._results_queue.empty():
            try:
                result = self._results_queue.get(timeout=0.5)
            except queue.Empty:
                # Keep heartbeat alive
                if conn and conn.is_open:
                    try:
                        conn.process_data_events(time_limit=0)
                    except Exception:
                        conn = None
                continue

            if result is None:      # sentinel – time to exit
                break

            for attempt in range(5):
                try:
                    ch = ensure_connected()
                    ch.basic_publish(
                        exchange="",
                        routing_key=self.rmq_cfg["queue2_name"],
                        body=json.dumps(result).encode("utf-8"),
                        properties=pika.BasicProperties(
                            delivery_mode=2,
                            content_type="application/json",
                        ),
                    )

                    # Standard Result Logging
                    res_logger = logging.getLogger("PLATE_ENGINE.RESULT")
                    res_logger.info(json.dumps(result, indent=4), extra={"ctx": "RabbitMQ"})
                    logging.getLogger("PLATE_ENGINE").info("\n\n\n\n\n")
                    
                    break
                except Exception as exc:
                    _log.error("Attempt %d failed: %s", attempt + 1, exc)
                    conn = None     # force reconnect
                    time.sleep(reconnect_delay)
            else:
                _log.error("Gave up on vehicle_id=%s",
                          result.get("vehicle_id"))

        if conn and conn.is_open:
            try:
                conn.close()
            except Exception:
                pass
        _log.info("Thread exiting.")

    # ------------------------------------------------------------------
    # Batch processor – runs in BatchAccumulator daemon threads
    # ------------------------------------------------------------------
    def _process_batch(self, batch: list[tuple[dict, Any]]) -> None:
        _log = logging.getLogger("PLATE_ENGINE.PROCESSOR")
        _log.info("Processing batch of %d message(s) …", len(batch))
        t0 = time.perf_counter()

        msgs, tags = zip(*batch)
        futures = [
            self.executor.submit(process_vehicle, msg, self.model_mgr, self.output_cfg, self.storage_dir)
            for msg in msgs
        ]

        for future, tag in zip(futures, tags):
            try:
                result = future.result(timeout=120)
                self._results_queue.put(result)   # ← hand off; publisher thread publishes
                self._ack_queue.put(tag)
            except Exception as exc:
                _log.error("Error processing vehicle: %s", exc, exc_info=True)
                self._nack_queue.put(tag)

        _log.info("Batch of %d done in %.2fs.", len(batch), time.perf_counter() - t0)
        
        # Independent cache clearing after potentially heavy GPU utilization
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Main consumer loop – sole owner of the INPUT connection
    # ------------------------------------------------------------------
    def run(self) -> None:
        reconnect_delay = self.rmq_cfg.get("reconnect_delay_seconds", 5)
        _log = logging.getLogger("PLATE_ENGINE.CONSUMER")

        # Start dedicated publisher thread before entering the consumer loop
        pub_thread = threading.Thread(
            target=self._publisher_thread, name="publisher", daemon=True
        )
        pub_thread.start()

        while self._running:
            try:
                _log.info("Connecting to RabbitMQ at %s:%s …",
                         self.rmq_cfg["host"], self.rmq_cfg["port"])
                conn    = make_connection(self.rmq_cfg)
                channel = conn.channel()

                channel.queue_declare(queue=self.rmq_cfg["queue1_name"],  durable=True)
                channel.queue_declare(queue=self.rmq_cfg["queue2_name"], durable=True)
                channel.basic_qos(prefetch_count=self.rmq_cfg.get("prefetch_count", 32))

                accumulator = BatchAccumulator(
                    max_size=self.batch_cfg.get("max_batch_size", 16),
                    timeout=self.batch_cfg.get("accumulate_sec", 0.1),
                    flush_callback=self._process_batch,
                )

                def on_message(ch, method, _props, body):
                    try:
                        msg = json.loads(body)
                        # Capture internal arrival time for standard logging (float for precision)
                        msg["_internal_received_at_ts"] = time.time()
                    except json.JSONDecodeError as exc:
                        _log.error("Invalid JSON in message: %s", exc)
                        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
                        return
                    accumulator.add(msg, method.delivery_tag)

                channel.basic_consume(
                    queue=self.rmq_cfg["queue1_name"],
                    on_message_callback=on_message,
                    auto_ack=False,
                )

                _log.info("Listening on queue '%s' …", self.rmq_cfg["queue1_name"])

                while self._running:
                    self.check_rotation()
                    conn.process_data_events(time_limit=0.5)

                    # Drain ACK/NACK queues – must stay on THIS thread (pika rule)
                    while True:
                        try:
                            channel.basic_ack(
                                delivery_tag=self._ack_queue.get_nowait()
                            )
                        except queue.Empty:
                            break

                    while True:
                        try:
                            channel.basic_nack(
                                delivery_tag=self._nack_queue.get_nowait(),
                                requeue=True,
                            )
                        except queue.Empty:
                            break

                accumulator.stop()
                conn.close()

            except (pika.exceptions.AMQPConnectionError,
                    pika.exceptions.AMQPChannelError) as exc:
                _log.error("RabbitMQ connection error: %s – retrying in %ds …",
                          exc, reconnect_delay)
                time.sleep(reconnect_delay)
            except Exception as exc:
                _log.error("Unexpected error: %s – retrying in %ds …",
                          exc, reconnect_delay, exc_info=True)
                time.sleep(reconnect_delay)

        _log.info("Engine stopped. Draining publisher …")
        self._results_queue.put(None)   # sentinel: tells publisher thread to exit
        pub_thread.join(timeout=30)
        self.executor.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        conf = load_config()
        worker_id = os.environ.get("WORKER_ID", "")
        setup_logging(conf, "PLATE_ENGINE", worker_id)

        engine = GPUPlateEngine(conf)
        engine.run()
    except KeyboardInterrupt:
        logging.getLogger("PLATE_ENGINE").info("Shutdown requested via Ctrl+C")
    except Exception as e:
        logging.getLogger("PLATE_ENGINE").error("Fatal crash: %s", e, exc_info=True)
        sys.exit(1)
