import json
import time
import uuid
import cv2
import pika
import logging
import shutil
import sys
import torch
import gc
import numpy as np
from datetime import datetime, timedelta, timezone
from pathlib import Path
from ultralytics import YOLO
from tools.iou_tracker import HighwayTracker


# ========================== LIGHTWEIGHT DETECTIONS ==========================
class Detections:
    """Minimal drop-in for sv.Detections — holds xyxy, class_id, tracker_id."""
    def __init__(self, xyxy: np.ndarray, class_id: np.ndarray, conf: np.ndarray | None = None):
        self.xyxy      = xyxy
        self.class_id  = class_id
        self.conf      = conf
        self.tracker_id: np.ndarray | None = None

    def __len__(self):  return len(self.xyxy)

    def __getitem__(self, mask):
        d = Detections(
            self.xyxy[mask],
            self.class_id[mask],
            self.conf[mask] if self.conf is not None else None,
        )
        if self.tracker_id is not None:
            d.tracker_id = self.tracker_id[mask]
        return d

    @staticmethod
    def from_ultralytics(result) -> "Detections":
        """Extract boxes from an Ultralytics result without supervision."""
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return Detections(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,),   dtype=np.int32),
                np.empty((0,),   dtype=np.float32),
            )
        xyxy     = boxes.xyxy.cpu().numpy().astype(np.float32)
        class_id = boxes.cls.cpu().numpy().astype(np.int32)
        conf     = boxes.conf.cpu().numpy().astype(np.float32)
        return Detections(xyxy, class_id, conf)

import os
from logger_utils import setup_logging

# ========================== IST LOGGER / WRAPPER ==========================
_IST = timezone(timedelta(hours=5, minutes=30))

class StreamerLogger:
    def __init__(self, full_config, component="STREAMER", filename_base=None):
        worker_id = filename_base.split('-', 1)[1] if filename_base and '-' in filename_base else ""
        setup_logging(full_config, component, worker_id)
        self.logger = logging.getLogger(component)
        
    def check_rotation(self): pass # Handled by background worker

    def info(self, msg, ctx="System"): self.logger.info(msg)
    def warning(self, msg, ctx="System"): self.logger.warning(msg)
    def error(self, msg, ctx="System"): self.logger.error(msg)

# ========================== STREAMER ==========================
class Streamer:
    def __init__(self, shared_config_path="config.json"):
        # ── Load shared config (rabbitmq, minio, models) ──────────
        with open(shared_config_path, "r") as f:
            self.full_config = json.load(f)

        # ── Start with base streamer config ──
        self.config = self.full_config.get("streamer", {}).copy()

        # ── Load and MERGE per-camera config ──
        camera_config_path = os.environ.get("CAMERA_CONFIG")
        cam_name = os.environ.get("CAMERA_NAME")

        if not camera_config_path and cam_name:
            # Try to resolve CAMERA_NAME to a file in /app/cameras or ./cameras
            for base in ["/app/cameras", "cameras"]:
                p = Path(base) / f"{cam_name}.json"
                if p.exists():
                    camera_config_path = str(p)
                    break

        if camera_config_path and os.path.exists(camera_config_path):
            with open(camera_config_path, "r") as f:
                cam_specific_config = json.load(f)
                # MERGE: Override base configuration with camera-specific values
                self.config.update(cam_specific_config)
                self.logger = StreamerLogger(self.full_config, component="STREAMER", filename_base=f"streamer-{cam_name or 'unknown'}")
                self.logger.info(f"Loaded and merged camera config: {camera_config_path}")
        else:
            self.logger = StreamerLogger(self.full_config, component="STREAMER", filename_base=f"streamer-{cam_name or 'c1'}")


        self.camera_id   = self.config["camera_id"]
        self.camera_name = self.config.get("camera_name", "c1")
        
        self.rtsp_url       = self.config["rtsp_url"]
        self.show_video     = self.config.get("show_video", True)
        self.draw_inference = self.config.get("draw_inference", True)
        self.frame_skip     = self.config.get("frame_skip", 2)
        self.reconnect_sec  = self.config.get("reconnect_interval_sec", 2)

        self.display_width  = 800
        self.display_height = 600
        # Drawing handled by _draw_detections() via pure OpenCV

        vm = self.config["vehicle_model"]
        device = vm.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = YOLO(vm["model_path"])
        self.model.to(device)
        self.allowed_classes = vm.get("vehicle_classes") or vm.get("classes", {})
        self.class_indices = list(self.allowed_classes.values()) if isinstance(self.allowed_classes, dict) else []

        # Initialize Highway-Optimized Tracker (Refactored)
        tr_cfg = self.config.get("tracker", {})
        self.tracker = HighwayTracker(
            max_age=tr_cfg.get("TRACKER_MAX_AGE", 15),
            iou_threshold=tr_cfg.get("IOU_THRESHOLD", 0.3),
            min_hits=tr_cfg.get("MIN_HITS", 3),
            strict_class_matching=tr_cfg.get("STRICT_CLASS_MATCHING", True)
        )
        
        vc = self.config["vehicle_crop"]
        self.max_crops       = vc.get("max_crops_per_vehicle", 10)
        self.min_crop_w      = vc.get("min_crop_width", 80)
        self.min_crop_h      = vc.get("min_crop_height", 80)
        self.publish_timeout = vc.get("publish_timeout_sec", 2)
        self.padding         = vc.get("crop_padding", {})
        self.min_tracking_frames = self.config.get("min_tracking_frames", 2)
        
        # --- ROI Setup ---
        self.roi_polygon = None
        if self.config.get("roi_enabled", False):
            rel_points = self.config.get("roi_points", [])
            if rel_points:
                self.roi_relative = np.array(rel_points, dtype=np.float32)
                self.logger.info(f"ROI Loaded: {len(rel_points)} points", ctx="System")
            else:
                self.roi_relative = None
        else:
            self.roi_relative = None

        self.roi_absolute = None
        if self.roi_relative is not None:
            if hasattr(self, 'h') and hasattr(self, 'w'):
                x1 = int(self.w * self.roi_relative[0])
                y1 = int(self.h * self.roi_relative[1])
                x2 = int(self.w * self.roi_relative[2])
                y2 = int(self.h * self.roi_relative[3])
                self.roi_absolute = [x1, y1, x2, y2]
        else:
            self.roi_absolute = None

        self.storage_dir = Path(self.full_config.get("event_storage_dir", "/tmp/itms_events"))
        
        toggles = self.full_config.get("output_toggles", {})
        self.send_full_frames = toggles.get("send_full_frames", True)
        self.send_time_crop = toggles.get("send_time_crop", True)
        self.time_crop_relative_box = toggles.get("time_crop_relative_box", [0.8, 0.0, 1.0, 0.08])
        
        self.vehicles: dict = {}
        self.connection = None
        self.channel = None
        self._setup_rabbitmq()
        self.logger.info(f"Streamer ready | camera={self.camera_id}")

    def _setup_rabbitmq(self):
        try:
            rmq = self.full_config.get("rabbitmq")
            self.queue_name = rmq["queue1_name"]
            creds = pika.PlainCredentials(rmq["username"], rmq["password"])
            self.connection = pika.BlockingConnection(
                pika.ConnectionParameters(host=rmq["host"], port=rmq["port"], credentials=creds, heartbeat=60)
            )
            self.channel = self.connection.channel()
            self.channel.confirm_delivery()
            self.channel.queue_declare(queue=self.queue_name, durable=True)
            self.logger.info(f"Connected to RabbitMQ | queue={self.queue_name}", ctx="RabbitMQ")
        except Exception as e:
            self.logger.error(f"RabbitMQ connection failed: {e}", ctx="RabbitMQ")

    def _ensure_rabbitmq(self):
        if not self.connection or self.connection.is_closed or self.channel.is_closed:
            self.logger.warning("Reconnecting RabbitMQ...", ctx="RabbitMQ")
            self._setup_rabbitmq()

    @staticmethod
    def _ist_now() -> datetime: return datetime.now(_IST)

    @staticmethod
    def _ist_str(dt: datetime) -> str:
        return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"

    def _is_in_roi(self, xyxy, frame_w, frame_h):
        """Check if bottom-center of box is inside ROI polygon."""
        if self.roi_relative is None:
            return True
        
        # Lazy initialization of pixel-based polygon
        if self.roi_polygon is None:
            self.roi_polygon = (self.roi_relative * np.array([frame_w, frame_h])).astype(np.int32)

        x1, y1, x2, y2 = xyxy
        cx = int((x1 + x2) / 2)
        cy = int(y2) # Bottom center
        
        res = cv2.pointPolygonTest(self.roi_polygon, (cx, cy), False)
        return res >= 0

    def _get_square_crop(self, frame, xyxy, v_type):
        """
        Extracts a neat square crop centered on the vehicle.
        Applies extra top padding for motorcycles to capture helmets.
        """
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = xyxy
        vw, vh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

        pad = self.padding
        # Base padding factors
        pl, pr = pad.get('pad_left', 100), pad.get('pad_right', 100)
        pb = pad.get('pad_bottom', 100)
        pt = pad.get('motorcycle_pad_top', 250) if v_type == 'motorcycle' else pad.get('pad_top', 150)

        # 1. Determine required width and height including padding
        target_w = vw + pl + pr
        target_h = vh + pt + pb

        # 2. To make it a "neat square", take the maximum dimension
        side = max(target_w, target_h)

        # 3. Calculate crop bounds centered on vehicle, but shifted for top/bottom padding bias
        # For motorcycles, we want the center of the crop to be higher than the center of the bike
        # Shift CY upwards by (pt - pb)/2 to account for bias
        bias_shift = (pt - pb) / 2
        crop_cy = cy - bias_shift

        x1_c = int(cx - side / 2)
        x2_c = int(cx + side / 2)
        y1_c = int(crop_cy - side / 2)
        y2_c = int(crop_cy + side / 2)

        # 4. Handle frame boundaries (Constrained Shift)
        # If x1_c < 0, shift the whole window right
        if x1_c < 0:
            x2_c -= x1_c
            x1_c = 0
        if x2_c > fw:
            x1_c -= (x2_c - fw)
            x2_c = fw
        if y1_c < 0:
            y2_c -= y1_c
            y1_c = 0
        if y2_c > fh:
            y1_c -= (y2_c - fh)
            y2_c = fh

        # 5. Final safety check and crop
        x1_c, y1_c, x2_c, y2_c = max(0, x1_c), max(0, y1_c), min(fw, x2_c), min(fh, y2_c)
        return frame[y1_c:y2_c, x1_c:x2_c]

    def _publish_vehicle(self, info: dict, reason: str):
        if info.get("published") or not info["crop_paths"]: return
        info["published"] = True
        
        send_time = self._ist_now()
        duration_ms = int((send_time - info["detected_at"]).total_seconds() * 1000)
        
        payload = {
            "vehicle_id": info["vehicle_id"],
            "camera_id": self.camera_id,
            "vehicle_type": info["vehicle_type"],
            "detected_at": self._ist_str(info["detected_at"]),
            "vehicle_crops": info["crop_paths"],
            "full_frame_paths": info.get("full_frame_paths", []),
            "time_crop_paths": info.get("time_crop_paths", []),
            "logs": {
                "streamer": {
                    "exact_detected_time": self._ist_str(info["detected_at"]),
                    "exact_send_time": self._ist_str(send_time),
                    "processing_duration_ms": duration_ms
                }
            }
        }
        
        self.logger.info(f"[Payload] {info['vehicle_id']} → {self.queue_name}  [crops={len(info['crop_paths'])}, reason={reason}]", ctx="RabbitMQ")
        self.logger.info(json.dumps(payload, indent=4), ctx="RabbitMQ")

        try:
            self._ensure_rabbitmq()
            if self.channel and self.channel.is_open:
                # Explicitly encode body and use mandatory for better tracking
                success = self.channel.basic_publish(
                    exchange="", 
                    routing_key=self.queue_name, 
                    body=json.dumps(payload).encode('utf-8'),
                    mandatory=True,
                    properties=pika.BasicProperties(
                        delivery_mode=2, 
                        content_type="application/json"
                    )
                )
                if success is not False:  # True or None (if confirm wait is weird)
                    self.logger.info(f"[Published] {info['vehicle_id']} | duration={duration_ms}ms", ctx="RabbitMQ")
                    self.logger.info("\n\n\n\n\n", ctx="RabbitMQ")
                else:
                    self.logger.error(f"Publish NACKed for {info['vehicle_id']}", ctx="RabbitMQ")
            
            # Independent memory cleanup
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        except Exception as e:
            self.logger.error(f"Publish error: {e}", ctx="RabbitMQ")

    def _flush_stale_vehicles(self):
        now = self._ist_now()
        to_remove = [tid for tid, info in self.vehicles.items() if (now - info["last_seen"]).total_seconds() >= self.publish_timeout]
        for tid in to_remove:
            self._publish_vehicle(self.vehicles.pop(tid), reason="timeout")

    # ------------------------------------------------------------------
    # Pure-OpenCV annotation (no supervision dependency)
    # ------------------------------------------------------------------
    def _draw_detections(self, frame: np.ndarray, detections: "Detections") -> np.ndarray:
        """Draw bounding boxes + 'vehicle_id | class_name' labels using cv2 only."""
        if len(detections) == 0:
            return frame

        FONT       = cv2.FONT_HERSHEY_SIMPLEX
        FONT_SCALE = 0.55
        THICKNESS  = 1
        BOX_COLOR  = (0, 220, 0)        # green
        TXT_COLOR  = (0, 0, 0)          # black on green pill
        PAD        = 4                  # pixels of padding inside label pill

        for i in range(len(detections)):
            x1, y1, x2, y2 = map(int, detections.xyxy[i])
            cls_id   = int(detections.class_id[i])
            cls_name = self.model.names[cls_id]

            # Build label text: e.g. "car 1", "truck 34"
            if detections.tracker_id is not None:
                tid_int = int(detections.tracker_id[i])
                if tid_int <= 0: continue  # Skip drawing unconfirmed/lost tracks
                tid = str(tid_int)
                label = f"{cls_name} {tid}"
            else:
                continue # Skip if no tracking ID available in draw mode

            # --- Bounding box ---
            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

            # --- Label pill above box ---
            (tw, th), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, THICKNESS)
            pill_y1 = max(y1 - th - 2 * PAD - baseline, 0)
            pill_y2 = max(y1, th + 2 * PAD + baseline)
            cv2.rectangle(frame, (x1, pill_y1), (x1 + tw + 2 * PAD, pill_y2), BOX_COLOR, cv2.FILLED)
            cv2.putText(frame, label,
                        (x1 + PAD, pill_y2 - PAD - baseline),
                        FONT, FONT_SCALE, TXT_COLOR, THICKNESS, cv2.LINE_AA)

        return frame

    def run(self):
        cap = cv2.VideoCapture(self.rtsp_url)
        frame_count = 0
        try:
            while True:
                self.logger.check_rotation()
                ret, frame = cap.read()
                if not ret:
                    self.logger.warning("Reconnecting stream...", ctx="Stream")
                    cap.release()
                    time.sleep(self.reconnect_sec)
                    cap = cv2.VideoCapture(self.rtsp_url)
                    continue

                frame_count += 1
                if frame_count % self.frame_skip != 0: continue

                # Optimization: Use predict() instead of track() for custom lightweight tracking
                vm_cfg = self.config.get("vehicle_model", {})
                results = self.model.predict(
                    frame, 
                    verbose=False, 
                    classes=self.class_indices,
                    conf=vm_cfg.get("conf", 0.25),
                    iou=vm_cfg.get("iou", 0.7)
                )[0]
                detections = Detections.from_ultralytics(results)

                # Custom lightweight tracking
                if len(detections) > 0:
                    t_ids = self.tracker.update(detections.xyxy, detections.class_id)
                    detections.tracker_id = t_ids

                # --- ROI Filtering ---
                if self.roi_relative is not None and len(detections) > 0:
                    h, w = frame.shape[:2]
                    mask = np.array([self._is_in_roi(det, w, h) for det in detections.xyxy])
                    detections = detections[mask]

                if detections.tracker_id is not None:
                    # Only process detections with a valid confirmed track (ID > 0)
                    mask = detections.tracker_id > 0
                    detections = detections[mask]

                    for i in range(len(detections)):
                        tid = str(detections.tracker_id[i])
                        xyxy = detections.xyxy[i]
                        cls_id = detections.class_id[i]
                        v_type = self.model.names[int(cls_id)]

                        if tid not in self.vehicles:
                            v_id = f"VA-ENT-{datetime.now(_IST).strftime('%Y%m%d')}-{uuid.uuid4()}"
                            self.vehicles[tid] = {
                                "vehicle_id": v_id,
                                "vehicle_type": v_type,
                                "detected_at": self._ist_now(),
                                "last_seen": self._ist_now(),
                                "crop_paths": [],
                                "full_frame_paths": [],
                                "time_crop_paths": [],
                                "frames_tracked": 0
                            }
                            self.logger.info(f"[New Vehicle] {v_id} | type={v_type} | camera={self.camera_id} | detected_at={self._ist_str(self.vehicles[tid]['detected_at'])}", ctx="Detection")
                        
                        v_info = self.vehicles[tid]
                        v_info["last_seen"] = self._ist_now()
                        v_info["frames_tracked"] += 1

                        if v_info["frames_tracked"] >= self.min_tracking_frames and len(v_info["crop_paths"]) < self.max_crops:
                            crop_img = self._get_square_crop(frame, xyxy, v_type)
                            
                            if crop_img.size > 0:
                                v_dir = self.storage_dir / v_info["vehicle_id"]
                                v_dir.mkdir(parents=True, exist_ok=True)
                                c_path = v_dir / f"vehicle_{len(v_info['crop_paths']) + 1}.jpg"
                                if cv2.imwrite(str(c_path), crop_img):
                                    v_info["crop_paths"].append(str(c_path))
                                    if self.send_full_frames:
                                        f_path = v_dir / f"full_frame_{len(v_info['crop_paths'])}.jpg"
                                        cv2.imwrite(str(f_path), frame)
                                        v_info["full_frame_paths"].append(str(f_path))
                                    if self.send_time_crop:
                                        h, w = frame.shape[:2]
                                        rx1, ry1, rx2, ry2 = self.time_crop_relative_box
                                        x1, y1 = max(0, int(w * rx1)), max(0, int(h * ry1))
                                        x2, y2 = min(w, int(w * rx2)), min(h, int(h * ry2))
                                        t_path = v_dir / f"time_crop_{len(v_info['crop_paths'])}.jpg"
                                        cv2.imwrite(str(t_path), frame[y1:y2, x1:x2])
                                        v_info["time_crop_paths"].append(str(t_path))

                        if len(v_info["crop_paths"]) >= self.max_crops:
                            self._publish_vehicle(self.vehicles.pop(tid), reason="max_crops")

                self._flush_stale_vehicles()

                if self.show_video:
                    # Only copy and annotate for display
                    disp = frame.copy()
                    
                    # Draw ROI Polygon
                    if self.roi_polygon is not None:
                        cv2.polylines(disp, [self.roi_polygon], True, (0, 255, 255), 3)
                        # overlay = disp.copy()
                        # cv2.fillPoly(overlay, [self.roi_polygon], (0, 255, 255))
                        # cv2.addWeighted(overlay, 0.15, disp, 0.85, 0, disp)

                    if self.draw_inference:
                        disp = self._draw_detections(disp, detections)
                    cv2.imshow(f"Streamer - {self.camera_id}", cv2.resize(disp, (1280*2, 720*2)))
                    if cv2.waitKey(1) & 0xFF == ord('q'): break
        except Exception as e:
            self.logger.error(f"Fatal crash in streamer loop: {e}", ctx="System")
            import traceback
            self.logger.error(traceback.format_exc(), ctx="System")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            if self.connection: self.connection.close()
            self.logger.info("Streamer shutdown")

if __name__ == "__main__":
    try:
        Streamer().run()
    except KeyboardInterrupt:
        logging.getLogger("STREAMER").info("Shutdown requested via Ctrl+C")