import json
import logging
import os
import sys
import time
import uuid
import pika
import shutil
import re
import difflib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from minio import Minio
from minio.error import S3Error

from logger_utils import setup_logging, IST

class MinioUploader:
    def __init__(self, config):
        self.config = config
            
        self.logger = logging.getLogger("MINIO_UPLOAD")
        
        # MinIO Setup
        m_cfg = self.config["minio"]
        endpoint = m_cfg["host"].replace("https://", "").replace("http://", "")
        self.minio_client = Minio(
            endpoint,
            access_key=m_cfg["username"],
            secret_key=m_cfg["password"],
            secure=m_cfg.get("secure", False)
        )
        self.bucket = m_cfg["bucket"]
        self.public_url = m_cfg["public_url"].rstrip("/")
        
        # Internal RabbitMQ (Consumer)
        self.local_rb = self.config["rabbitmq"]
        self.local_conn = None
        self.local_ch = None
        
        # Remote RabbitMQ (Publisher)
        self.remote_rb = self.config["remote_rabbitmq"]
        self.remote_conn = None
        self.remote_ch = None
        
        # Deduplication Cache: {(camera_id, sanitized_plate): timestamp}
        self.recent_plates = {}
        self.dedup_cfg = self.config.get("deduplication", {"enabled": False})

        self._ensure_bucket()

    def _ensure_bucket(self):
        try:
            if not self.minio_client.bucket_exists(self.bucket):
                self.minio_client.make_bucket(self.bucket)
                self.logger.info(f"Created bucket: {self.bucket}")
        except Exception as e:
            self.logger.error(f"S3 Error: {e}")

    def _is_duplicate(self, camera_id, plate_str):
        if not self.dedup_cfg.get("enabled", False) or not plate_str:
            return False
            
        now = time.time()
        cooldown = self.dedup_cfg.get("cooldown_seconds", 300)
        threshold = self.dedup_cfg.get("similarity_threshold", 0.8)
        
        # Clean plate: uppercase, alphanumeric only
        new_p = re.sub(r'[^A-Z0-9]', '', plate_str.upper())
        if not new_p or new_p == "UNKNOWN": return False

        # 1. Lazy Cleanup of expired entries
        expired = [k for k, ts in self.recent_plates.items() if (now - ts) > cooldown]
        for k in expired: del self.recent_plates[k]
        if expired:
            self.logger.info(f"Cleaned up {len(expired)} expired plates from cache. Active: {len(self.recent_plates)}", extra={"ctx": "Deduplication"})

        # 2. Check for similarity within same camera
        for (c_id, cached_p), ts in self.recent_plates.items():
            if c_id == camera_id:
                # Fuzzy similarity check
                sim = difflib.SequenceMatcher(None, new_p, cached_p).ratio()
                if sim >= threshold:
                    time_ago = int(now - ts)
                    self.logger.info(
                        f"MATCH FOUND: '{plate_str}' matches '{cached_p}' (sim={sim:.2f}) | "
                        f"seen {time_ago}s ago | camera={camera_id} → DISCARDING", 
                        extra={"ctx": "Deduplication"}
                    )
                    return True

        # 3. If not duplicate, record it
        self.recent_plates[(camera_id, new_p)] = now
        self.logger.debug(f"New plate cached: '{new_p}' | camera={camera_id}", extra={"ctx": "Deduplication"})
        return False

    def _get_local_connection(self):
        try:
            params = pika.ConnectionParameters(
                host=self.local_rb["host"],
                port=self.local_rb["port"],
                credentials=pika.PlainCredentials(self.local_rb["username"], self.local_rb["password"]),
                heartbeat=600,
                blocked_connection_timeout=300
            )
            conn = pika.BlockingConnection(params)
            ch = conn.channel()
            ch.queue_declare(queue=self.local_rb["queue3_name"], durable=True)
            return conn, ch
        except Exception as e:
            self.logger.error(f"Local RabbitMQ Connection Error: {e}")
            return None, None

    def _get_remote_connection(self):
        try:
            params = pika.ConnectionParameters(
                host=self.remote_rb["host"],
                port=self.remote_rb["port"],
                credentials=pika.PlainCredentials(self.remote_rb["username"], self.remote_rb["password"]),
                heartbeat=600,
                blocked_connection_timeout=300
            )
            conn = pika.BlockingConnection(params)
            ch = conn.channel()
            
            # Quorum Queue Declaration
            ch.queue_declare(
                queue=self.remote_rb["queue_name"],
                durable=True,
                arguments={'x-queue-type': 'quorum'}
            )
            ch.confirm_delivery()
            return conn, ch
        except Exception as e:
            self.logger.error(f"Remote RabbitMQ Connection Error: {e}")
            return None, None

    _CONTENT_TYPES = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
    }

    def upload_file(self, local_path, object_name):
        if not local_path or not os.path.exists(local_path):
            return ""
        
        ext = Path(local_path).suffix.lower()
        content_type = self._CONTENT_TYPES.get(ext, "application/octet-stream")

        try:
            self.minio_client.fput_object(
                self.bucket, object_name, local_path,
                content_type=content_type
            )
            return f"{self.public_url}/{self.bucket}/{object_name}"
        except S3Error as e:
            self.logger.error(f"MinIO Upload Error ({local_path}): {e}")
            return ""

    def _get_ist_str(self, ts):
        dt = datetime.fromtimestamp(ts, tz=IST)
        return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"

    def process_message(self, ch, method, properties, body):
        try:
            msg = json.loads(body)
            ts_recv = msg.get("_internal_received_at_ts", time.time())
            vehicle_id = msg["vehicle_id"]
            camera_id = msg.get("camera_id", "unknown")
            plate = msg.get("ocr_value", "")

            # --- DEDUPLICATION CHECK ---
            if self._is_duplicate(camera_id, plate):
                ch.basic_ack(delivery_tag=method.delivery_tag)
                return # Discard message
            
            self.logger.info(f"Processing event: {vehicle_id}", extra={"ctx": "Local"})
            
            # Generate MinIO path hierarchy: YYYY/MM/DD/vehicle_id/file.jpg
            now = datetime.now(IST)
            date_path = now.strftime("%Y/%m/%d")
            minio_prefix = f"{date_path}/{vehicle_id}"
            
            # Upload Vehicle Image
            v_path = msg.get("best_vehicle_crop")
            v_url = self.upload_file(v_path, f"{minio_prefix}/vehicle.jpg")
            
            # Upload Plate Image
            p_path = msg.get("best_plate_crop")
            p_url = self.upload_file(p_path, f"{minio_prefix}/plate.jpg") if p_path else ""
            
            # Upload Full Frame Image
            f_path = msg.get("best_full_frame")
            f_url = self.upload_file(f_path, f"{minio_prefix}/full_frame.jpg") if f_path else ""
            
            # Upload Time Crop Image
            t_path = msg.get("best_time_crop")
            t_url = self.upload_file(t_path, f"{minio_prefix}/time_crop.jpg") if t_path else ""
            
            # Unified Latency Tracing
            ts_recv = msg.get("_internal_received_at_ts", time.time())
            
            # Map violation names to rich objects with IDs from config
            v_map = self.config.get("violation_ids", {})
            rich_violations = []
            # msg["violations"] is now a dict: {v_name: confidence}
            v_data = msg.get("violations", {})
            if isinstance(v_data, list): # Fallback for old messages
                v_data = {v: 0.90 for v in v_data}

            for v_name, v_conf in v_data.items():
                rich_violations.append({
                    "violation": v_name,
                    "violation_id": v_map.get(v_name, ""),
                    "confidence": round(float(v_conf), 2),
                    "evidence_clip_url": "",
                    "evidence_image_url": v_url
                })

            # Construct Final Payload
            final_payload = {
                "req_id": str(uuid.uuid4()),
                "event_id": vehicle_id,
                "camera_id": camera_id,
                "vehicle_type": msg.get("vehicle_type", "unknown"),
                "vehicle_make": "unknown", # Placeholder/TBD
                "number_plate": msg.get("ocr_value", "unknown"),
                "detected_at": msg.get("detected_at"),
                "offline_entry": False,
                "plate_confidence": msg.get("ocr_confidence", 0.0),
                "vehicle_image_url": v_url,
                "plate_image_url": p_url,
                "full_image_url": t_url,
                "time_image_url": t_url,
                "violations": rich_violations
            }

            # Update Logs Trace
            ts_send = time.time()
            duration_ms = int((ts_send - ts_recv) * 1000)
            
            logs = dict(msg.get("logs", {}))
            logs["minio_upload"] = {
                "exact_received_time": self._get_ist_str(ts_recv),
                "exact_send_time": self._get_ist_str(ts_send),
                "processing_duration_ms": duration_ms
            }
            final_payload["logs"] = logs
            
            # Publish to Remote
            self._publish_remote(final_payload)
            
            # Acknowledge Local
            ch.basic_ack(delivery_tag=method.delivery_tag)
            
            # Standard Result Logging
            res_logger = logging.getLogger("MINIO_UPLOAD.RESULT")
            res_logger.info(json.dumps(final_payload, indent=4), extra={"ctx": "Cloud"})
            
            # --- Cleanup ---
            try:
                base_dir = self.config.get("event_storage_dir", "/tmp/itms_events")
                event_dir = os.path.join(base_dir, vehicle_id)
                if os.path.exists(event_dir):
                    shutil.rmtree(event_dir)
                    self.logger.info(f"Cleaned up local folder: {event_dir}", extra={"ctx": "System"})
            except Exception as cleanup_err:
                self.logger.warning(f"Cleanup failed for {vehicle_id}: {cleanup_err}")

            logging.getLogger("MINIO_UPLOAD").info("\n\n\n\n\n")
            
        except Exception as e:
            self.logger.error(f"Message Processing Error: {e}")
            # Optional: basic_nack if you want to retry

    def _publish_remote(self, payload):
        while True:
            try:
                if not self.remote_ch or self.remote_ch.is_closed:
                    self.remote_conn, self.remote_ch = self._get_remote_connection()
                
                if self.remote_ch:
                    self.remote_ch.basic_publish(
                        exchange='',
                        routing_key=self.remote_rb["queue_name"],
                        body=json.dumps(payload),
                        properties=pika.BasicProperties(delivery_mode=2) # Persistent
                    )
                    return
            except Exception as e:
                self.logger.warning(f"Remote publish failed, retrying... {e}")
                time.sleep(5)

    def run(self):
        self.logger.info("Starting MinioUploader Bridge...")
        while True:
            try:
                self.local_conn, self.local_ch = self._get_local_connection()
                if not self.local_ch:
                    time.sleep(5)
                    continue
                
                self.local_ch.basic_qos(prefetch_count=1)
                def callback(ch, method, props, body):
                    msg = json.loads(body)
                    msg["_internal_received_at_ts"] = time.time()
                    self.process_message(ch, method, props, json.dumps(msg))

                self.local_ch.basic_consume(
                    queue=self.local_rb["queue3_name"],
                    on_message_callback=callback
                )
                self.local_ch.start_consuming()
            except KeyboardInterrupt:
                self.logger.info("Shutdown requested via Ctrl+C")
                break
            except Exception as e:
                self.logger.error(f"Consumer loop error, restarting... {e}")
                time.sleep(5)

if __name__ == "__main__":
    with open("config.json") as f:
        conf = json.load(f)
    
    worker_id = os.environ.get("WORKER_ID", "")
    setup_logging(conf, "MINIO_UPLOAD", worker_id)
    try:
        MinioUploader(conf).run()
    except KeyboardInterrupt:
        logging.getLogger("MINIO_UPLOAD").info("Shutdown requested via Ctrl+C")