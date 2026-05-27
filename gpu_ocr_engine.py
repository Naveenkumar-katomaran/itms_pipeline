"""
gpu_ocr_engine.py
===================
GPU-accelerated character recognition engine for license plates.

Consumes plate result messages from RabbitMQ queue2_plate_crops, runs character detection
on all available plate crops, assembles them into strings (handling double-line plates),
and publishes aggregated result to queue3_ocr_results.

Logic:
1. Group characters by row (Y-coordinate proximity).
2. Sort rows top-to-bottom.
3. Sort characters in each row left-to-right.
4. Join all rows to form the plate number.
5. Aggregate all crops via voting (OCR Candidates).
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import queue
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
import numpy as np
import pika
import pika.exceptions
import torch
import re
import gc
from PIL import Image
from ultralytics import YOLO
import logging as log
from collections import Counter

from logger_utils import setup_logging, IST

# --- Indian Plate Standards ---
EMPTY_TOKEN = "_"
STATE_CODES = {
    'AN', 'AP', 'AR', 'AS', 'BR', 'CH', 'CG', 'DD', 'DL', 'GA', 'GJ', 'HR', 'HP', 'JK', 'JH', 'KA', 'KL', 'LA', 'LD', 'MP', 'MH', 'MN', 'ML', 'MZ', 'NL', 'OD', 'PY', 'PB', 'RJ', 'SK', 'TN', 'TS', 'TR', 'UP', 'UK', 'UA', 'WB'
}

# Confusion character mappings (Letter slot vs numeric slot)
LETTER_FIX = {
    '0': 'O', '1': 'I', '2': 'Z', '3': 'B', '4': 'A', '5': 'S', '6': 'G', '7': 'T', '8': 'B', '9': 'P'
} 
NUMBER_FIX = {
    'O': '0', 'D': '0', 'Q': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6', 'T': '7', 'C': '0',
    'J': '1', 'U': '0', 'A': '4'
}

class IndianPlateVoter:
    """Structural Parsing and Weighted Voting for Indian license plates."""
    
    # Regex Patterns: [State][RTO][Series][Number]
    STD_REGEX = re.compile(r'^([A-Z]{2})(\d{1,2})([A-Z]{1,2})(\d{1,4})$')
    # Bharat Series: [Year]BH[Number][Series]
    BH_REGEX  = re.compile(r'^(\d{2})BH(\d{4})([A-Z]{1,2})$')

    @staticmethod
    def normalize(text: str) -> str:
        if not text: return ""
        return re.sub(r'[^A-Z0-9]', '', text.upper())

    @classmethod
    def repair_segment(cls, text: str, mode: str) -> tuple[str, int]:
        """Fix characters based on whether the slot should be alpha or numeric. Returns (fixed, corrections)."""
        result = ""
        corrections = 0
        for char in text:
            if mode == "A": # Alpha slot
                fixed = LETTER_FIX.get(char, char) if char.isdigit() else char
            else: # Numeric slot
                fixed = NUMBER_FIX.get(char, char) if char.isalpha() else char
            
            result += fixed
            if fixed != char: corrections += 1
        return result, corrections

    @classmethod
    def parse_and_repair(cls, raw: str) -> tuple[str, dict]:
        """
        Attempts to parse the plate into segments and repair them.
        Returns (repaired_text, metrics)
        """
        text = cls.normalize(raw)
        
        metrics = {
            "is_valid_regex": False,
            "state_valid": False,
            "rto_valid": False,
            "corrections": 0
        }

        # 1. Try Bharat Series Pattern [22 BH 1234 AA]
        if "BH" in text:
            idx = text.find("BH")
            if idx >= 2:
                year, c1 = cls.repair_segment(text[idx-2:idx], "N")
                num, c2 = cls.repair_segment(text[idx+2:min(idx+6, len(text))], "N")
                ser, c3 = cls.repair_segment(text[idx+6:min(idx+8, len(text))], "A")
                repaired = f"{year}BH{num}{ser}"
                if cls.BH_REGEX.match(repaired):
                    metrics["is_valid_regex"] = True
                    metrics["state_valid"] = True 
                    metrics["rto_valid"] = True
                    metrics["corrections"] = c1 + c2 + c3
                    return repaired, metrics

        # 2. Try Standard Patterns
        # Standard: [State 2][RTO 1-2][Series 1-2][Number 1-4]
        # Common lengths: 8 to 10. If 11, try to cleanse.
        
        if len(text) > 10:
            st_raw = text[:2]
            st, c0 = cls.repair_segment(st_raw, "A")
            if st in STATE_CODES:
                # RTO is next 2 chars
                rto, c1 = cls.repair_segment(text[2:4], "N")
                # Number is last 4 chars
                num, c2 = cls.repair_segment(text[-4:], "N")
                # Series is in between (take what fits 1 or 2)
                series_raw = text[4:-4]
                series, c3 = cls.repair_segment(series_raw[-2:], "A")
                
                repaired = f"{st}{rto}{series}{num}"
                if cls.STD_REGEX.match(repaired):
                    metrics["is_valid_regex"] = True
                    metrics["state_valid"] = True
                    metrics["corrections"] = c0 + c1 + c2 + c3
                    if rto.isdigit() and 1 <= int(rto) <= 99: metrics["rto_valid"] = True
                    return repaired, metrics

        # Standard length processing
        for ln in [10, 9, 8, 7]:
            if len(text) == ln:
                st, c0 = cls.repair_segment(text[:2], "A")
                rto_len = 2 if ln >= 9 else 1
                rto, c1 = cls.repair_segment(text[2:2+rto_len], "N")
                
                num_len = min(4, ln - (2 + rto_len + 1))
                if num_len < 1: num_len = 1
                
                num, c2 = cls.repair_segment(text[ln-num_len:], "N")
                series, c3 = cls.repair_segment(text[2+rto_len : ln-num_len], "A")
                
                repaired = f"{st}{rto}{series}{num}"
                if cls.STD_REGEX.match(repaired):
                    metrics["is_valid_regex"] = True
                    if st in STATE_CODES: metrics["state_valid"] = True
                    if rto.isdigit() and 1 <= int(rto) <= 99: metrics["rto_valid"] = True
                    metrics["corrections"] = c0 + c1 + c2 + c3
                    return repaired, metrics

        return text, metrics

    @classmethod
    def calculate_score(cls, metrics: dict, avg_conf: float, vote_count: int) -> float:
        """
        Weighted Scoring:
        - Valid Regex structure: +100
        - Valid State Code: +50, Invalid State Code: -100
        - Valid RTO (01-99): +30
        - Confidence: avg_conf * 20
        - Frequency: vote_count * 10
        - Correction Penalty: -15 per correction
        """
        score = 0
        if metrics.get("is_valid_regex"): score += 100
        
        if metrics.get("state_valid"): 
            score += 50
        else:
            score -= 100
            
        if metrics.get("rto_valid"):   score += 30
        
        score += (avg_conf * 20)
        score += (vote_count * 10)
        score -= (metrics.get("corrections", 0) * 15)
        
        return score

    @classmethod
    def consolidate(cls, plate_data: list[tuple[str, float]]) -> tuple[str, float, list[dict]]:
        if not plate_data: return "unknown", 0.0, []
        
        # Group similar raw detections first to get vote counts
        raw_counts = Counter([d[0] for d in plate_data])
        raw_confs = {}
        for text, conf in plate_data:
            if text not in raw_confs: raw_confs[text] = []
            raw_confs[text].append(conf)
            
        # Process each unique raw detection
        processed_candidates = {}
        for raw_text, count in raw_counts.items():
            avg_conf = sum(raw_confs[raw_text]) / count
            repaired, metrics = cls.parse_and_repair(raw_text)
            
            score = cls.calculate_score(metrics, avg_conf, count)
            
            if repaired not in processed_candidates or score > processed_candidates[repaired]["score"]:
                processed_candidates[repaired] = {
                    "text": repaired,
                    "score": score,
                    "avg_conf": avg_conf,
                    "count": count
                }
            else:
                processed_candidates[repaired]["count"] += count
                # Recalculate score with updated count
                processed_candidates[repaired]["score"] = cls.calculate_score(metrics, processed_candidates[repaired]["avg_conf"], processed_candidates[repaired]["count"])

        group_summary = list(processed_candidates.values())
        group_summary.sort(key=lambda x: x["score"], reverse=True)
        
        if not group_summary: return "unknown", 0.0, []
        
        best = group_summary[0]
        # Reject plates with very low scores (optional, but keep for robustness)
        if best["score"] < 40: # Bare minimum for some confidence/count
             return "unknown", best["avg_conf"], group_summary

        return best["text"], best["avg_conf"], group_summary


def _ist_now() -> datetime: return datetime.now(IST)
def _ist_str(dt: datetime) -> str: return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d}"

# ---------------------------------------------------------------------------
# OCR Processor
# ---------------------------------------------------------------------------

class OCRManager:
    def __init__(self, cfg: dict) -> None:
        self.device = cfg["models"].get("device", "cuda")
        if self.device == "cuda" and not torch.cuda.is_available(): self.device = "cpu"
        
        self.model = YOLO(cfg["models"]["ocr_model"])
        self.model.to(self.device)
        self.conf = cfg["models"].get("conf", 0.35)
        self.iou = cfg["models"].get("iou", 0.45)
        self.imgsz = cfg["models"].get("imgsz", 640)
        chars_cfg = cfg["character_classes"]
        if isinstance(chars_cfg, dict):
            # Map index -> character string
            self.classes = {int(v): str(k) for k, v in chars_cfg.items()}
        else:
            self.classes = chars_cfg
        self._lock = threading.Lock()

    def process_plate_crop(self, pil_img: Image.Image) -> tuple[str, float]:
        """Detect characters and assemble string with double-line support."""
        with self._lock:
            results = self.model.predict(
                source=pil_img, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                device=self.device, verbose=False
            )
        
        if not results or not results[0].boxes: return "", 0.0
        
        boxes = results[0].boxes
        chars = []
        
        for box in boxes:
            xywh = box.xywh[0].cpu().numpy()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            chars.append({
                'x': xywh[0], 'y': xywh[1], 'h': xywh[3],
                'text': self.classes[cls_id], 'conf': conf
            })
        
        if not chars: return "", 0.0

        # Row-grouping (Double-line handling)
        heights = [c['h'] for c in chars]
        row_threshold = np.mean(heights) * 0.7
        chars.sort(key=lambda c: c['y'])
        
        rows, current_row = [], [chars[0]]
        for i in range(1, len(chars)):
            if chars[i]['y'] - current_row[-1]['y'] < row_threshold: current_row.append(chars[i])
            else:
                rows.append(current_row)
                current_row = [chars[i]]
        rows.append(current_row)
        
        final_str = ""
        avg_conf = 0.0
        char_count = 0
        for row in rows:
            row.sort(key=lambda c: c['x'])
            for c in row:
                final_str += c['text']
                avg_conf += c['conf']
                char_count += 1
            
        return final_str, (avg_conf / char_count) if char_count > 0 else 0.0

def process_vehicle(msg: dict, ocr_mgr: OCRManager, min_plate_length: int = 6) -> dict:
    vehicle_id = msg["vehicle_id"]
    crops = msg.get("plate_crops", [])
    _log = logging.getLogger("OCR_ENGINE")
    
    ts_recv = msg.get("_internal_received_at_ts", time.time())
    
    results = []
    for path in crops:
        try:
            with Image.open(path) as img:
                text, conf = ocr_mgr.process_plate_crop(img.convert("RGB"))
                if text: results.append((text, conf))
        except Exception as e:
            _log.warning(f"[{vehicle_id}] Load failed: {path} | {e}")

    # Consolidated Positional Voting
    best_text, best_conf, candidates = IndianPlateVoter.consolidate(results)

    # Min-length filter — reject short / garbage OCR results
    if best_text and len(best_text) < min_plate_length:
        _log.warning(
            f"[{vehicle_id}] Plate '{best_text}' rejected: length {len(best_text)} "
            f"< min_plate_length {min_plate_length}. Marking as 'unknown'."
        )
        best_text = "unknown"
        best_conf = 0.0

    ts_send = time.time()
    duration_ms = int((ts_send - ts_recv) * 1000)
    
    logs = dict(msg.get("logs", {}))
    logs["gpu_ocr_engine"] = {
        "exact_received_time": _ist_str(datetime.fromtimestamp(ts_recv, tz=IST)),
        "exact_send_time": _ist_str(datetime.fromtimestamp(ts_send, tz=IST)),
        "processing_duration_ms": duration_ms
    }

    # Safely determine event_id
    best_v_crop = msg.get("best_vehicle_crop")
    if msg.get("event_id"):
        event_id = str(msg["event_id"])
    elif best_v_crop:
        event_id = Path(best_v_crop).parent.name
    else:
        event_id = f"EVT-{int(time.time())}"

    return {
        "event_id": event_id,
        "camera_id": msg.get("camera_id", "unknown"),
        "vehicle_id": vehicle_id,
        "vehicle_type": msg.get("vehicle_type", "unknown"),
        "detected_at": msg.get("detected_at", _ist_str(_ist_now())),
        "best_vehicle_crop": best_v_crop or "",
        "best_full_frame": msg.get("best_full_frame", ""),
        "best_time_crop": msg.get("best_time_crop", ""),
        "best_plate_crop": crops[0] if crops else "",
        "ocr_candidates": candidates,
        "ocr_value": best_text,
        "ocr_confidence": best_conf,
        "violations": msg.get("violations", []),
        "logs": logs
    }


# ---------------------------------------------------------------------------
# Boilerplate: Batch Accumulator & Consumer/Publisher
# ---------------------------------------------------------------------------

class BatchAccumulator:
    def __init__(self, max_size, timeout, flush_cb) -> None:
        self.max_size, self.timeout, self.flush_cb = max_size, timeout, flush_cb
        self.lock, self.batch, self.timer = threading.Lock(), [], None
        self.executor = ThreadPoolExecutor(max_workers=4)
        self._start_timer()

    def add(self, msg, tag):
        with self.lock:
            self.batch.append((msg, tag))
            if len(self.batch) >= self.max_size: self._flush_locked()

    def _start_timer(self):
        if self.timer: self.timer.cancel()
        self.timer = threading.Timer(self.timeout, self._timer_flush)
        self.timer.daemon = True
        self.timer.start()

    def _timer_flush(self):
        with self.lock:
            if self.batch: self._flush_locked()
            self._start_timer()

    def _flush_locked(self):
        if not self.batch: return
        batch, self.batch = self.batch, []
        self._start_timer()
        self.executor.submit(self.flush_cb, batch)

    def stop(self):
        if self.timer: self.timer.cancel()
        self.executor.shutdown(wait=True)


class GPUOCREngine:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.rmq = cfg["rabbitmq"]
        self.ocr_cfg = cfg["gpu_ocr_engine"]
        self.ocr_mgr = OCRManager(self.ocr_cfg)
        self.executor = ThreadPoolExecutor(max_workers=self.ocr_cfg["batch_processing"].get("num_workers", 2))
        self.results_q, self.ack_q, self.nack_q = queue.Queue(), queue.Queue(), queue.Queue()
        self.running, self.published_count = True, 0
        signal.signal(signal.SIGINT, lambda *_: setattr(self, 'running', False))

    def _publisher_thread(self):
        conn, channel = None, None
        q_out = self.rmq["queue3_name"]
        logger = logging.getLogger("OCR_ENGINE")
        res_logger = logging.getLogger("OCR_ENGINE.RESULT")
        rmq_logger = logging.getLogger("OCR_ENGINE.RabbitMQ")

        while self.running or not self.results_q.empty():
            try:
                res = self.results_q.get(timeout=0.5)
                if res is None: break
                if not conn or conn.is_closed:
                    creds = pika.PlainCredentials(self.rmq["username"], self.rmq["password"])
                    conn = pika.BlockingConnection(pika.ConnectionParameters(host=self.rmq["host"], port=self.rmq["port"], credentials=creds, heartbeat=600))
                    channel = conn.channel()
                    channel.queue_declare(queue=q_out, durable=True)
                
                channel.basic_publish(
                    exchange="", 
                    routing_key=q_out, 
                    body=json.dumps(res).encode('utf-8'),
                    properties=pika.BasicProperties(delivery_mode=2, content_type="application/json")
                )
                
                res_logger.info(json.dumps(res, indent=4), extra={"ctx": "RabbitMQ"})
                logger.info("\n\n\n\n\n")
                
            except queue.Empty: continue
            except Exception as e:
                logging.getLogger("OCR_ENGINE").error(f"Publisher error: {e}", extra={"ctx": "RabbitMQ"})
                conn = None
        if conn: conn.close()

    def _process_batch(self, batch):
        logger = logging.getLogger("OCR_ENGINE.PROCESSOR")
        logger.info(f"Processing batch of {len(batch)} message(s) ...")
        t0 = time.perf_counter()
        min_len = self.ocr_cfg.get("min_plate_length", 6)
        futures = [self.executor.submit(process_vehicle, m, self.ocr_mgr, min_len) for m, t in batch]
        for (m, tag), fut in zip(batch, futures):
            try:
                self.results_q.put(fut.result(timeout=120))
                self.ack_q.put(tag)
            except Exception as e:
                logger.error(f"Inference error: {e}")
                self.nack_q.put(tag)
        
        duration = time.perf_counter() - t0
        logger.info(f"Batch of {len(batch)} done in {duration:.2f}s.")
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    def run(self):
        pub_thread = threading.Thread(target=self._publisher_thread, daemon=True)
        pub_thread.start()
        q_in = self.rmq["queue2_name"]
        while self.running:
            try:
                creds = pika.PlainCredentials(self.rmq["username"], self.rmq["password"])
                conn = pika.BlockingConnection(pika.ConnectionParameters(host=self.rmq["host"], port=self.rmq["port"], credentials=creds, heartbeat=600))
                channel = conn.channel()
                channel.queue_declare(queue=q_in, durable=True)
                
                prefetch = self.rmq.get("prefetch_count", 32)
                channel.basic_qos(prefetch_count=prefetch)
                accumulator = BatchAccumulator(self.ocr_cfg["batch_processing"]["max_batch_size"], self.ocr_cfg["batch_processing"]["accumulate_sec"], self._process_batch)

                def callback(ch, method, props, body):
                    msg = json.loads(body)
                    msg["_internal_received_at_ts"] = time.time()
                    accumulator.add(msg, method.delivery_tag)

                channel.basic_consume(queue=q_in, on_message_callback=callback)
                logging.getLogger("OCR_ENGINE").info(f"Listening on {q_in}...")
                while self.running:
                    conn.process_data_events(time_limit=0.5)
                    while not self.ack_q.empty(): channel.basic_ack(self.ack_q.get_nowait())
                    while not self.nack_q.empty(): channel.basic_nack(self.nack_q.get_nowait(), requeue=True)
                accumulator.stop()
                conn.close()
            except Exception as e:
                logging.getLogger("OCR_ENGINE").error(f"Connection error: {e}")
                time.sleep(5)
        self.results_q.put(None)
        pub_thread.join()

if __name__ == "__main__":
    try:
        with open("config.json") as f: cfg = json.load(f)
        worker_id = os.environ.get("WORKER_ID", "")
        setup_logging(cfg, "OCR_ENGINE", worker_id)
        GPUOCREngine(cfg).run()
    except KeyboardInterrupt:
        logging.getLogger("OCR_ENGINE").info("Shutdown requested via Ctrl+C")
