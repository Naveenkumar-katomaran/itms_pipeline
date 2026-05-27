import logging
import os
import sys
import threading
import time
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))

class ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created, tz=IST)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%d %H:%M:%S") + f",{int(record.msecs):03d}"

class LogRotationWorker(threading.Thread):
    def __init__(self, bg_logger, base_log_dir, retention_days=90):
        super().__init__(daemon=True, name="LogRotationWorker")
        self.bg_logger = bg_logger
        self.base_log_dir = Path(base_log_dir)
        self.retention_days = retention_days
        self.current_date = datetime.now(IST).strftime("%Y-%m-%d")

    def run(self):
        while True:
            time.sleep(60) # check every minute
            try:
                now_date = datetime.now(IST).strftime("%Y-%m-%d")
                if now_date != self.current_date:
                    self.current_date = now_date
                    self._rotate_logs()
                    self._cleanup_logs()
            except Exception:
                pass # suppress errors to keep thread alive

    def _rotate_logs(self):
        # We trigger a rotation by calling a globally registered callback
        if hasattr(self, 'rotation_callback') and callable(self.rotation_callback):
            self.rotation_callback()

    def _cleanup_logs(self):
        try:
            cutoff = datetime.now(IST) - timedelta(days=self.retention_days)
            for folder in self.base_log_dir.iterdir():
                if folder.is_dir():
                    try:
                        fdate = datetime.strptime(folder.name, "%Y-%m-%d")
                        if fdate < cutoff:
                            shutil.rmtree(folder)
                            self.bg_logger.warning(f"[CLEANUP] Deleted old logs folder: {folder.name}", extra={"name": "CLEANUP"})
                    except Exception:
                        continue
        except Exception:
            pass

_worker_thread = None

def setup_logging(cfg: dict, component_name: str, worker_id: str = "") -> None:
    global _worker_thread
    
    # Extract config
    log_cfg = cfg.get("logging", {})
    base_log_dir_str = log_cfg.get("log_dir", "logs")
    retention_days = log_cfg.get("retention_days", 90)

    if getattr(sys, "frozen", False):
        base_log_dir = Path(sys.executable).parent / base_log_dir_str
    else:
        base_log_dir = Path(__file__).parent / base_log_dir_str
        
    def _do_setup():
        today_str = datetime.now(IST).strftime("%Y-%m-%d")
        today_dir = base_log_dir / today_str
        today_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"{component_name.lower()}{'_' + worker_id if worker_id else ''}.log"
        log_file = today_dir / filename

        root = logging.getLogger()
        root.setLevel(logging.INFO)
        
        # Format string based on exact user specification
        fmt_str = "%(asctime)s | %(levelname)-8s | [%(name)s] %(message)s"
        formatter = ISTFormatter(fmt_str)

        # Clear existing
        for h in root.handlers[:]:
            root.removeHandler(h)
            try: h.close()
            except: pass

        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        root.addHandler(ch)

        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        root.addHandler(fh)

        # Suppress verbose 3rd party logs
        logging.getLogger("pika").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        
    _do_setup()
    
    log = logging.getLogger(component_name.upper())
    log.info(f"Logging initialised (Retention: {retention_days} days)")

    # Start single background worker if not started
    if _worker_thread is None or not _worker_thread.is_alive():
        _worker_thread = LogRotationWorker(log, base_log_dir, retention_days)
        _worker_thread.rotation_callback = _do_setup
        _worker_thread.start()
