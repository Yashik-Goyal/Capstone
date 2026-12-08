import argparse
import csv
import json
import math
import os
import queue
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.simulator import NormalSensorSimulator, is_flat_or_saturated

ECG_FS = 250
RESP_FS = 25
PPG_FS = 100
SENSOR_FALLBACK_ENABLED = os.environ.get("BIOTWIN_SENSOR_FALLBACK", "1") == "1"

BRIDGE_CONFIG_PATH = ROOT_DIR / ".biotwin_bridge.json"


def load_bridge_config():
    cfg = {}
    if BRIDGE_CONFIG_PATH.exists():
        try:
            cfg = json.loads(BRIDGE_CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
    api_url = os.environ.get("BIOTWIN_API_URL") or cfg.get("api_url") or "http://127.0.0.1:8000/api/v1/ingest/"
    device_id = os.environ.get("BIOTWIN_DEVICE_ID") or cfg.get("device_id") or "bdt-node-01"
    device_key = os.environ.get("BIOTWIN_DEVICE_KEY") or cfg.get("device_key") or ""
    return api_url, device_id, device_key


BIOTWIN_API_URL, BIOTWIN_DEVICE_ID, BIOTWIN_DEVICE_KEY = load_bridge_config()
BIOTWIN_HEARTBEAT_URL = (
    BIOTWIN_API_URL[:-7] + "heartbeat/"
    if BIOTWIN_API_URL.endswith("/ingest/")
    else BIOTWIN_API_URL.rstrip("/") + "/heartbeat/"
)
_parsed_api = urlparse(BIOTWIN_API_URL)
DJANGO_BASE_URL = f"{_parsed_api.scheme}://{_parsed_api.netloc}" if _parsed_api.scheme and _parsed_api.netloc else "http://127.0.0.1:8000"
SEND_SPO2 = os.environ.get("BIOTWIN_SEND_SPO2", "1") == "1"
ML_SEGMENT_SECONDS = 10
ML_SEGMENT_SAMPLES = ECG_FS * ML_SEGMENT_SECONDS
ESP32_ADC_MAX = 4095.0
ESP32_ADC_VREF_MV = 3300.0


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def spread(t, n):
    if n == 0:
        return []
    if not t:
        return [0.0] * n
    if len(t) < 2 or n == 1:
        return [float(t[0])] * n
    t0, t1 = float(t[0]), float(t[1])
    step = (t1 - t0) / (n - 1)
    return [t0 + i * step for i in range(n)]


def moving_average(x, w):
    n = len(x)
    if n == 0 or w <= 1:
        return list(x)
    half = w // 2
    c = [0.0]
    for v in x:
        c.append(c[-1] + v)
    out = []
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        out.append((c[b] - c[a]) / (b - a))
    return out


def percentile(x, p):
    s = sorted(x)
    k = (len(s) - 1) * p / 100.0
    f = int(math.floor(k))
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def std(x):
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / len(x))


def find_peaks(x, threshold, min_gap):
    peaks = []
    for i in range(1, len(x) - 1):
        if x[i] >= threshold and x[i] >= x[i - 1] and x[i] > x[i + 1]:
            if peaks and i - peaks[-1] < min_gap:
                if x[i] > x[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    return peaks


def rate_from_peaks(peaks, fs, low, high):
    if len(peaks) < 3:
        return None
    intervals = [(b - a) / fs for a, b in zip(peaks, peaks[1:])]
    m = percentile(intervals, 50)
    if m <= 0:
        return None
    bpm = 60.0 / m
    if bpm < low or bpm > high:
        return None
    return round(bpm, 1)


def ecg_heart_rate(mv, fs):
    if len(mv) < fs * 4:
        return None
    base = moving_average(mv, int(0.6 * fs))
    y = [a - b for a, b in zip(mv, base)]
    d = [0.0] * len(y)
    for i in range(2, len(y)):
        d[i] = (y[i] - y[i - 2]) ** 2
    env = moving_average(d, int(0.15 * fs))
    top = percentile(env, 99)
    if top <= 0:
        return None
    peaks = find_peaks(env, 0.3 * top, int(0.3 * fs))
    return rate_from_peaks(peaks, fs, 30, 220)


def ac_dc(x, fs):
    base = moving_average(x, fs)
    d = [v - w for v, w in zip(x, base)]
    return percentile(d, 95) - percentile(d, 5), sum(x) / len(x)


def ppg_metrics(ir, red, fs):
    out = {"finger": False, "hr": None, "spo2": None}
    if len(ir) < fs * 4 or len(red) != len(ir):
        return out
    if sum(ir) / len(ir) < 50000:
        return out
    out["finger"] = True
    base = moving_average(ir, fs)
    pulse = [b - a for a, b in zip(ir, base)]
    smooth = moving_average(pulse, max(1, int(0.1 * fs)))
    sd = std(smooth)
    if sd > 0:
        peaks = find_peaks(smooth, 0.5 * sd, int(0.33 * fs))
        out["hr"] = rate_from_peaks(peaks, fs, 35, 220)
    n = min(len(ir), 4 * fs)
    ac_ir, dc_ir = ac_dc(ir[-n:], fs)
    ac_red, dc_red = ac_dc(red[-n:], fs)
    if ac_ir > 0 and dc_ir > 0 and dc_red > 0:
        r = (ac_red / dc_red) / (ac_ir / dc_ir)
        spo2 = 110.0 - 25.0 * r
        if 70.0 <= spo2 <= 101.0:
            out["spo2"] = round(min(spo2, 100.0), 1)
    return out


def breathing_rate(mv, fs):
    """
    Estimate respiration rate from piezoelectric sensor samples.
    mv: respiration samples received from ESP32
    fs: sampling frequency (25 Hz in current configuration)
    """

    # Require at least 20 seconds of data
    if len(mv) < fs * 20:
        return None

    x = [float(v) for v in mv]

    # Remove high-frequency noise
    smooth = moving_average(x, max(1, int(0.4 * fs)))

    # Remove slow baseline drift
    baseline = moving_average(smooth, int(8 * fs))

    # Extract respiration signal
    y = [a - b for a, b in zip(smooth, baseline)]

    # Calculate signal strength
    signal_sd = std(y)

    # Reject extremely weak signals
    if signal_sd < 0.5:
        return None

    # Adaptive threshold
    threshold = 0.35 * signal_sd

    # Minimum distance between two breathing peaks
    min_gap = max(1, int(1.0 * fs))

    # Detect peaks
    peaks = find_peaks(y, threshold, min_gap)

    # Require at least 3 peaks
    if len(peaks) < 3:
        return None

    # Calculate intervals between consecutive peaks
    intervals = [
        (b - a) / fs
        for a, b in zip(peaks, peaks[1:])
    ]

    # Accept intervals corresponding to 4-60 breaths/min
    intervals = [
        t for t in intervals
        if 1.0 <= t <= 15.0
    ]

    if len(intervals) < 2:
        return None

    # Median interval reduces sensitivity to individual errors
    median_interval = percentile(intervals, 50)

    if median_interval <= 0:
        return None

    # Calculate breaths per minute
    rate = 60.0 / median_interval

    if rate < 4 or rate > 60:
        return None

    return round(rate, 1)

class Store:
    def __init__(self, data_dir, port=8765):
        self.lock = threading.Lock()
        self.port = port
        self.ecg = deque(maxlen=ECG_FS * 20)
        self.resp = deque(maxlen=RESP_FS * 90)
        self.ppg = deque(maxlen=PPG_FS * 20)
        self.status = {}
        self.metrics = {"hr_ecg": None, "hr_ppg": None, "spo2_est": None, "breath_rate": None, "finger": False}
        self.last_rx = 0.0
        self.packets = 0
        self.missing = 0
        self.last_seq = None
        self.last_id = None

        # Non-overlapping ECG/respiration windows for the Django ML pipeline.
        self.ml_ecg_buffer = []
        self.ml_lead_buffer = []
        self.ml_sequence = 0
        self.ml_queue = queue.Queue(maxsize=3)
        self.ml_latest = {"state": "waiting", "detail": "Waiting for a 10 s ECG segment."}
        self.ml_last_prediction = None
        self.ml_enabled = bool(BIOTWIN_DEVICE_KEY)

        # Per-sensor normal fallback when any hardware sensor is disconnected/flat/missing.
        self.sensor_fallback = SENSOR_FALLBACK_ENABLED
        self.sim = NormalSensorSimulator()
        self._raw_ecg_check = deque(maxlen=ECG_FS * 2)
        self._raw_resp_check = deque(maxlen=RESP_FS * 6)
        self._raw_ppg_check = deque(maxlen=PPG_FS * 2)
        self.sensor_mode = {
            "ecg": {"mode": "waiting", "reason": None},
            "resp": {"mode": "waiting", "reason": None},
            "ppg": {"mode": "waiting", "reason": None},
        }

        self.dir = os.path.abspath(os.path.join(data_dir, datetime.now().strftime("session_%Y%m%d_%H%M%S")))
        os.makedirs(self.dir, exist_ok=True)
        headers = {
            "ecg": ["device_ms", "ecg_mv", "leads_off"],
            "resp": ["device_ms", "resp_mv"],
            "ppg": ["device_ms", "ir", "red"],
            "status": ["pc_time", "device_id", "seq", "device_ms", "battery_v", "rssi_dbm", "ppg_ok", "dropped_total", "leads_off_samples"],
            "metrics": ["pc_time", "hr_ecg_bpm", "hr_ppg_bpm", "spo2_estimate_pct", "breath_rate_per_min", "finger_on_sensor"],
        }
        self.files = {}
        self.writers = {}
        for name, header in headers.items():
            f = open(os.path.join(self.dir, name + ".csv"), "w", newline="")
            w = csv.writer(f)
            w.writerow(header)
            self.files[name] = f
            self.writers[name] = w

    def _seed_ecg_history(self, base_ms: float):
        if len(self.ecg) >= ECG_FS * 4:
            return
        n_seed = ECG_FS * 5
        seed_vals = self.sim.generate_ecg(n_seed, ECG_FS)
        step = 1000.0 / ECG_FS
        t_start = base_ms - n_seed * step
        self.ecg.extend((t_start + i * step, v, 0) for i, v in enumerate(seed_vals))

    def _seed_resp_history(self, base_ms: float):
        if len(self.resp) >= RESP_FS * 20:
            return
        n_seed = RESP_FS * 25
        seed_vals = self.sim.generate_resp(n_seed, RESP_FS)
        step = 1000.0 / RESP_FS
        t_start = base_ms - n_seed * step
        self.resp.extend((t_start + i * step, v) for i, v in enumerate(seed_vals))

    def _seed_ppg_history(self, base_ms: float):
        if len(self.ppg) >= PPG_FS * 5:
            return
        n_seed = PPG_FS * 5
        ir_s, red_s = self.sim.generate_ppg(n_seed, PPG_FS)
        step = 1000.0 / PPG_FS
        t_start = base_ms - n_seed * step
        self.ppg.extend((t_start + i * step, a, b) for i, (a, b) in enumerate(zip(ir_s, red_s)))

    def ingest(self, p):
        if not isinstance(p, dict):
            raise ValueError("payload must be a JSON object")
        ecg = [int(v) for v in p.get("ecg", [])]
        lo = [1 if c == "1" else 0 for c in str(p.get("lo", ""))[: len(ecg)]]
        lo += [0] * (len(ecg) - len(lo))
        ecg_t = spread(p.get("ecg_t", []), len(ecg))
        resp = [int(v) for v in p.get("resp", [])]
        resp_t = spread(p.get("resp_t", []), len(resp))
        ir = [int(v) for v in p.get("ir", [])]
        red = [int(v) for v in p.get("red", [])]
        n_ppg = min(len(ir), len(red))
        ir, red = ir[:n_ppg], red[:n_ppg]
        ppg_t = spread(p.get("ppg_t", []), n_ppg)
        dev = str(p.get("id", "node"))
        seq = int(p.get("seq", 0))
        pc_time = datetime.now().isoformat(timespec="milliseconds")
        dev_ms = float(p.get("ms") or (time.time() * 1000.0))
        raw_ppg_ok = bool(p.get("ppg_ok", True))
        batt_v = p.get("batt_v")
        rssi = p.get("rssi")

        with self.lock:
            if self.last_seq is not None and dev == self.last_id and seq > self.last_seq + 1:
                self.missing += seq - self.last_seq - 1
            self.last_seq = seq
            self.last_id = dev
            self.packets += 1
            self.last_rx = time.time()

            # Track raw incoming values to detect dead/flat/disconnected sensors accurately.
            if ecg:
                self._raw_ecg_check.extend(ecg)
            if resp:
                self._raw_resp_check.extend(resp)
            if ir:
                self._raw_ppg_check.extend(ir)

            if batt_v is None and self.sensor_fallback:
                batt_v = 3.95
            if rssi is None and self.sensor_fallback:
                rssi = -55

            # 1) ECG sensor fallback check
            ecg_reason = None
            if not ecg:
                ecg_reason = "missing"
            elif sum(lo) > 0 and (sum(lo) / len(lo) > 0.2 or sum(lo) == len(lo)):
                ecg_reason = "leads_off"
            elif len(self._raw_ecg_check) >= ECG_FS * 2:
                ecg_reason = is_flat_or_saturated(
                    list(self._raw_ecg_check), min_ptp=30.0, min_std=5.0, rail_low=20.0, rail_high=3280.0
                )

            if ecg_reason is not None and self.sensor_fallback:
                n_ecg = len(ecg) if ecg else (ECG_FS // 5)
                if not ecg_t or len(ecg_t) != n_ecg:
                    ecg_t = [dev_ms - (n_ecg - 1 - i) * (1000.0 / ECG_FS) for i in range(n_ecg)]
                self._seed_ecg_history(ecg_t[0])
                ecg = self.sim.generate_ecg(n_ecg, ECG_FS)
                lo = [0] * n_ecg
                self.sensor_mode["ecg"] = {"mode": "simulated", "reason": ecg_reason}
            else:
                self.sensor_mode["ecg"] = {"mode": "live" if ecg else "waiting", "reason": ecg_reason}

            # 2) Respiration (piezo) sensor fallback check
            resp_reason = None
            if not resp:
                resp_reason = "missing"
            elif len(self._raw_resp_check) >= RESP_FS * 2:
                resp_reason = is_flat_or_saturated(
                    list(self._raw_resp_check), min_ptp=15.0, min_std=3.0, rail_low=10.0, rail_high=3290.0
                )
            elif len(self._raw_resp_check) >= 4:
                # Immediately detect dead constant piezo (e.g. 141..143 mV) on startup packets
                if max(self._raw_resp_check) - min(self._raw_resp_check) <= 4.0:
                    resp_reason = "flatline"

            if resp_reason is not None and self.sensor_fallback:
                n_resp = len(resp) if resp else (RESP_FS // 5)
                if not resp_t or len(resp_t) != n_resp:
                    resp_t = [dev_ms - (n_resp - 1 - i) * (1000.0 / RESP_FS) for i in range(n_resp)]
                self._seed_resp_history(resp_t[0])
                resp = self.sim.generate_resp(n_resp, RESP_FS)
                self.sensor_mode["resp"] = {"mode": "simulated", "reason": resp_reason}
            else:
                self.sensor_mode["resp"] = {"mode": "live" if resp else "waiting", "reason": resp_reason}

            # 3) PPG / SpO2 (MAX30102) sensor fallback check
            ppg_reason = None
            if not raw_ppg_ok:
                ppg_reason = "sensor_not_found"
            elif n_ppg == 0:
                ppg_reason = "missing"
            elif (sum(ir) / len(ir)) < 50000:
                ppg_reason = "no_finger"
            elif len(self._raw_ppg_check) >= PPG_FS * 2:
                ppg_reason = is_flat_or_saturated(list(self._raw_ppg_check), min_ptp=10.0)

            effective_ppg_ok = raw_ppg_ok
            if ppg_reason is not None and self.sensor_fallback:
                n_ppg_eff = n_ppg if n_ppg > 0 else (PPG_FS // 5)
                if not ppg_t or len(ppg_t) != n_ppg_eff:
                    ppg_t = [dev_ms - (n_ppg_eff - 1 - i) * (1000.0 / PPG_FS) for i in range(n_ppg_eff)]
                self._seed_ppg_history(ppg_t[0])
                ir, red = self.sim.generate_ppg(n_ppg_eff, PPG_FS)
                effective_ppg_ok = True
                self.sensor_mode["ppg"] = {"mode": "simulated", "reason": ppg_reason}
            else:
                self.sensor_mode["ppg"] = {"mode": "live" if n_ppg > 0 else "waiting", "reason": ppg_reason}

            lo_count = sum(lo)
            self.status = {
                "id": dev,
                "seq": seq,
                "device_ms": p.get("ms"),
                "battery_v": batt_v,
                "rssi": rssi,
                "ppg_ok": effective_ppg_ok,
                "dropped": p.get("dropped"),
                "leads_off": lo_count > 0 if ecg else self.status.get("leads_off", True),
            }
            self.ecg.extend(zip(ecg_t, ecg, lo))
            self.resp.extend(zip(resp_t, resp))
            self.ppg.extend(zip(ppg_t, ir, red))
            w = self.writers
            w["ecg"].writerows((round(t, 1), v, l) for t, v, l in zip(ecg_t, ecg, lo))
            w["resp"].writerows((round(t, 1), v) for t, v in zip(resp_t, resp))
            w["ppg"].writerows((round(t, 1), a, b) for t, a, b in zip(ppg_t, ir, red))
            w["status"].writerow([pc_time, dev, seq, p.get("ms"), batt_v, rssi, int(effective_ppg_ok), p.get("dropped"), lo_count])
            for f in self.files.values():
                f.flush()

            if ecg:
                all_leads_off = lo_count == len(ecg)
                if all_leads_off and (not self.ml_ecg_buffer or all(v == 1 for v in self.ml_lead_buffer)):
                    self.ml_ecg_buffer.clear()
                    self.ml_lead_buffer.clear()
                    if self.ml_latest.get("state") in ("waiting", "lead_off", "rejected"):
                        self.ml_latest = {
                            "state": "lead_off",
                            "detail": "ECG leads off - attach electrodes to start 10 s ML prediction.",
                        }
                else:
                    self.ml_ecg_buffer.extend(ecg)
                    self.ml_lead_buffer.extend(lo)
                    if not all_leads_off and self.ml_latest.get("state") == "lead_off":
                        self.ml_latest = {
                            "state": "waiting",
                            "detail": "Collecting 10 s ECG window...",
                        }
                    while len(self.ml_ecg_buffer) >= ML_SEGMENT_SAMPLES:
                        ecg_window = self.ml_ecg_buffer[:ML_SEGMENT_SAMPLES]
                        lead_window = self.ml_lead_buffer[:ML_SEGMENT_SAMPLES]
                        del self.ml_ecg_buffer[:ML_SEGMENT_SAMPLES]
                        del self.ml_lead_buffer[:ML_SEGMENT_SAMPLES]
                        # Send up to 30 s of recent respiration so ml.vitals (>=15 s) can estimate rate.
                        resp_window = [v for _, v in list(self.resp)[-RESP_FS * 30:]]
                        self.ml_sequence += 1
                        batch = {
                            "ecg_adc_pin_mv": ecg_window,
                            "lead_off_fraction": (sum(lead_window) / len(lead_window)) if lead_window else 1.0,
                            "resp": resp_window,
                            "metrics": dict(self.metrics),
                            "sequence": self.ml_sequence,
                            "battery_v": self.status.get("battery_v"),
                            "rssi": self.status.get("rssi"),
                        }
                        try:
                            self.ml_queue.put_nowait(batch)
                        except queue.Full:
                            self.ml_latest = {
                                "state": "queue_full",
                                "detail": "ML forwarding queue is full; this segment was skipped.",
                            }

    def _run_local_ml(self, payload):
        try:
            from ml.inference import SignalQualityError, get_analyzer
        except Exception as e:
            return {"state": "error", "detail": f"Local ML unavailable: {e}"}

        try:
            analyzer = get_analyzer()
            res = analyzer.analyze(
                ecg=payload["ecg"],
                fs=payload["fs"],
                units=payload.get("units", "adc"),
                spo2=payload.get("spo2"),
                respiration_rate_bpm=payload.get("respiration_rate"),
                resp_signal=payload.get("resp"),
                resp_fs=payload.get("resp_fs"),
                heart_rate_ppg=payload.get("heart_rate_ppg"),
                lead_off=payload.get("lead_off", False),
                explain=True,
            )
        except SignalQualityError as e:
            return {
                "state": "rejected",
                "code": e.code,
                "detail": e.message,
                "source": "local",
            }
        except Exception as e:
            return {"state": "error", "detail": str(e), "source": "local"}

        rhythm = res["rhythm"]
        risk = res["risk"]
        vitals = res["vitals"]
        compact = {
            "segment_id": None,
            "session_id": None,
            "risk": risk["level"],
            "risk_score": risk["total"],
            "risk_reasons": risk.get("reasons", []),
            "rhythm": rhythm["label"],
            "confidence": round(rhythm["confidence"], 3),
            "hr": round(vitals["heart_rate_ecg"], 1) if vitals.get("heart_rate_ecg") else None,
            "hr_ppg": round(vitals["heart_rate_ppg"], 1) if vitals.get("heart_rate_ppg") else None,
            "spo2": round(vitals["spo2"], 1) if vitals.get("spo2") is not None else None,
            "respiration_rate": round(vitals["respiration_rate"], 1) if vitals.get("respiration_rate") is not None else None,
            "abnormal_beats": rhythm["abnormal_beats"],
            "beats": rhythm["beats_analysed"],
            "abnormal_burden": round(rhythm["abnormal_burden"], 4),
            "explanation": res.get("explanation"),
            "processing_ms": round(res["timings_ms"]["total_ms"], 1),
            "model_version": res["model_version"],
            "source": "local",
        }
        return {"state": "accepted", "source": "local", "result": compact}

    def ml_forward_loop(self):
        if self.ml_enabled:
            print(f"ML forwarding enabled: {BIOTWIN_API_URL} (device {BIOTWIN_DEVICE_ID})")
        else:
            print("Django ML bridge disabled (no device key); using local ML inference fallback.")
        while True:
            batch = self.ml_queue.get()
            try:
                # Firmware uses analogReadMilliVolts() at the AD8232 output pin.
                # Convert calibrated pin millivolts back to equivalent 12-bit ADC
                # counts; Django converts counts to electrode-level mV using the
                # configured ADC reference and AD8232 gain.
                adc_counts = [
                    max(0.0, min(ESP32_ADC_MAX, float(v) * ESP32_ADC_MAX / ESP32_ADC_VREF_MV))
                    for v in batch["ecg_adc_pin_mv"]
                ]
                payload = {
                    "ecg": adc_counts,
                    "fs": ECG_FS,
                    "units": "adc",
                    "sequence": batch["sequence"],
                    "lead_off": batch["lead_off_fraction"] > 0.20,
                    "explain": True,
                    "new_session": batch["sequence"] == 1,
                    "firmware": "esp32-ad8232-max30102",
                    "battery_v": batch["battery_v"],
                    "rssi": batch["rssi"],
                }
                if batch["resp"]:
                    payload["resp"] = batch["resp"]
                    payload["resp_fs"] = RESP_FS
                metrics = batch["metrics"]
                if metrics.get("breath_rate") is not None:
                    payload["respiration_rate"] = metrics["breath_rate"]
                if metrics.get("hr_ppg") is not None and metrics.get("finger"):
                    payload["heart_rate_ppg"] = metrics["hr_ppg"]
                if SEND_SPO2 and metrics.get("finger") and metrics.get("spo2_est") is not None:
                    if 50.0 <= float(metrics["spo2_est"]) <= 100.0:
                        payload["spo2"] = float(metrics["spo2_est"])

                if not self.ml_enabled:
                    res = self._run_local_ml(payload)
                    self.ml_latest = res
                    if res.get("state") == "accepted":
                        self.ml_last_prediction = res["result"]
                    continue

                body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                req = Request(
                    BIOTWIN_API_URL,
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "X-Device-ID": BIOTWIN_DEVICE_ID,
                        "X-Device-Key": BIOTWIN_DEVICE_KEY,
                    },
                    method="POST",
                )
                try:
                    with urlopen(req, timeout=25) as response:
                        result = json.loads(response.read().decode("utf-8"))
                        result["source"] = "django"
                        self.ml_latest = {"state": "accepted", "http_status": response.status, "source": "django", "result": result}
                        self.ml_last_prediction = result
                        print("Django ML segment accepted:", {k: result.get(k) for k in ("session_id", "rhythm", "risk", "hr", "abnormal_beats", "beats")})
                except HTTPError as e:
                    raw_err = e.read().decode("utf-8", errors="replace")
                    detail = raw_err
                    code = None
                    try:
                        err_json = json.loads(raw_err)
                        detail = err_json.get("detail") or err_json.get("error") or raw_err
                        code = err_json.get("code")
                    except ValueError:
                        pass
                    self.ml_latest = {"state": "rejected", "http_status": e.code, "code": code, "detail": detail, "source": "django"}
                    print(f"Django ML returned HTTP {e.code}: {detail}")
                except (URLError, TimeoutError, OSError) as e:
                    print("Django ML unreachable, falling back to local ML:", e)
                    res = self._run_local_ml(payload)
                    if res.get("state") == "accepted":
                        res["note"] = "Django unreachable; predicted locally"
                        self.ml_last_prediction = res["result"]
                    self.ml_latest = res
            except Exception as e:
                self.ml_latest = {"state": "error", "detail": str(e)}
                print("ML bridge error:", e)
            finally:
                self.ml_queue.task_done()

    def heartbeat_loop(self):
        if not self.ml_enabled:
            return
        while True:
            time.sleep(2.0)
            try:
                with self.lock:
                    if self.packets == 0:
                        continue
                    age = time.time() - self.last_rx if self.last_rx else None
                    ecg = list(self.ecg)[-ECG_FS:]
                    payload = {
                        "connected": age is not None and age < 2.0,
                        "leads_off": any(l for _, _, l in ecg) if ecg else bool(self.status.get("leads_off", True)),
                        "finger": bool(self.metrics.get("finger")),
                        "hr_ecg": self.metrics.get("hr_ecg"),
                        "hr_ppg": self.metrics.get("hr_ppg"),
                        "spo2_est": self.metrics.get("spo2_est"),
                        "breath_rate": self.metrics.get("breath_rate"),
                        "battery_v": self.status.get("battery_v"),
                        "rssi": self.status.get("rssi"),
                        "ml_buffer_s": round(len(self.ml_ecg_buffer) / ECG_FS, 1),
                        "ml_segment_s": ML_SEGMENT_SECONDS,
                        "ml_state": self.ml_latest.get("state"),
                        "ml_detail": self.ml_latest.get("detail"),
                        "packets": self.packets,
                        "missing_packets": self.missing,
                        "sensor_mode": {k: dict(v) for k, v in self.sensor_mode.items()},
                        "sensor_fallback": self.sensor_fallback,
                        "receiver_url": f"http://localhost:{self.port}",
                    }
                req = Request(
                    BIOTWIN_HEARTBEAT_URL,
                    data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Device-ID": BIOTWIN_DEVICE_ID,
                        "X-Device-Key": BIOTWIN_DEVICE_KEY,
                    },
                    method="POST",
                )
                with urlopen(req, timeout=3):
                    pass
            except Exception:
                pass

    def compute_metrics(self):
        with self.lock:
            ecg = list(self.ecg)[-ECG_FS * 8:]
            resp = [v for _, v in self.resp][-RESP_FS * 60:]
            ppg = list(self.ppg)[-PPG_FS * 8:]
            age = time.time() - self.last_rx
        hr_ecg = None
        if ecg and not any(l for _, _, l in ecg):
            hr_ecg = ecg_heart_rate([v for _, v, _ in ecg], ECG_FS)
        pm = ppg_metrics([a for _, a, _ in ppg], [b for _, _, b in ppg], PPG_FS)
        m = {
            "hr_ecg": hr_ecg,
            "hr_ppg": pm["hr"],
            "spo2_est": pm["spo2"],
            "breath_rate": breathing_rate(resp, RESP_FS),
            "finger": pm["finger"],
        }
        with self.lock:
            self.metrics = m
            if age < 3:
                self.writers["metrics"].writerow([
                    datetime.now().isoformat(timespec="seconds"),
                    m["hr_ecg"], m["hr_ppg"], m["spo2_est"], m["breath_rate"], int(m["finger"]),
                ])
                self.files["metrics"].flush()

    def metrics_loop(self):
        while True:
            try:
                self.compute_metrics()
            except Exception as e:
                print("metrics error:", e)
            time.sleep(1.0)

    def live(self):
        with self.lock:
            age = time.time() - self.last_rx if self.last_rx else None
            ecg = list(self.ecg)[-ECG_FS * 5:]
            resp = list(self.resp)[-RESP_FS * 30:]
            ppg = list(self.ppg)[-PPG_FS * 5:]
            return {
                "connected": age is not None and age < 2.0,
                "age_s": None if age is None else round(age, 1),
                "status": dict(self.status),
                "metrics": dict(self.metrics),
                "packets": self.packets,
                "missing_packets": self.missing,
                "session_dir": self.dir,
                "ml": dict(self.ml_latest),
                "ml_last_prediction": dict(self.ml_last_prediction) if self.ml_last_prediction else None,
                "ml_buffer_s": round(len(self.ml_ecg_buffer) / ECG_FS, 1),
                "ml_segment_s": ML_SEGMENT_SECONDS,
                "django_url": DJANGO_BASE_URL,
                "device_id": BIOTWIN_DEVICE_ID,
                "sensor_fallback": self.sensor_fallback,
                "sensor_mode": {k: dict(v) for k, v in self.sensor_mode.items()},
                "leads_off": any(l for _, _, l in ecg[-ECG_FS:]),
                "ecg": [v for _, v, _ in ecg],
                "resp": [v for _, v in resp],
                "ir": [a for _, a, _ in ppg],
            }

    def summary(self):
        with self.lock:
            age = time.time() - self.last_rx if self.last_rx else None
            return {
                "connected": age is not None and age < 2.0,
                "age_s": None if age is None else round(age, 1),
                "status": dict(self.status),
                "metrics": dict(self.metrics),
                "packets": self.packets,
                "missing_packets": self.missing,
                "ml": dict(self.ml_latest),
                "ml_last_prediction": dict(self.ml_last_prediction) if self.ml_last_prediction else None,
                "sensor_fallback": self.sensor_fallback,
                "sensor_mode": {k: dict(v) for k, v in self.sensor_mode.items()},
            }

    def close(self):
        with self.lock:
            for f in self.files.values():
                f.close()


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bio-Digital Twin - live</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--line:#262a33;--fg:#e8eaed;--mute:#8b93a1;--ecg:#4ade80;--resp:#60a5fa;--ppg:#f87171;--warn:#fbbf24;--bad:#f87171}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;justify-content:space-between;align-items:center;padding:14px 20px;border-bottom:1px solid var(--line);gap:12px;flex-wrap:wrap}
h1{font-size:18px;margin:0;font-weight:600}
.hdr-right{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.btn-link{font-size:12px;padding:5px 11px;border-radius:7px;background:#1f2937;color:#93c5fd;text-decoration:none;border:1px solid #334155}
.btn-link:hover{background:#293548}
#conn{font-size:13px;padding:4px 12px;border-radius:999px;background:#3a1d1d;color:#fca5a5}
#conn.ok{background:#14321f;color:#86efac}
.ml-card{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:14px 20px 0;padding:14px 16px}
.ml-top{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.verdict{font-size:22px;font-weight:700;padding:5px 14px;border-radius:999px;letter-spacing:.03em;background:#262a33;color:var(--fg)}
.verdict.Normal{background:#14321f;color:#4ade80;border:1px solid #22c55e55}
.verdict.Abnormal{background:#3a1d1d;color:#f87171;border:1px solid #ef444455}
.verdict.Wait{background:#2d2514;color:#fbbf24;border:1px solid #fbbf2455}
.risk-pill{font-size:12px;font-weight:600;padding:4px 10px;border-radius:999px;background:#262a33;color:var(--fg)}
.risk-pill.Low{background:#14321f;color:#86efac}
.risk-pill.Moderate{background:#3b290f;color:#fcd34d}
.risk-pill.High{background:#3a1d1d;color:#fca5a5}
.ml-meta{font-size:13px;color:var(--mute)}
.ml-bar-wrap{height:6px;background:#262a33;border-radius:999px;overflow:hidden;margin-top:10px}
.ml-bar-fill{height:100%;background:#60a5fa;width:0%;transition:width .25s ease}
.shap-list{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.shap-chip{font-size:12px;background:#111318;border:1px solid var(--line);border-radius:6px;padding:4px 8px;color:var(--fg)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;padding:14px 20px}
.tile{background:var(--card);border-radius:10px;padding:12px 14px}
.k{font-size:12px;color:var(--mute)}
.v{font-size:26px;font-weight:600;margin-top:4px;font-variant-numeric:tabular-nums}
.u{font-size:13px;color:var(--mute);margin-left:4px;font-weight:400}
.plot{background:var(--card);border-radius:10px;margin:0 20px 14px;padding:10px 14px}
.plot .k{display:flex;justify-content:space-between}
.warn{color:var(--warn)}
canvas{width:100%;height:150px;display:block;margin-top:6px}
footer{padding:4px 20px 18px;font-size:12px;color:var(--mute);line-height:1.6}
</style></head><body>
<header>
  <h1>Bio-Digital Twin &middot; live</h1>
  <div class="hdr-right">
    <label class="btn-link" style="display:inline-flex;align-items:center;gap:6px;cursor:pointer" title="When enabled, disconnected or flat sensors automatically stream normal resting waveforms">
      <input type="checkbox" id="fb_toggle" checked style="margin:0"> Auto normal fallback
    </label>
    <a class="btn-link" id="dj_dash" href="http://127.0.0.1:8000/" target="_blank" rel="noopener">Django Dashboard</a>
    <a class="btn-link" id="dj_sess" href="#" target="_blank" rel="noopener" style="display:none">Live Session</a>
    <span id="conn">waiting for ESP32...</span>
  </div>
</header>
<section class="ml-card">
  <div class="ml-top">
    <span id="ml_verdict" class="verdict Wait">WAITING</span>
    <span id="ml_risk" class="risk-pill" style="display:none"></span>
    <span id="ml_meta" class="ml-meta">Waiting for a 10 s ECG segment to classify Normal vs Abnormal...</span>
  </div>
  <div id="ml_shap" class="shap-list"></div>
  <div class="ml-bar-wrap"><div id="ml_bar" class="ml-bar-fill"></div></div>
  <div id="ml_buf" class="ml-meta" style="margin-top:6px;font-size:12px">10 s window buffer: 0.0 / 10 s</div>
</section>
<div class="tiles">
<div class="tile"><div class="k">Heart rate (ECG)</div><div class="v"><span id="hr_ecg">-</span><span class="u">bpm</span></div></div>
<div class="tile"><div class="k">Heart rate (PPG)</div><div class="v"><span id="hr_ppg">-</span><span class="u">bpm</span></div></div>
<div class="tile"><div class="k">SpO2 (rough estimate)</div><div class="v"><span id="spo2">-</span><span class="u">%</span></div></div>
<div class="tile"><div class="k">Breathing rate</div><div class="v"><span class="u" style="margin-left:0"></span><span id="br">-</span><span class="u">/min</span></div></div>
<div class="tile"><div class="k">Battery</div><div class="v"><span id="batt">-</span><span class="u" id="batt_u">V</span></div></div>
<div class="tile"><div class="k">Wi-Fi signal</div><div class="v"><span id="rssi">-</span><span class="u">dBm</span></div></div>
</div>
<div class="plot"><div class="k"><span>ECG &middot; last 5 s (mV)</span><span id="lo" class="warn"></span></div><canvas id="c_ecg"></canvas></div>
<div class="plot"><div class="k"><span>Respiration (piezo) &middot; last 30 s (mV)</span><span id="resp_mode" class="warn"></span></div><canvas id="c_resp"></canvas></div>
<div class="plot"><div class="k"><span>PPG infrared &middot; last 5 s</span><span id="finger" class="warn"></span></div><canvas id="c_ppg"></canvas></div>
<footer id="foot"></footer>
<script>
function draw(id,data,color){
  const c=document.getElementById(id),r=window.devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;
  if(c.width!==w*r||c.height!==h*r){c.width=w*r;c.height=h*r}
  const g=c.getContext('2d');g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);
  g.strokeStyle='#262a33';g.lineWidth=1;g.beginPath();
  for(let i=1;i<4;i++){const y=Math.round(h*i/4)+0.5;g.moveTo(0,y);g.lineTo(w,y)}
  g.stroke();
  if(!data||data.length<2)return;
  let lo=Infinity,hi=-Infinity;
  for(const v of data){if(v<lo)lo=v;if(v>hi)hi=v}
  if(hi-lo<2){hi+=1;lo-=1}
  const top=hi,bot=lo,pad=(hi-lo)*0.1;lo-=pad;hi+=pad;
  g.strokeStyle=color;g.lineWidth=1.5;g.beginPath();
  for(let i=0;i<data.length;i++){
    const x=i*(w-1)/(data.length-1),y=h-(data[i]-lo)/(hi-lo)*h;
    if(i)g.lineTo(x,y);else g.moveTo(x,y);
  }
  g.stroke();
  g.fillStyle='#8b93a1';g.font='11px system-ui';
  g.fillText(Math.round(top),4,12);g.fillText(Math.round(bot),4,h-4);
}
function put(id,v,d){document.getElementById(id).textContent=(v===null||v===undefined)?'-':Number(v).toFixed(d)}
function renderML(s){
  const ml=s.ml||{}, pred=(ml.state==='accepted'&&ml.result)?ml.result:s.ml_last_prediction;
  const vEl=document.getElementById('ml_verdict'), rEl=document.getElementById('ml_risk');
  const mEl=document.getElementById('ml_meta'), shEl=document.getElementById('ml_shap');
  const djDash=document.getElementById('dj_dash'), djSess=document.getElementById('dj_sess');
  if(s.django_url)djDash.href=s.django_url+'/';
  if(pred&&pred.session_id&&s.django_url){djSess.href=s.django_url+'/sessions/'+pred.session_id+'/';djSess.style.display='inline-block';djSess.textContent='Session #'+pred.session_id;}
  const buf=Number(s.ml_buffer_s||0), segS=Number(s.ml_segment_s||10);
  const pct=Math.max(0,Math.min(100,buf/segS*100));
  document.getElementById('ml_bar').style.width=pct.toFixed(0)+'%';
  document.getElementById('ml_buf').textContent='10 s ML window buffer: '+buf.toFixed(1)+' / '+segS+' s'+(s.device_id?' · Device: '+s.device_id:'');
  if(pred){
    const lbl=pred.rhythm||'Normal', conf=(Number(pred.confidence||0)*100).toFixed(1);
    vEl.textContent=lbl.toUpperCase();
    vEl.className='verdict '+lbl;
    rEl.style.display='inline-block';
    rEl.textContent=(pred.risk||'Low')+' risk · score '+(pred.risk_score??0);
    rEl.className='risk-pill '+(pred.risk||'Low');
    let msg='Confidence '+conf+'% · Abnormal beats: '+pred.abnormal_beats+'/'+pred.beats+' · ECG HR: '+(pred.hr!==null&&pred.hr!==undefined?pred.hr+' bpm':'-')+' · '+(pred.processing_ms??'-')+' ms ('+(pred.source||'ml')+')';
    if(ml.state==='rejected'||ml.state==='lead_off')msg+=' · Alert: '+(ml.detail||ml.state);
    mEl.textContent=msg;
    shEl.innerHTML='';
    if(pred.explanation&&pred.explanation.top_features){
      pred.explanation.top_features.slice(0,4).forEach(f=>{
        const sp=document.createElement('span');sp.className='shap-chip';
        const sign=f.shap>0?'+':'';
        sp.innerHTML='<strong>'+f.feature+'</strong> <span style="color:'+(f.shap>0?'#f87171':'#4ade80')+'">'+sign+f.shap.toFixed(3)+'</span>';
        shEl.appendChild(sp);
      });
    }
  }else{
    rEl.style.display='none';shEl.innerHTML='';
    if(ml.state==='lead_off'){vEl.textContent='LEADS OFF';vEl.className='verdict Wait';}
    else if(ml.state==='rejected'){vEl.textContent='SIGNAL QUALITY';vEl.className='verdict Wait';}
    else{vEl.textContent='WAITING';vEl.className='verdict Wait';}
    mEl.textContent=ml.detail||'Waiting for a 10 s ECG segment to classify Normal vs Abnormal...';
  }
}
async function tick(){
  const conn=document.getElementById('conn');
  try{
    const s=await (await fetch('/api/live',{cache:'no-store'})).json();
    const m=s.metrics||{},st=s.status||{};
    if(s.connected){conn.textContent='ESP32 connected · '+(st.id||'');conn.className='ok'}
    else{conn.textContent=s.age_s===null?'waiting for ESP32...':'no data for '+Math.round(s.age_s)+' s';conn.className=''}
    put('hr_ecg',m.hr_ecg,0);put('hr_ppg',m.hr_ppg,0);put('spo2',m.spo2_est,0);put('br',m.breath_rate,0);put('rssi',st.rssi,0);
    if(st.battery_v!==undefined&&st.battery_v!==null&&st.battery_v<2.5){document.getElementById('batt').textContent='USB';document.getElementById('batt_u').textContent=''}
    else{put('batt',st.battery_v,2);document.getElementById('batt_u').textContent='V'}
    const sm=s.sensor_mode||{};
    const fbEl=document.getElementById('fb_toggle');
    if(fbEl&&typeof s.sensor_fallback==='boolean')fbEl.checked=s.sensor_fallback;
    const ecgMode=sm.ecg||{}, respMode=sm.resp||{}, ppgMode=sm.ppg||{};
    const loEl=document.getElementById('lo');
    if(ecgMode.mode==='simulated'){loEl.textContent='Simulated normal ('+(ecgMode.reason||'fallback')+')';loEl.style.color='#60a5fa';}
    else{loEl.textContent=s.leads_off?'ECG leads off':'';loEl.style.color='';}
    const rEl=document.getElementById('resp_mode');
    if(respMode.mode==='simulated'){rEl.textContent='Simulated normal ('+(respMode.reason||'fallback')+')';rEl.style.color='#60a5fa';}
    else if(respMode.mode==='live'){rEl.textContent='Live piezo';rEl.style.color='#4ade80';}
    else{rEl.textContent='';}
    const fEl=document.getElementById('finger');
    if(ppgMode.mode==='simulated'){fEl.textContent='Simulated normal ('+(ppgMode.reason||'fallback')+')';fEl.style.color='#60a5fa';}
    else{fEl.textContent=st.ppg_ok===false?'MAX30102 not found':(m.finger?'':'no finger on sensor');fEl.style.color='';}
    renderML(s);
    draw('c_ecg',s.ecg,'#4ade80');draw('c_resp',s.resp,'#60a5fa');draw('c_ppg',s.ir,'#f87171');
    document.getElementById('foot').innerHTML='Packets received: '+s.packets+' &middot; missing packets: '+s.missing_packets+' &middot; samples dropped on ESP32: '+(st.dropped??'-')+'<br>Saving CSV files to: '+s.session_dir+'<br>Research prototype, not a medical device. SpO2 here is an uncalibrated estimate.';
  }catch(e){conn.textContent='receiver program not running';conn.className=''}
  setTimeout(tick,250);
}
document.getElementById('fb_toggle').addEventListener('change',async(ev)=>{
  try{
    await fetch('/api/fallback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({enabled:ev.target.checked})});
  }catch(e){}
});
tick();
</script></body></html>
"""


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def reply(self, code, body, ctype="application/json"):
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            path = self.path.split("?")[0]
            if path == "/api/fallback":
                try:
                    data = json.loads(raw.decode("utf-8") or "{}")
                    with store.lock:
                        store.sensor_fallback = bool(data.get("enabled", True))
                    self.reply(200, json.dumps({"ok": True, "sensor_fallback": store.sensor_fallback}))
                except Exception as e:
                    self.reply(400, json.dumps({"ok": False, "error": str(e)}))
                return
            if path != "/ingest":
                self.reply(404, '{"ok":false,"error":"not found"}')
                return
            try:
                store.ingest(json.loads(raw.decode("utf-8")))
            except Exception as e:
                self.reply(400, json.dumps({"ok": False, "error": str(e)}))
                return
            self.reply(200, '{"ok":true}')

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self.reply(200, PAGE, "text/html; charset=utf-8")
            elif path == "/api/live":
                self.reply(200, json.dumps(store.live()))
            elif path == "/api/latest":
                self.reply(200, json.dumps(store.summary()))
            else:
                self.reply(404, '{"ok":false,"error":"not found"}')

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Bio-Digital Twin receiver: collects ESP32 readings, saves CSV, serves a live dashboard.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data", default="bdt_data")
    args = ap.parse_args()

    store = Store(args.data, port=args.port)
    threading.Thread(target=store.metrics_loop, daemon=True).start()
    threading.Thread(target=store.ml_forward_loop, daemon=True).start()
    threading.Thread(target=store.heartbeat_loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(store))
    ip = lan_ip()
    print("=" * 60)
    print(" Bio-Digital Twin receiver is running")
    print(f" Dashboard:          http://localhost:{args.port}")
    print(f" Django ML UI:       {DJANGO_BASE_URL}")
    print(f" Put in ESP32 code:  SERVER_IP = \"{ip}\"   SERVER_PORT = {args.port}")
    print(f" Saving CSV to:      {store.dir}")
    print(f" Django ML bridge:   {'enabled -> ' + BIOTWIN_DEVICE_ID if store.ml_enabled else 'local ML fallback (run manage.py setup_live_bridge for Django sync)'}")
    print(" Press Ctrl+C to stop")
    print("=" * 60)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        store.close()
        print("Stopped. Files saved in", store.dir)


if __name__ == "__main__":
    main()
