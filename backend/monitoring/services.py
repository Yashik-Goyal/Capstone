from __future__ import annotations

import logging
import statistics
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from ml.inference import SignalQualityError, get_analyzer
from ml.preprocessing import to_millivolts
from ml.simulator import generate_normal_ecg_mv, generate_normal_resp_mv, is_flat_or_saturated

from .models import Device, MonitoringSession, Patient, QualityEvent, SegmentAnalysis

log = logging.getLogger("monitoring")


def apply_normal_fallbacks(data: dict) -> tuple[dict, dict]:
    """Replace missing/flat/disconnected sensor fields with normal resting adult data."""
    out = dict(data)
    fallbacks: dict[str, str] = {}
    fs = float(out.get("fs", 360))
    units = out.get("units", "mV")
    ecg = list(out.get("ecg") or [])
    lead_off = bool(out.get("lead_off", False))

    ecg_reason = None
    if lead_off:
        ecg_reason = "lead_off"
    elif len(ecg) < max(100, int(5 * fs)):
        ecg_reason = "missing_or_short"
    else:
        try:
            mv = to_millivolts(ecg, units).tolist()
            ecg_reason = is_flat_or_saturated(mv, min_ptp=0.05, min_std=0.01)
        except Exception:
            ecg_reason = "invalid"

    if ecg_reason is not None:
        out["ecg"] = generate_normal_ecg_mv(duration_s=10.0, fs=fs)
        out["units"] = "mV"
        out["lead_off"] = False
        fallbacks["ecg"] = ecg_reason

    resp = out.get("resp")
    resp_fs = out.get("resp_fs") or 25.0
    resp_rate = out.get("respiration_rate")
    resp_reason = None
    if not resp or len(resp) < int(15 * float(resp_fs)):
        resp_reason = "missing_or_short" if resp_rate is None else None
    else:
        max_abs = max(abs(float(v)) for v in resp)
        if max_abs > 5.0:
            resp_reason = is_flat_or_saturated(resp, min_ptp=15.0, min_std=3.0)
        else:
            resp_reason = is_flat_or_saturated(resp, min_ptp=0.1, min_std=0.02)

    if resp_reason is not None:
        out["resp"] = generate_normal_resp_mv(duration_s=25.0, fs=25.0)
        out["resp_fs"] = 25.0
        out["respiration_rate"] = 15.5
        fallbacks["resp"] = resp_reason

    if out.get("spo2") is None:
        out["spo2"] = 98.0
        fallbacks["spo2"] = "missing"

    if out.get("heart_rate_ppg") is None:
        out["heart_rate_ppg"] = 72.0
        fallbacks["heart_rate_ppg"] = "missing"

    return out, fallbacks


def analyze_payload(data: dict) -> dict:
    fallbacks: dict[str, str] = {}
    if data.get("fallback_normal"):
        data, fallbacks = apply_normal_fallbacks(data)
    res = get_analyzer().analyze(
        ecg=data["ecg"], fs=data["fs"], units=data.get("units", "mV"),
        spo2=data.get("spo2"), respiration_rate_bpm=data.get("respiration_rate"),
        resp_signal=data.get("resp"), resp_fs=data.get("resp_fs"),
        heart_rate_ppg=data.get("heart_rate_ppg"), lead_off=data.get("lead_off", False),
        explain=data.get("explain", True),
    )
    if fallbacks:
        res["sensor_fallbacks"] = fallbacks
    return res


def open_session(patient: Patient, device: Device | None, source: str, force_new=False,
                 notes: str = "") -> MonitoringSession:
    timeout = timedelta(seconds=settings.BIOTWIN["SESSION_IDLE_TIMEOUT_S"])
    now = timezone.now()
    qs = MonitoringSession.objects.filter(patient=patient, device=device, status=MonitoringSession.ACTIVE)
    for s in qs:
        idle_since = s.last_segment_at or s.started_at
        if force_new or now - idle_since > timeout:
            s.close()
        else:
            return s
    return MonitoringSession.objects.create(patient=patient, device=device, source=source, notes=notes)


def _segment_from_result(session, data, result) -> SegmentAnalysis:
    store_raw = settings.BIOTWIN["STORE_RAW_ECG"]
    return SegmentAnalysis.objects.create(
        session=session,
        sequence=data.get("sequence", 0),
        fs=data["fs"], units=data.get("units", "mV"), duration_s=result["duration_s"],
        ecg=data["ecg"] if store_raw else None,
        resp=data.get("resp") if store_raw else None, resp_fs=data.get("resp_fs"),
        heart_rate=result["vitals"]["heart_rate_ecg"], heart_rate_ppg=data.get("heart_rate_ppg"),
        spo2=data.get("spo2"), respiration_rate=result["vitals"]["respiration_rate"],
        rhythm_label=result["rhythm"]["label"], rhythm_confidence=result["rhythm"]["confidence"],
        beats_analysed=result["rhythm"]["beats_analysed"], abnormal_beats=result["rhythm"]["abnormal_beats"],
        abnormal_burden=result["rhythm"]["abnormal_burden"],
        risk_level=result["risk"]["level"], risk_score=result["risk"]["total"],
        result=result, processing_ms=result["timings_ms"]["total_ms"], model_version=result["model_version"],
    )


def ingest_segment(device: Device, data: dict, source: str = "device"):
    if device.patient is None:
        raise ValueError("Device is not assigned to a patient.")
    if data.get("fallback_normal"):
        data, _ = apply_normal_fallbacks(data)
    session = open_session(device.patient, device, source, force_new=data.get("new_session", False))
    Device.objects.filter(pk=device.pk).update(
        last_seen=timezone.now(), last_battery_v=data.get("battery_v"), last_rssi=data.get("rssi"),
        **({"firmware_version": data["firmware"]} if data.get("firmware") else {}))
    try:
        result = analyze_payload(data)
    except SignalQualityError as e:
        ev = QualityEvent.objects.create(session=session, device=device, code=e.code, message=e.message[:255])
        log.info("segment rejected for %s: %s", device.device_id, e.code)
        return None, ev
    with transaction.atomic():
        seg = _segment_from_result(session, data, result)
        session.last_segment_at = seg.created_at
        session.save(update_fields=["last_segment_at"])
    return seg, None


def compact_result(seg: SegmentAnalysis) -> dict:
    res = seg.result or {}
    risk = res.get("risk") or {}
    return {
        "segment_id": seg.pk, "session_id": seg.session_id,
        "risk": seg.risk_level, "risk_score": seg.risk_score,
        "risk_reasons": risk.get("reasons", []),
        "rhythm": seg.rhythm_label, "confidence": round(seg.rhythm_confidence, 3),
        "hr": round(seg.heart_rate, 1) if seg.heart_rate else None,
        "hr_ppg": round(seg.heart_rate_ppg, 1) if seg.heart_rate_ppg else None,
        "spo2": round(seg.spo2, 1) if seg.spo2 is not None else None,
        "respiration_rate": round(seg.respiration_rate, 1) if seg.respiration_rate is not None else None,
        "abnormal_beats": seg.abnormal_beats, "beats": seg.beats_analysed,
        "abnormal_burden": round(seg.abnormal_burden, 4),
        "explanation": res.get("explanation"),
        "processing_ms": round(seg.processing_ms, 1),
        "model_version": seg.model_version,
    }


DEVIATION_LIMITS = {"heart_rate": 15.0, "spo2": 3.0, "respiration_rate": 5.0, "abnormal_burden": 0.10}


def _median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


_LABELS = {"heart_rate": ("Heart rate", "bpm"), "spo2": ("SpO2", "%"),
           "respiration_rate": ("Respiration", "/min"), "abnormal_burden": ("Abnormal beats", "%")}


def _deviation_text(k, cur, base):
    name, unit = _LABELS[k]
    if k == "abnormal_burden":
        cur, base = 100 * cur, 100 * base
    return f"{name} {cur:.0f} {unit} vs personal baseline {base:.0f} {unit}"


def twin_state(patient: Patient, recent_n: int = 6) -> dict:
    segs = list(SegmentAnalysis.objects.filter(session__patient=patient)
                .order_by("created_at")
                .values("created_at", "heart_rate", "spo2", "respiration_rate", "abnormal_burden",
                        "risk_level", "duration_s"))
    keys = ["heart_rate", "spo2", "respiration_rate", "abnormal_burden"]
    state = {"patient": patient.code, "segments": len(segs),
             "monitored_minutes": round(sum(s["duration_s"] for s in segs) / 60, 1),
             "current": None, "baseline": None, "deviations": [], "latest_risk": None,
             "risk_distribution": {"Low": 0, "Moderate": 0, "High": 0}, "updated_at": None}
    if not segs:
        return state
    for s in segs:
        state["risk_distribution"][s["risk_level"]] += 1
    recent, earlier = segs[-recent_n:], segs[:-recent_n]
    cur = {}
    for k in keys:
        vals = [s[k] for s in recent if s[k] is not None]
        cur[k] = round(sum(vals) / len(vals), 3) if vals else None
    state["current"] = cur
    state["latest_risk"] = segs[-1]["risk_level"]
    state["updated_at"] = segs[-1]["created_at"]
    if len(earlier) >= recent_n:
        base = {k: _median([s[k] for s in earlier]) for k in keys}
        state["baseline"] = {k: (round(v, 3) if v is not None else None) for k, v in base.items()}
        for k, lim in DEVIATION_LIMITS.items():
            if cur.get(k) is not None and base.get(k) is not None and abs(cur[k] - base[k]) > lim:
                state["deviations"].append({"parameter": k, "current": round(cur[k], 3),
                                            "baseline": round(base[k], 3), "delta": round(cur[k] - base[k], 3),
                                            "text": _deviation_text(k, cur[k], base[k])})
    return state
