import json
import sys
from pathlib import Path

import numpy as np
import pytest
from django.core.management import call_command
from django.urls import reverse
from scipy.signal import resample_poly

from ml.preprocessing import simulate_ad8232_adc
from monitoring.models import Device

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bdt_server  # noqa: E402


def _post_json(client, url, data, **headers):
    return client.post(url, data=json.dumps(data), content_type="application/json", **headers)


def _dev_headers(device, key):
    return {"HTTP_X_DEVICE_ID": device.device_id, "HTTP_X_DEVICE_KEY": key}


@pytest.mark.django_db
def test_heartbeat_and_live_status_round_trip(client, staff_client, device_with_key, mitdb):
    dev, key = device_with_key
    hb_payload = {
        "connected": True,
        "leads_off": False,
        "finger": True,
        "hr_ecg": 72.5,
        "hr_ppg": 73.0,
        "spo2_est": 98.0,
        "breath_rate": 15.0,
        "battery_v": 4.05,
        "rssi": -54,
        "ml_buffer_s": 6.4,
        "ml_segment_s": 10.0,
        "ml_state": "waiting",
        "packets": 50,
        "missing_packets": 0,
        "receiver_url": "http://localhost:8765",
    }
    r = _post_json(client, reverse("api-heartbeat"), hb_payload, **_dev_headers(dev, key))
    assert r.status_code == 200
    assert r.json()["ok"] is True

    dev.refresh_from_db()
    assert dev.last_battery_v == pytest.approx(4.05)
    assert dev.last_rssi == -54
    assert dev.last_seen is not None

    # Ingest a real 10 s segment so live-status includes an ML Normal/Abnormal prediction.
    ecg_10s = mitdb["ecg_119"][20 * 360:30 * 360]
    ing = _post_json(
        client,
        reverse("api-ingest"),
        {"ecg": [float(v) for v in ecg_10s], "fs": 360, "units": "mV", "spo2": 97.5, "respiration_rate": 16.0},
        **_dev_headers(dev, key),
    )
    assert ing.status_code == 201
    ing_body = ing.json()
    assert ing_body["rhythm"] == "Abnormal"
    assert ing_body["spo2"] == 97.5
    assert ing_body["respiration_rate"] == 16.0
    assert ing_body["explanation"]["top_features"]

    # Unauthenticated client cannot read live-status
    from django.test import Client
    assert Client().get(reverse("api-live-status")).status_code in (401, 403)

    live_resp = staff_client.get(reverse("api-live-status"))
    assert live_resp.status_code == 200
    body = live_resp.json()
    match = next(d for d in body["devices"] if d["device_id"] == dev.device_id)
    assert match["online"] is True
    assert match["live"]["hr_ecg"] == 72.5
    assert match["live"]["ml_buffer_s"] == 6.4
    assert match["latest_segment"]["rhythm_label"] == "Abnormal"
    assert match["latest_segment"]["explanation"]["top_features"]


@pytest.mark.django_db
def test_setup_live_bridge_creates_and_preserves_key(tmp_path):
    cfg_path = tmp_path / ".biotwin_bridge.json"
    call_command("setup_live_bridge", device="bdt-node-01", patient="P-TEST", output=str(cfg_path))
    assert cfg_path.exists()
    first = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert first["device_id"] == "bdt-node-01"
    assert first["patient_code"] == "P-TEST"
    dev = Device.objects.get(device_id="bdt-node-01")
    assert dev.check_key(first["device_key"])

    # Second run without --force-rotate preserves the working key
    call_command("setup_live_bridge", device="bdt-node-01", output=str(cfg_path))
    second = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert second["device_key"] == first["device_key"]


def _mv_to_esp32_pin_mv(ecg_360, seconds=10):
    ecg_250 = resample_poly(ecg_360[:seconds * 360], 25, 36)
    adc = simulate_ad8232_adc(ecg_250)
    return [int(round(c * bdt_server.ESP32_ADC_VREF_MV / bdt_server.ESP32_ADC_MAX)) for c in adc]


def test_bdt_server_store_buffers_and_predicts_normal_vs_abnormal_locally(tmp_path, mitdb):
    store = bdt_server.Store(str(tmp_path), port=8765)
    try:
        # 1) With fallback disabled, lead-off packet clears buffer and gives immediate lead_off status
        store.sensor_fallback = False
        store.ingest({
            "id": "bdt-node-01",
            "seq": 1,
            "ms": 1000,
            "batt_v": 0.28,
            "rssi": -51,
            "ppg_ok": True,
            "dropped": 0,
            "ecg_t": [1000, 1196],
            "ecg": [1650] * 50,
            "lo": "1" * 50,
            "resp_t": [1000, 1160],
            "resp": [142] * 5,
            "ppg_t": [1000, 1190],
            "ir": [450] * 20,
            "red": [550] * 20,
        })
        assert store.ml_latest["state"] == "lead_off"
        assert store.ml_queue.empty()

        # 2) Feed 10 s of Normal ECG (MIT-BIH 100) in 200 ms packets (50 samples each)
        normal_pin_mv = _mv_to_esp32_pin_mv(mitdb["ecg_100"][20 * 360:], seconds=10)
        for i in range(0, len(normal_pin_mv), 50):
            chunk = normal_pin_mv[i:i + 50]
            store.ingest({
                "id": "bdt-node-01",
                "seq": 2 + i // 50,
                "ms": 2000 + i * 4,
                "batt_v": 4.0,
                "rssi": -50,
                "ppg_ok": True,
                "dropped": 0,
                "ecg_t": [2000 + i * 4, 2000 + (i + len(chunk) - 1) * 4],
                "ecg": chunk,
                "lo": "0" * len(chunk),
                "resp_t": [2000 + i * 4, 2000 + i * 4 + 160],
                "resp": [500] * 5,
                "ppg_t": [2000 + i * 4, 2000 + i * 4 + 190],
                "ir": [80000] * 20,
                "red": [70000] * 20,
            })

        batch_norm = store.ml_queue.get_nowait()
        adc_norm = [
            max(0.0, min(bdt_server.ESP32_ADC_MAX, float(v) * bdt_server.ESP32_ADC_MAX / bdt_server.ESP32_ADC_VREF_MV))
            for v in batch_norm["ecg_adc_pin_mv"]
        ]
        res_norm = store._run_local_ml({"ecg": adc_norm, "fs": 250, "units": "adc", "lead_off": False})
        assert res_norm["state"] == "accepted"
        assert res_norm["result"]["rhythm"] == "Normal"

        # 3) Feed 10 s of Abnormal ECG (MIT-BIH 119 with PVCs)
        abn_pin_mv = _mv_to_esp32_pin_mv(mitdb["ecg_119"][20 * 360:], seconds=10)
        for i in range(0, len(abn_pin_mv), 50):
            chunk = abn_pin_mv[i:i + 50]
            store.ingest({
                "id": "bdt-node-01",
                "seq": 100 + i // 50,
                "ms": 15000 + i * 4,
                "batt_v": 4.0,
                "rssi": -50,
                "ppg_ok": True,
                "dropped": 0,
                "ecg_t": [15000 + i * 4, 15000 + (i + len(chunk) - 1) * 4],
                "ecg": chunk,
                "lo": "0" * len(chunk),
                "resp_t": [15000 + i * 4, 15000 + i * 4 + 160],
                "resp": [500] * 5,
                "ppg_t": [15000 + i * 4, 15000 + i * 4 + 190],
                "ir": [80000] * 20,
                "red": [70000] * 20,
            })

        batch_abn = store.ml_queue.get_nowait()
        adc_abn = [
            max(0.0, min(bdt_server.ESP32_ADC_MAX, float(v) * bdt_server.ESP32_ADC_MAX / bdt_server.ESP32_ADC_VREF_MV))
            for v in batch_abn["ecg_adc_pin_mv"]
        ]
        res_abn = store._run_local_ml({"ecg": adc_abn, "fs": 250, "units": "adc", "lead_off": False})
        assert res_abn["state"] == "accepted"
        assert res_abn["result"]["rhythm"] == "Abnormal"
        assert res_abn["result"]["abnormal_beats"] >= 2
    finally:
        store.close()


def test_bdt_server_sensor_fallback_all_dead_or_missing_cases(tmp_path, mitdb):
    store = bdt_server.Store(str(tmp_path), port=8765)
    try:
        assert store.sensor_fallback is True
        # Case A: All sensors connected on ESP32 but none giving real body data
        # (ECG leads off, piezo flat at 142 mV, MAX30102 no finger at ~450)
        for k in range(50):
            store.ingest({
                "id": "bdt-node-01",
                "seq": 1 + k,
                "ms": 1000 + k * 200,
                "batt_v": None,
                "rssi": None,
                "ppg_ok": True,
                "dropped": 0,
                "ecg_t": [1000 + k * 200, 1196 + k * 200],
                "ecg": [1600] * 50,
                "lo": "1" * 50,
                "resp_t": [1000 + k * 200, 1160 + k * 200],
                "resp": [142] * 5,
                "ppg_t": [1000 + k * 200, 1190 + k * 200],
                "ir": [450] * 20,
                "red": [550] * 20,
            })

        assert store.sensor_mode["ecg"] == {"mode": "simulated", "reason": "leads_off"}
        assert store.sensor_mode["resp"] == {"mode": "simulated", "reason": "flatline"}
        assert store.sensor_mode["ppg"] == {"mode": "simulated", "reason": "no_finger"}
        assert store.status["battery_v"] == 3.95
        assert store.status["rssi"] == -55

        store.compute_metrics()
        assert store.metrics["finger"] is True
        assert 60.0 <= store.metrics["hr_ecg"] <= 85.0
        assert 60.0 <= store.metrics["hr_ppg"] <= 85.0
        assert 95.0 <= store.metrics["spo2_est"] <= 100.0
        assert 12.0 <= store.metrics["breath_rate"] <= 20.0

        batch = store.ml_queue.get_nowait()
        adc = [
            max(0.0, min(bdt_server.ESP32_ADC_MAX, float(v) * bdt_server.ESP32_ADC_MAX / bdt_server.ESP32_ADC_VREF_MV))
            for v in batch["ecg_adc_pin_mv"]
        ]
        res = store._run_local_ml({
            "ecg": adc,
            "fs": 250,
            "units": "adc",
            "resp": batch["resp"],
            "resp_fs": bdt_server.RESP_FS,
            "spo2": store.metrics["spo2_est"],
            "heart_rate_ppg": store.metrics["hr_ppg"],
            "lead_off": False,
        })
        assert res["state"] == "accepted"
        assert res["result"]["rhythm"] == "Normal"
        assert res["result"]["risk"] == "Low"
        assert 12.0 <= res["result"]["respiration_rate"] <= 20.0

        # Case B: Missing arrays & MAX30102 missing
        store.ingest({"id": "bdt-node-01", "seq": 51, "ppg_ok": False, "ecg": [], "resp": [], "ir": [], "red": []})
        assert store.sensor_mode["ecg"] == {"mode": "simulated", "reason": "missing"}
        assert store.sensor_mode["resp"] == {"mode": "simulated", "reason": "missing"}
        assert store.sensor_mode["ppg"] == {"mode": "simulated", "reason": "sensor_not_found"}

        # Case C: Mixed mode — real abnormal ECG passes through untouched while dead piezo stays simulated
        while not store.ml_queue.empty():
            store.ml_queue.get_nowait()
        store.ml_ecg_buffer.clear()
        store.ml_lead_buffer.clear()
        store._raw_ecg_check.clear()

        abn_pin_mv = _mv_to_esp32_pin_mv(mitdb["ecg_119"][20 * 360:], seconds=10)
        for i in range(0, len(abn_pin_mv), 50):
            chunk = abn_pin_mv[i:i + 50]
            store.ingest({
                "id": "bdt-node-01",
                "seq": 60 + i // 50,
                "ms": 20000 + i * 4,
                "batt_v": 4.0,
                "rssi": -50,
                "ppg_ok": False,
                "dropped": 0,
                "ecg_t": [20000 + i * 4, 20000 + (i + len(chunk) - 1) * 4],
                "ecg": chunk,
                "lo": "0" * len(chunk),
                "resp_t": [20000 + i * 4, 20000 + i * 4 + 160],
                "resp": [142] * 5,
                "ir": [],
                "red": [],
            })

        assert store.sensor_mode["ecg"]["mode"] == "live"
        assert store.sensor_mode["resp"]["mode"] == "simulated"
        assert store.sensor_mode["ppg"]["mode"] == "simulated"
        mixed_batch = store.ml_queue.get_nowait()
        mixed_adc = [
            max(0.0, min(bdt_server.ESP32_ADC_MAX, float(v) * bdt_server.ESP32_ADC_MAX / bdt_server.ESP32_ADC_VREF_MV))
            for v in mixed_batch["ecg_adc_pin_mv"]
        ]
        res_mixed = store._run_local_ml({"ecg": mixed_adc, "fs": 250, "units": "adc", "lead_off": False})
        assert res_mixed["state"] == "accepted"
        assert res_mixed["result"]["rhythm"] == "Abnormal"
    finally:
        store.close()


@pytest.mark.django_db
def test_django_analyze_and_ingest_fallback_normal(client, staff_client, device_with_key):
    # Direct /api/v1/analyze/ with dead/missing sensors + fallback_normal=True
    r = _post_json(
        staff_client,
        reverse("api-analyze"),
        {"ecg": [], "fs": 250, "lead_off": True, "resp": [142.0] * 200, "resp_fs": 25, "fallback_normal": True},
    )
    assert r.status_code == 200, r.content
    body = r.json()
    assert body["rhythm"]["label"] == "Normal"
    assert body["risk"]["level"] == "Low"
    assert body["vitals"]["spo2"] == 98.0
    assert body["vitals"]["heart_rate_ppg"] == 72.0
    assert 12.0 <= body["vitals"]["respiration_rate"] <= 20.0
    assert set(body["sensor_fallbacks"]) == {"ecg", "resp", "spo2", "heart_rate_ppg"}

    # Direct /api/v1/ingest/ with flatline ECG + fallback_normal=True
    dev, key = device_with_key
    ing = _post_json(
        client,
        reverse("api-ingest"),
        {"ecg": [0.0] * 2500, "fs": 250, "units": "mV", "fallback_normal": True},
        **_dev_headers(dev, key),
    )
    assert ing.status_code == 201, ing.content
    ing_body = ing.json()
    assert ing_body["rhythm"] == "Normal"
    assert ing_body["spo2"] == 98.0
    assert 12.0 <= ing_body["respiration_rate"] <= 20.0
