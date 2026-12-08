import json

import pytest
from django.urls import reverse

from monitoring.models import MonitoringSession, QualityEvent, SegmentAnalysis

from .conftest import seg_payload

FS = 360


def ten_s(x, start=0):
    return x[int(start * FS):int((start + 10) * FS)]


def post_json(client, url, data, **headers):
    return client.post(url, data=json.dumps(data), content_type="application/json", **headers)


def dev_headers(device, key):
    return {"HTTP_X_DEVICE_ID": device.device_id, "HTTP_X_DEVICE_KEY": key}


@pytest.mark.django_db
def test_health_endpoint(client):
    r = client.get(reverse("api-health"))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model"]["loaded"] is True


def test_analyze_endpoint_returns_risk(staff_client, mitdb):
    r = post_json(staff_client, reverse("api-analyze"),
                  seg_payload(ten_s(mitdb["ecg_208"]), spo2=97, respiration_rate=16))
    assert r.status_code == 200, r.content
    body = r.json()
    assert body["risk"]["level"] in {"Low", "Moderate", "High"}
    assert body["rhythm"]["label"] in {"Normal", "Abnormal"}
    assert body["explanation"]["top_features"]
    assert "not a medical diagnosis" in body["disclaimer"]


@pytest.mark.django_db
def test_analyze_requires_authentication(client, mitdb):
    r = post_json(client, reverse("api-analyze"), seg_payload(ten_s(mitdb["ecg_100"])))
    assert r.status_code in (401, 403)


def test_analyze_validates_payload(staff_client):
    r = post_json(staff_client, reverse("api-analyze"), {"ecg": [0.1] * 50, "fs": 360})
    assert r.status_code == 400
    r = post_json(staff_client, reverse("api-analyze"), {"ecg": [0.1] * 4000, "fs": 360, "resp": [0.1] * 100})
    assert r.status_code == 400 and "resp_fs" in r.json()


def test_analyze_signal_quality_422(staff_client):
    r = post_json(staff_client, reverse("api-analyze"), {"ecg": [0.0] * 3600, "fs": 360})
    assert r.status_code == 422 and r.json()["code"] == "flatline"


@pytest.mark.django_db
def test_ingest_rejects_bad_credentials(client, device_with_key, mitdb):
    dev, key = device_with_key
    url = reverse("api-ingest")
    assert post_json(client, url, seg_payload(ten_s(mitdb["ecg_100"]))).status_code in (401, 403)
    assert post_json(client, url, seg_payload(ten_s(mitdb["ecg_100"])),
                     **dev_headers(dev, "wrong-key")).status_code == 401


@pytest.mark.django_db
def test_ingest_persists_segment_round_trip(client, device_with_key, mitdb):
    dev, key = device_with_key
    payload = seg_payload(ten_s(mitdb["ecg_119"]), spo2=96.5, sequence=7, battery_v=3.95, rssi=-61)
    r = post_json(client, reverse("api-ingest"), payload, **dev_headers(dev, key))
    assert r.status_code == 201, r.content
    body = r.json()
    seg = SegmentAnalysis.objects.get(pk=body["segment_id"])
    assert seg.session.patient == dev.patient
    assert seg.spo2 == 96.5 and seg.sequence == 7
    assert seg.rhythm_label == body["rhythm"] and seg.risk_level == body["risk"]
    assert len(seg.ecg) == len(payload["ecg"]) and seg.ecg[100] == pytest.approx(payload["ecg"][100])
    dev.refresh_from_db()
    assert dev.last_battery_v == 3.95 and dev.last_seen is not None


@pytest.mark.django_db
def test_consecutive_segments_share_a_session(client, device_with_key, mitdb):
    dev, key = device_with_key
    ids = set()
    for k in range(3):
        r = post_json(client, reverse("api-ingest"), seg_payload(ten_s(mitdb["ecg_100"], 10 * k), sequence=k),
                      **dev_headers(dev, key))
        ids.add(r.json()["session_id"])
    assert len(ids) == 1
    assert MonitoringSession.objects.get(pk=ids.pop()).segments.count() == 3


@pytest.mark.django_db
def test_new_session_flag_closes_previous(client, device_with_key, mitdb):
    dev, key = device_with_key
    a = post_json(client, reverse("api-ingest"), seg_payload(ten_s(mitdb["ecg_100"])), **dev_headers(dev, key)).json()
    b = post_json(client, reverse("api-ingest"), seg_payload(ten_s(mitdb["ecg_100"], 10), new_session=True),
                  **dev_headers(dev, key)).json()
    assert a["session_id"] != b["session_id"]
    assert MonitoringSession.objects.get(pk=a["session_id"]).status == "closed"


@pytest.mark.django_db
def test_ingest_lead_off_is_logged_and_rejected(client, device_with_key, mitdb):
    dev, key = device_with_key
    r = post_json(client, reverse("api-ingest"), seg_payload(ten_s(mitdb["ecg_100"]), lead_off=True),
                  **dev_headers(dev, key))
    assert r.status_code == 422 and r.json()["retry"] is True
    assert QualityEvent.objects.filter(device=dev, code="lead_off").count() == 1
    assert SegmentAnalysis.objects.count() == 0


@pytest.mark.django_db
def test_device_cannot_read_patient_data(client, device_with_key):
    dev, key = device_with_key
    assert client.get(reverse("api-patients"), **dev_headers(dev, key)).status_code == 403


def _fill_session(client, dev, key, mitdb, n=4):
    for k in range(n):
        r = post_json(client, reverse("api-ingest"),
                      seg_payload(ten_s(mitdb["ecg_208"], 10 * k), spo2=97, respiration_rate=15, sequence=k),
                      **dev_headers(dev, key))
        assert r.status_code == 201
    return r.json()["session_id"]


def test_session_detail_and_twin(staff_client, device_with_key, mitdb):
    dev, key = device_with_key
    sid = _fill_session(staff_client, dev, key, mitdb)
    r = staff_client.get(reverse("api-session", args=[sid]))
    assert r.status_code == 200
    body = r.json()
    assert len(body["segments"]) == 4 and body["latest"]["result"]["ecg_preview"]["mv"]
    assert body["twin"]["segments"] == 4
    twin = staff_client.get(reverse("api-patient-twin", args=[dev.patient_id])).json()
    assert twin["current"]["spo2"] == 97


def test_pdf_report_generation(staff_client, device_with_key, mitdb):
    dev, key = device_with_key
    sid = _fill_session(staff_client, dev, key, mitdb, n=3)
    r = staff_client.get(reverse("api-session-report", args=[sid]))
    assert r.status_code == 200 and r["Content-Type"] == "application/pdf"
    pdf = b"".join(r.streaming_content)
    assert pdf.startswith(b"%PDF") and len(pdf) > 20_000


@pytest.mark.django_db
def test_twin_detects_deviation_from_personal_baseline(device_with_key):
    from django.utils import timezone
    from monitoring.services import twin_state
    dev, _ = device_with_key
    s = MonitoringSession.objects.create(patient=dev.patient, device=dev)
    base = dict(session=s, fs=360, duration_s=10, rhythm_label="Normal", rhythm_confidence=0.9,
                beats_analysed=12, abnormal_beats=0, abnormal_burden=0.0, risk_level="Low", risk_score=0,
                result={}, processing_ms=50, model_version="t")
    for k in range(12):
        SegmentAnalysis.objects.create(created_at=timezone.now(), heart_rate=70 if k < 6 else 100, spo2=97,
                                       respiration_rate=15, **base)
    st = twin_state(dev.patient)
    assert st["baseline"]["heart_rate"] == 70
    assert any(d["parameter"] == "heart_rate" for d in st["deviations"])


def test_dashboard_requires_login(client, staff_client):
    from django.test import Client
    assert Client().get(reverse("dashboard")).status_code == 302
    assert staff_client.get(reverse("dashboard")).status_code == 200
