import json
import time
import urllib.request
from datetime import timedelta

import numpy as np
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from ml.dataset import load_record
from ml.preprocessing import simulate_ad8232_adc as mv_to_adc
from monitoring.models import Device, MonitoringSession
from monitoring.services import ingest_segment


class Command(BaseCommand):
    help = "Replay an MIT-BIH record through the ingest pipeline as if it came from an ESP32 node."

    def add_arguments(self, p):
        p.add_argument("--device", required=True)
        p.add_argument("--record", default="208")
        p.add_argument("--start", type=float, default=0.0, help="start offset in minutes")
        p.add_argument("--minutes", type=float, default=2.0)
        p.add_argument("--segment-seconds", type=float, default=10.0)
        p.add_argument("--simulate-vitals", action="store_true")
        p.add_argument("--scenario", choices=["stable", "desaturation"], default="stable")
        p.add_argument("--adc", action="store_true", help="send AD8232-style raw ADC counts")
        p.add_argument("--url", help="POST to a running server instead of in-process")
        p.add_argument("--key", help="device key (required with --url)")
        p.add_argument("--realtime", action="store_true", help="sleep between segments")
        p.add_argument("--backdate", action="store_true",
                       help="(in-process) space segment timestamps segment-seconds apart, ending now")

    def handle(self, *a, **o):
        try:
            dev = Device.objects.select_related("patient").get(device_id=o["device"])
        except Device.DoesNotExist:
            raise CommandError("Unknown device - create it with `manage.py create_device`.")
        sig, fs, lead, _, _ = load_record(o["record"])
        seg_n = int(o["segment_seconds"] * fs)
        start = int(o["start"] * 60 * fs)
        n_segs = int(o["minutes"] * 60 / o["segment_seconds"])
        rng = np.random.default_rng(int(o["record"]))
        resp_fs = 25.0
        t0 = timezone.now() - timedelta(seconds=n_segs * o["segment_seconds"])
        ok = rejected = 0
        session_ids = set()
        for k in range(n_segs):
            a = start + k * seg_n
            ecg = sig[a:a + seg_n]
            if len(ecg) < seg_n:
                break
            payload = {"ecg": (mv_to_adc(ecg) if o["adc"] else np.round(ecg, 4)).tolist(), "fs": float(fs),
                       "units": "adc" if o["adc"] else "mV", "sequence": k, "firmware": "replay-1.0",
                       "battery_v": round(4.1 - 0.002 * k, 3), "rssi": int(-55 - rng.integers(0, 10)),
                       "new_session": k == 0}
            if o["simulate_vitals"]:
                frac = k / max(1, n_segs - 1)
                worse = o["scenario"] == "desaturation" and frac > 0.5
                rate = (16 + 10 * (frac - 0.5) * 2 if worse else 15) + rng.normal(0, 0.5)
                spo2 = (97 - 9 * (frac - 0.5) * 2 if worse else 97) + rng.normal(0, 0.4)
                tt = np.arange(int(2 * o["segment_seconds"] * resp_fs)) / resp_fs
                resp = np.sin(2 * np.pi * rate / 60 * tt + rng.uniform(0, 6.28)) + rng.normal(0, 0.15, tt.size)
                payload.update({"resp": np.round(resp, 3).tolist(), "resp_fs": resp_fs,
                                "spo2": round(float(np.clip(spo2, 70, 100)), 1),
                                "heart_rate_ppg": None})
            if o["url"]:
                if not o["key"]:
                    raise CommandError("--key is required with --url")
                req = urllib.request.Request(o["url"].rstrip("/") + "/api/v1/ingest/",
                                             data=json.dumps(payload).encode(), method="POST",
                                             headers={"Content-Type": "application/json",
                                                      "X-Device-ID": dev.device_id, "X-Device-Key": o["key"]})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        res = json.loads(r.read())
                        ok += 1
                        session_ids.add(res["session_id"])
                        self.stdout.write(f"[{k:3d}] {res['rhythm']:8s} risk={res['risk']:8s} hr={res['hr']} "
                                          f"abn={res['abnormal_beats']}/{res['beats']} {res['processing_ms']} ms")
                except urllib.error.HTTPError as e:
                    rejected += 1
                    self.stdout.write(f"[{k:3d}] rejected {e.code}: {e.read()[:120]!r}")
            else:
                seg, ev = ingest_segment(dev, payload, source="replay")
                if seg is None:
                    rejected += 1
                    self.stdout.write(f"[{k:3d}] rejected: {ev.code}")
                else:
                    ok += 1
                    session_ids.add(seg.session_id)
                    if o["backdate"]:
                        ts = t0 + timedelta(seconds=(k + 1) * o["segment_seconds"])
                        type(seg).objects.filter(pk=seg.pk).update(created_at=ts)
                        MonitoringSession.objects.filter(pk=seg.session_id).update(last_segment_at=ts)
                        if k == 0:
                            MonitoringSession.objects.filter(pk=seg.session_id).update(started_at=ts)
                    self.stdout.write(f"[{k:3d}] {seg.rhythm_label:8s} risk={seg.risk_level:8s} "
                                      f"hr={seg.heart_rate:.0f} abn={seg.abnormal_beats}/{seg.beats_analysed} "
                                      f"{seg.processing_ms:.0f} ms")
            if o["realtime"]:
                time.sleep(o["segment_seconds"])
        note = (f"Replay of MIT-BIH record {o['record']} ({lead}), from {o['start']} min. "
                + ("SpO2 and respiration are SIMULATED." if o["simulate_vitals"] else "No SpO2/respiration."))
        MonitoringSession.objects.filter(pk__in=session_ids).update(source="replay", notes=note)
        self.stdout.write(self.style.SUCCESS(f"{ok} segments stored, {rejected} rejected, sessions {sorted(session_ids)}"))
