import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from monitoring.models import Device, Patient


class Command(BaseCommand):
    help = "Ensure the live ESP32 device is registered and write .biotwin_bridge.json for bdt_server.py."

    def add_arguments(self, parser):
        parser.add_argument("--device", default="bdt-node-01", help="ESP32 device_id (default: bdt-node-01)")
        parser.add_argument("--patient", default=None, help="Patient code to assign (default: keep existing or P-LIVE)")
        parser.add_argument("--api-url", default="http://127.0.0.1:8000/api/v1/ingest/")
        parser.add_argument("--output", default=str(settings.PROJECT_ROOT / ".biotwin_bridge.json"))
        parser.add_argument("--force-rotate", action="store_true", help="Always issue a new device API key")

    def handle(self, *args, **options):
        device_id = options["device"]
        patient_code = options["patient"]
        api_url = options["api_url"]
        out_path = Path(options["output"])
        force_rotate = options["force_rotate"]

        dev = Device.objects.select_related("patient").filter(device_id=device_id).first()
        if dev is None:
            dev = Device(device_id=device_id, name="Live ESP32 Sensor Node")

        if patient_code:
            patient, _ = Patient.objects.get_or_create(
                code=patient_code,
                defaults={"display_name": f"Live Subject ({patient_code})"},
            )
            dev.patient = patient
        elif dev.patient is None:
            patient, _ = Patient.objects.get_or_create(
                code="P-LIVE",
                defaults={"display_name": "Live Hardware Subject"},
            )
            dev.patient = patient

        existing_key = None
        if out_path.exists() and not force_rotate:
            try:
                saved = json.loads(out_path.read_text(encoding="utf-8"))
                if saved.get("device_id") == device_id and saved.get("device_key"):
                    if dev.api_key_hash and dev.check_key(saved["device_key"]):
                        existing_key = saved["device_key"]
            except (OSError, ValueError):
                pass

        if existing_key:
            key = existing_key
        else:
            key = dev.set_new_api_key()

        dev.is_active = True
        dev.save()

        payload = {
            "api_url": api_url,
            "device_id": dev.device_id,
            "device_key": key,
            "patient_code": dev.patient.code if dev.patient else None,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        self.stdout.write(
            self.style.SUCCESS(
                f"Live bridge ready: device={dev.device_id} patient={dev.patient.code} config={out_path}"
            )
        )
