from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.management.base import BaseCommand

from monitoring.models import Device, Patient

DEMO = [
    ("P-001", "Demo subject A (MIT-BIH 100)", 69, "M", "biotwin-node-01", "100", 0, "stable"),
    ("P-002", "Demo subject B (MIT-BIH 208)", 23, "F", "biotwin-node-02", "208", 5, "stable"),
    ("P-003", "Demo subject C (MIT-BIH 119)", 51, "F", "biotwin-node-03", "119", 2, "desaturation"),
]


class Command(BaseCommand):
    help = "Create a demo login, patients and devices, then replay MIT-BIH records."

    def add_arguments(self, p):
        p.add_argument("--minutes", type=float, default=3.0)

    def handle(self, *a, minutes=3.0, **o):
        U = get_user_model()
        if not U.objects.filter(username="demo").exists():
            U.objects.create_superuser("demo", "demo@example.com", "demo-pass-2026")
            self.stdout.write("created superuser demo / demo-pass-2026 (change it!)")
        for code, name, age, sex, dev_id, rec, start, scen in DEMO:
            p, _ = Patient.objects.update_or_create(code=code, defaults={"display_name": name, "age": age, "sex": sex})
            d = Device.objects.filter(device_id=dev_id).first() or Device(device_id=dev_id, name=f"ESP32 node {dev_id[-2:]}")
            d.patient = p
            if not d.api_key_hash:
                d.set_new_api_key()
            d.save()
            call_command("replay_mitdb", device=dev_id, record=rec, start=start, minutes=minutes,
                         simulate_vitals=True, scenario=scen, backdate=True, adc=(rec == "119"),
                         stdout=self.stdout)
