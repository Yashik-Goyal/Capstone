from django.core.management.base import BaseCommand, CommandError

from monitoring.models import Device, Patient


class Command(BaseCommand):
    help = "Register an ESP32 sensor node (or rotate its key) and print its API key once."

    def add_arguments(self, parser):
        parser.add_argument("device_id")
        parser.add_argument("--patient", help="Patient code to assign (created if missing)")
        parser.add_argument("--name", default="")
        parser.add_argument("--rotate", action="store_true", help="Issue a new key for an existing device")

    def handle(self, device_id, patient=None, name="", rotate=False, **kw):
        dev = Device.objects.filter(device_id=device_id).first()
        if dev and not rotate:
            raise CommandError(f"Device {device_id} exists; use --rotate to issue a new key.")
        dev = dev or Device(device_id=device_id, name=name)
        if patient:
            dev.patient, _ = Patient.objects.get_or_create(code=patient)
        key = dev.set_new_api_key()
        dev.save()
        self.stdout.write(self.style.SUCCESS(f"Device {device_id} ready (patient: {dev.patient or 'unassigned'})"))
        self.stdout.write("Put these in firmware/esp32_biotwin/secrets.h:")
        self.stdout.write(f'  #define DEVICE_ID  "{device_id}"\n  #define DEVICE_KEY "{key}"')
