from pathlib import Path

import numpy as np
import pytest

FIX = Path(__file__).parent / "fixtures" / "mitdb_excerpts.npz"


@pytest.fixture(scope="session")
def mitdb():
    d = np.load(FIX, allow_pickle=False)
    return {k: d[k] for k in d.files}


@pytest.fixture(autouse=True)
def _media_tmp(settings, tmp_path):
    settings.MEDIA_ROOT = tmp_path / "media"


@pytest.fixture
def staff_client(db, client, django_user_model):
    django_user_model.objects.create_user("clinician", password="pw-12345-x", is_staff=True)
    client.login(username="clinician", password="pw-12345-x")
    return client


@pytest.fixture
def device_with_key(db):
    from monitoring.models import Device, Patient
    p = Patient.objects.create(code="T-001", age=40, sex="F")
    d = Device(device_id="test-node", patient=p)
    key = d.set_new_api_key()
    d.save()
    return d, key


def seg_payload(ecg, **extra):
    data = {"ecg": [float(v) for v in ecg], "fs": 360, "units": "mV"}
    data.update(extra)
    return data
