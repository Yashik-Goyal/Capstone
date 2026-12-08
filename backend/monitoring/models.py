from __future__ import annotations

import hashlib
import secrets

from django.db import models
from django.utils import timezone


class Patient(models.Model):
    SEX_CHOICES = [("M", "Male"), ("F", "Female"), ("O", "Other"), ("U", "Not stated")]

    code = models.CharField(max_length=32, unique=True, help_text="Pseudonymous identifier, e.g. P-001")
    display_name = models.CharField(max_length=100, blank=True)
    age = models.PositiveSmallIntegerField(null=True, blank=True)
    sex = models.CharField(max_length=1, choices=SEX_CHOICES, default="U")
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["code"]

    def __str__(self):
        return self.display_name or self.code


class Device(models.Model):
    device_id = models.CharField(max_length=64, unique=True)
    name = models.CharField(max_length=100, blank=True)
    patient = models.ForeignKey(Patient, null=True, blank=True, on_delete=models.SET_NULL,
                                related_name="devices")
    api_key_hash = models.CharField(max_length=64, editable=False)
    is_active = models.BooleanField(default=True)
    firmware_version = models.CharField(max_length=32, blank=True)
    last_seen = models.DateTimeField(null=True, blank=True)
    last_battery_v = models.FloatField(null=True, blank=True)
    last_rssi = models.IntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name or self.device_id

    @staticmethod
    def hash_key(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def set_new_api_key(self) -> str:
        key = secrets.token_urlsafe(24)
        self.api_key_hash = self.hash_key(key)
        return key

    def check_key(self, key: str) -> bool:
        return secrets.compare_digest(self.api_key_hash, self.hash_key(key or ""))


class MonitoringSession(models.Model):
    ACTIVE, CLOSED = "active", "closed"
    SOURCE_CHOICES = [("device", "ESP32 device"), ("api", "API upload"), ("replay", "MIT-BIH replay")]

    patient = models.ForeignKey(Patient, on_delete=models.CASCADE, related_name="sessions")
    device = models.ForeignKey(Device, null=True, blank=True, on_delete=models.SET_NULL,
                               related_name="sessions")
    source = models.CharField(max_length=10, choices=SOURCE_CHOICES, default="device")
    status = models.CharField(max_length=10, choices=[(ACTIVE, "Active"), (CLOSED, "Closed")], default=ACTIVE)
    started_at = models.DateTimeField(default=timezone.now)
    ended_at = models.DateTimeField(null=True, blank=True)
    last_segment_at = models.DateTimeField(null=True, blank=True)
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ["-started_at"]

    def __str__(self):
        return f"Session {self.pk} - {self.patient}"

    def close(self):
        self.status = self.CLOSED
        self.ended_at = self.last_segment_at or timezone.now()
        self.save(update_fields=["status", "ended_at"])


class SegmentAnalysis(models.Model):
    RISK_CHOICES = [("Low", "Low"), ("Moderate", "Moderate"), ("High", "High")]

    session = models.ForeignKey(MonitoringSession, on_delete=models.CASCADE, related_name="segments")
    created_at = models.DateTimeField(default=timezone.now, db_index=True)
    sequence = models.PositiveIntegerField(default=0, help_text="Device-side segment counter")
    fs = models.FloatField()
    units = models.CharField(max_length=4, default="mV")
    duration_s = models.FloatField()
    ecg = models.JSONField(null=True, blank=True, help_text="Raw ECG samples as received")
    resp = models.JSONField(null=True, blank=True)
    resp_fs = models.FloatField(null=True, blank=True)

    heart_rate = models.FloatField(null=True)
    heart_rate_ppg = models.FloatField(null=True, blank=True)
    spo2 = models.FloatField(null=True, blank=True)
    respiration_rate = models.FloatField(null=True, blank=True)

    rhythm_label = models.CharField(max_length=10)
    rhythm_confidence = models.FloatField()
    beats_analysed = models.PositiveIntegerField()
    abnormal_beats = models.PositiveIntegerField()
    abnormal_burden = models.FloatField()

    risk_level = models.CharField(max_length=10, choices=RISK_CHOICES)
    risk_score = models.PositiveSmallIntegerField()
    result = models.JSONField(help_text="Full analysis output (beats, SHAP, risk components, timings)")
    processing_ms = models.FloatField()
    model_version = models.CharField(max_length=32)

    class Meta:
        ordering = ["created_at"]
        indexes = [models.Index(fields=["session", "created_at"])]

    def __str__(self):
        return f"Segment {self.pk} ({self.rhythm_label}, {self.risk_level})"


class QualityEvent(models.Model):
    session = models.ForeignKey(MonitoringSession, null=True, blank=True, on_delete=models.CASCADE,
                                related_name="quality_events")
    device = models.ForeignKey(Device, null=True, blank=True, on_delete=models.SET_NULL)
    created_at = models.DateTimeField(default=timezone.now)
    code = models.CharField(max_length=32)
    message = models.CharField(max_length=255)

    class Meta:
        ordering = ["-created_at"]


class SessionReport(models.Model):
    session = models.ForeignKey(MonitoringSession, on_delete=models.CASCADE, related_name="reports")
    created_at = models.DateTimeField(auto_now_add=True)
    file = models.FileField(upload_to="reports/%Y/%m/")
    segments_included = models.PositiveIntegerField()

    class Meta:
        ordering = ["-created_at"]



class SensorWaveformChunk(models.Model):
    """
    Stores raw ESP32 respiration and MAX30102 waveforms
    independently of ECG ML analysis.
    """

    device = models.ForeignKey(
        Device,
        on_delete=models.CASCADE,
        related_name="waveform_chunks"
    )

    session = models.ForeignKey(
        MonitoringSession,
        on_delete=models.CASCADE,
        related_name="waveform_chunks"
    )

    sequence = models.PositiveIntegerField()

    # Respiration sensor
    respiration = models.JSONField(default=list)
    respiration_fs = models.FloatField(default=25.0)

    # MAX30102 PPG sensor
    ppg_ir = models.JSONField(default=list)
    ppg_red = models.JSONField(default=list)
    ppg_fs = models.FloatField(default=100.0)

    # Device timestamps
    respiration_timestamps = models.JSONField(default=list)
    ppg_timestamps = models.JSONField(default=list)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]
        unique_together = [("device", "sequence")]

    def __str__(self):
        return f"Sensor waveform chunk {self.sequence}"
