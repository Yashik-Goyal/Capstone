import django.db.models.deletion
import django.utils.timezone
from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="Device",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                ("device_id", models.CharField(max_length=64, unique=True)),
                ("name", models.CharField(blank=True, max_length=100)),
                ("api_key_hash", models.CharField(editable=False, max_length=64)),
                ("is_active", models.BooleanField(default=True)),
                ("firmware_version", models.CharField(blank=True, max_length=32)),
                ("last_seen", models.DateTimeField(blank=True, null=True)),
                ("last_battery_v", models.FloatField(blank=True, null=True)),
                ("last_rssi", models.IntegerField(blank=True, null=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
        ),
        migrations.CreateModel(
            name="Patient",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                (
                    "code",
                    models.CharField(
                        help_text="Pseudonymous identifier, e.g. P-001",
                        max_length=32,
                        unique=True,
                    ),
                ),
                ("display_name", models.CharField(blank=True, max_length=100)),
                ("age", models.PositiveSmallIntegerField(blank=True, null=True)),
                (
                    "sex",
                    models.CharField(
                        choices=[
                            ("M", "Male"),
                            ("F", "Female"),
                            ("O", "Other"),
                            ("U", "Not stated"),
                        ],
                        default="U",
                        max_length=1,
                    ),
                ),
                ("notes", models.TextField(blank=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={
                "ordering": ["code"],
            },
        ),
        migrations.CreateModel(
            name="MonitoringSession",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                (
                    "source",
                    models.CharField(
                        choices=[
                            ("device", "ESP32 device"),
                            ("api", "API upload"),
                            ("replay", "MIT-BIH replay"),
                        ],
                        default="device",
                        max_length=10,
                    ),
                ),
                (
                    "status",
                    models.CharField(
                        choices=[("active", "Active"), ("closed", "Closed")],
                        default="active",
                        max_length=10,
                    ),
                ),
                ("started_at", models.DateTimeField(default=django.utils.timezone.now)),
                ("ended_at", models.DateTimeField(blank=True, null=True)),
                ("last_segment_at", models.DateTimeField(blank=True, null=True)),
                ("notes", models.TextField(blank=True)),
                (
                    "device",
                    models.ForeignKey(
                        blank=True,
                        null=True,
                        on_delete=django.db.models.deletion.SET_NULL,
                        related_name="sessions",
                        to="monitoring.device",
                    ),
                ),
                (
                    "patient",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="sessions",
                        to="monitoring.patient",
                    ),
                ),
            ],
            options={
                "ordering": ["-started_at"],
            },
        ),
        migrations.AddField(
            model_name="device",
            name="patient",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name="devices",
                to="monitoring.patient",
            ),
        ),
        migrations.CreateModel(
            name="QualityEvent",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                ("created_at", models.DateTimeField(default=django.utils.timezone.now)),
                ("code", models.CharField(max_length=32)),
                ("message", models.CharField(max_length=255)),
                (
                    "device",
                    models.ForeignKey(
                        blank=True,
                        null=True,
                        on_delete=django.db.models.deletion.SET_NULL,
                        to="monitoring.device",
                    ),
                ),
                (
                    "session",
                    models.ForeignKey(
                        blank=True,
                        null=True,
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="quality_events",
                        to="monitoring.monitoringsession",
                    ),
                ),
            ],
            options={
                "ordering": ["-created_at"],
            },
        ),
        migrations.CreateModel(
            name="SessionReport",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("file", models.FileField(upload_to="reports/%Y/%m/")),
                ("segments_included", models.PositiveIntegerField()),
                (
                    "session",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="reports",
                        to="monitoring.monitoringsession",
                    ),
                ),
            ],
            options={
                "ordering": ["-created_at"],
            },
        ),
        migrations.CreateModel(
            name="SegmentAnalysis",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                (
                    "created_at",
                    models.DateTimeField(
                        db_index=True, default=django.utils.timezone.now
                    ),
                ),
                (
                    "sequence",
                    models.PositiveIntegerField(
                        default=0, help_text="Device-side segment counter"
                    ),
                ),
                ("fs", models.FloatField()),
                ("units", models.CharField(default="mV", max_length=4)),
                ("duration_s", models.FloatField()),
                (
                    "ecg",
                    models.JSONField(
                        blank=True, help_text="Raw ECG samples as received", null=True
                    ),
                ),
                ("resp", models.JSONField(blank=True, null=True)),
                ("resp_fs", models.FloatField(blank=True, null=True)),
                ("heart_rate", models.FloatField(null=True)),
                ("heart_rate_ppg", models.FloatField(blank=True, null=True)),
                ("spo2", models.FloatField(blank=True, null=True)),
                ("respiration_rate", models.FloatField(blank=True, null=True)),
                ("rhythm_label", models.CharField(max_length=10)),
                ("rhythm_confidence", models.FloatField()),
                ("beats_analysed", models.PositiveIntegerField()),
                ("abnormal_beats", models.PositiveIntegerField()),
                ("abnormal_burden", models.FloatField()),
                (
                    "risk_level",
                    models.CharField(
                        choices=[
                            ("Low", "Low"),
                            ("Moderate", "Moderate"),
                            ("High", "High"),
                        ],
                        max_length=10,
                    ),
                ),
                ("risk_score", models.PositiveSmallIntegerField()),
                (
                    "result",
                    models.JSONField(
                        help_text="Full analysis output (beats, SHAP, risk components, timings)"
                    ),
                ),
                ("processing_ms", models.FloatField()),
                ("model_version", models.CharField(max_length=32)),
                (
                    "session",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="segments",
                        to="monitoring.monitoringsession",
                    ),
                ),
            ],
            options={
                "ordering": ["created_at"],
                "indexes": [
                    models.Index(
                        fields=["session", "created_at"],
                        name="monitoring__session_d635be_idx",
                    )
                ],
            },
        ),
    ]
