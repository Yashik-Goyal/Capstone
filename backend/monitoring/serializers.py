from rest_framework import serializers

from .models import (
    Device,
    MonitoringSession,
    Patient,
    QualityEvent,
    SegmentAnalysis,
    SensorWaveformChunk,
)

MAX_SAMPLES = 60 * 1000


class AnalyzeRequestSerializer(serializers.Serializer):
    ecg = serializers.ListField(child=serializers.FloatField(), required=False, default=list, max_length=MAX_SAMPLES)
    fs = serializers.FloatField(min_value=100, max_value=1000, default=360)
    units = serializers.ChoiceField(choices=["mV", "V", "adc"], default="mV")
    spo2 = serializers.FloatField(min_value=50, max_value=100, required=False, allow_null=True)
    respiration_rate = serializers.FloatField(min_value=0, max_value=80, required=False, allow_null=True)
    resp = serializers.ListField(child=serializers.FloatField(), required=False, allow_null=True,
                                 max_length=MAX_SAMPLES)
    resp_fs = serializers.FloatField(min_value=1, max_value=500, required=False, allow_null=True)
    heart_rate_ppg = serializers.FloatField(min_value=20, max_value=250, required=False, allow_null=True)
    lead_off = serializers.BooleanField(default=False)
    explain = serializers.BooleanField(default=True)
    fallback_normal = serializers.BooleanField(default=False)

    def validate(self, data):
        if not data.get("fallback_normal") and len(data.get("ecg") or []) < 100:
            raise serializers.ValidationError({"ecg": "Ensure this field has at least 100 elements."})
        if data.get("resp") and not data.get("resp_fs") and not data.get("fallback_normal"):
            raise serializers.ValidationError({"resp_fs": "Required when 'resp' samples are sent."})
        return data


class IngestSerializer(AnalyzeRequestSerializer):
    sequence = serializers.IntegerField(min_value=0, default=0)
    battery_v = serializers.FloatField(required=False, allow_null=True)
    rssi = serializers.IntegerField(required=False, allow_null=True)
    firmware = serializers.CharField(required=False, allow_blank=True, max_length=32)
    new_session = serializers.BooleanField(default=False)


class PatientSerializer(serializers.ModelSerializer):
    class Meta:
        model = Patient
        fields = ["id", "code", "display_name", "age", "sex", "notes", "created_at"]


class DeviceSerializer(serializers.ModelSerializer):
    class Meta:
        model = Device
        fields = ["id", "device_id", "name", "patient", "is_active", "firmware_version",
                  "last_seen", "last_battery_v", "last_rssi"]


class SegmentSummarySerializer(serializers.ModelSerializer):
    class Meta:
        model = SegmentAnalysis
        fields = ["id", "created_at", "sequence", "duration_s", "heart_rate", "heart_rate_ppg", "spo2",
                  "respiration_rate", "rhythm_label", "rhythm_confidence", "beats_analysed",
                  "abnormal_beats", "abnormal_burden", "risk_level", "risk_score", "processing_ms"]


class SegmentDetailSerializer(serializers.ModelSerializer):
    class Meta:
        model = SegmentAnalysis
        fields = SegmentSummarySerializer.Meta.fields + ["fs", "units", "ecg", "resp", "resp_fs",
                                                         "result", "model_version", "session"]


class QualityEventSerializer(serializers.ModelSerializer):
    class Meta:
        model = QualityEvent
        fields = ["id", "created_at", "code", "message"]


class SessionSerializer(serializers.ModelSerializer):
    patient = PatientSerializer(read_only=True)
    segment_count = serializers.IntegerField(read_only=True)
    latest_risk = serializers.CharField(read_only=True, allow_null=True)

    class Meta:
        model = MonitoringSession
        fields = ["id", "patient", "device", "source", "status", "started_at", "ended_at",
                  "last_segment_at", "notes", "segment_count", "latest_risk"]



class SensorWaveformSerializer(serializers.Serializer):
    sequence = serializers.IntegerField(min_value=0)

    respiration = serializers.ListField(
        child=serializers.FloatField(),
        required=False,
        max_length=5000
    )

    respiration_fs = serializers.FloatField(
        min_value=1,
        max_value=500
    )

    ppg_ir = serializers.ListField(
        child=serializers.IntegerField(min_value=0),
        required=False,
        max_length=5000
    )

    ppg_red = serializers.ListField(
        child=serializers.IntegerField(min_value=0),
        required=False,
        max_length=5000
    )

    ppg_fs = serializers.FloatField(
        min_value=1,
        max_value=1000,
        default=100
    )

    respiration_timestamps = serializers.ListField(
        child=serializers.FloatField(),
        required=False
    )

    ppg_timestamps = serializers.ListField(
        child=serializers.FloatField(),
        required=False
    )

    def validate(self, data):
        if not data.get("respiration") and not data.get("ppg_ir"):
            raise serializers.ValidationError(
                "At least one waveform must contain samples."
            )

        if len(data.get("ppg_ir", [])) != len(data.get("ppg_red", [])):
            raise serializers.ValidationError(
                "PPG IR and red arrays must have equal lengths."
            )

        return data
