from datetime import timedelta

from django.core.cache import cache
from django.db.models import Count, OuterRef, Subquery
from django.http import FileResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from rest_framework import generics, status
from rest_framework.decorators import api_view, authentication_classes, permission_classes, throttle_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.authentication import SessionAuthentication, TokenAuthentication
from rest_framework.throttling import SimpleRateThrottle
from .models import SensorWaveformChunk
from .serializers import SensorWaveformSerializer
from ml.inference import SignalQualityError, get_analyzer

from . import services
from .authentication import DeviceKeyAuthentication, IsDevice, IsStaffUser
from .models import MonitoringSession, Patient, SegmentAnalysis
from .reports import create_session_report
from .serializers import (AnalyzeRequestSerializer, IngestSerializer, PatientSerializer,
                          QualityEventSerializer, SegmentDetailSerializer, SegmentSummarySerializer,
                          SessionSerializer)

from .models import (
    Device,
    MonitoringSession,
    Patient,
    QualityEvent,
    SegmentAnalysis,
    SensorWaveformChunk,
)
from .serializers import (
    AnalyzeRequestSerializer,
    IngestSerializer,
    PatientSerializer,
    QualityEventSerializer,
    SegmentDetailSerializer,
    SegmentSummarySerializer,
    SessionSerializer,
    SensorWaveformSerializer,
)



USER_AUTH = [SessionAuthentication, TokenAuthentication]
ANY_AUTH = [DeviceKeyAuthentication] + USER_AUTH


class DeviceThrottle(SimpleRateThrottle):
    scope = "device"

    def get_cache_key(self, request, view):
        dev = getattr(request, "auth", None)
        return f"throttle_device_{getattr(dev, 'pk', self.get_ident(request))}"


@api_view(["GET"])
@authentication_classes([])
@permission_classes([AllowAny])
def health(request):
    try:
        a = get_analyzer()
        model = {"loaded": True, "version": a.version, "threshold": a.threshold}
    except FileNotFoundError as e:
        model = {"loaded": False, "error": str(e)}
    return Response({"status": "ok", "service": "bio-digital-twin", "model": model})


@api_view(["POST"])
@authentication_classes(ANY_AUTH)
def analyze(request):
    ser = AnalyzeRequestSerializer(data=request.data)
    ser.is_valid(raise_exception=True)
    try:
        return Response(services.analyze_payload(ser.validated_data))
    except SignalQualityError as e:
        return Response({"error": "signal_quality", "code": e.code, "detail": e.message},
                        status=status.HTTP_422_UNPROCESSABLE_ENTITY)


@api_view(["POST"])
@authentication_classes([DeviceKeyAuthentication])
@permission_classes([IsDevice])
@throttle_classes([DeviceThrottle])
def ingest(request):
    ser = IngestSerializer(data=request.data)
    ser.is_valid(raise_exception=True)
    device = request.auth
    if device.patient is None:
        return Response({"error": "unassigned_device", "detail": "Assign this device to a patient first."},
                        status=status.HTTP_409_CONFLICT)
    seg, event = services.ingest_segment(device, ser.validated_data)
    if event is not None:
        return Response({"error": "signal_quality", "code": event.code, "detail": event.message,
                         "session_id": event.session_id, "retry": True},
                        status=status.HTTP_422_UNPROCESSABLE_ENTITY)
    return Response(services.compact_result(seg), status=status.HTTP_201_CREATED)

@api_view(["POST"])
@authentication_classes([DeviceKeyAuthentication])
@permission_classes([IsDevice])
@throttle_classes([DeviceThrottle])
def ingest_waveforms(request):

    serializer = SensorWaveformSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)

    device = request.auth

    if device.patient is None:
        return Response(
            {"error": "unassigned_device"},
            status=status.HTTP_409_CONFLICT
        )

    data = serializer.validated_data

    session = services.open_session(
        device.patient,
        device,
        source="device"
    )

    chunk, created = SensorWaveformChunk.objects.update_or_create(
        device=device,
        sequence=data["sequence"],
        defaults={
            "session": session,
            "respiration": data.get("respiration", []),
            "respiration_fs": data.get("respiration_fs", 25),
            "ppg_ir": data.get("ppg_ir", []),
            "ppg_red": data.get("ppg_red", []),
            "ppg_fs": data.get("ppg_fs", 100),
            "respiration_timestamps": data.get(
                "respiration_timestamps", []
            ),
            "ppg_timestamps": data.get(
                "ppg_timestamps", []
            ),
        }
    )

    from django.utils import timezone

    Device.objects.filter(pk=device.pk).update(
        last_seen=timezone.now()
    )

    return Response({
        "success": True,
        "chunk_id": chunk.pk,
        "sequence": chunk.sequence,
        "respiration_samples": len(chunk.respiration),
        "ppg_samples": len(chunk.ppg_ir),
        "created": created
    }, status=status.HTTP_201_CREATED)

class PatientList(generics.ListCreateAPIView):
    authentication_classes = USER_AUTH
    permission_classes = [IsStaffUser]
    queryset = Patient.objects.all()
    serializer_class = PatientSerializer


class PatientDetail(generics.RetrieveUpdateAPIView):
    authentication_classes = USER_AUTH
    permission_classes = [IsStaffUser]
    queryset = Patient.objects.all()
    serializer_class = PatientSerializer


@api_view(["GET"])
@authentication_classes(USER_AUTH)
@permission_classes([IsStaffUser])
def patient_twin(request, pk):
    return Response(services.twin_state(get_object_or_404(Patient, pk=pk)))


def annotated_sessions():
    latest = SegmentAnalysis.objects.filter(session=OuterRef("pk")).order_by("-created_at")
    return (MonitoringSession.objects.select_related("patient")
            .annotate(segment_count=Count("segments"),
                      latest_risk=Subquery(latest.values("risk_level")[:1])))


class SessionList(generics.ListAPIView):
    authentication_classes = USER_AUTH
    permission_classes = [IsStaffUser]
    serializer_class = SessionSerializer

    def get_queryset(self):
        qs = annotated_sessions()
        if p := self.request.query_params.get("patient"):
            qs = qs.filter(patient_id=p)
        if s := self.request.query_params.get("status"):
            qs = qs.filter(status=s)
        return qs


@api_view(["GET"])
@authentication_classes(USER_AUTH)
@permission_classes([IsStaffUser])
def session_detail(request, pk):
    session = get_object_or_404(annotated_sessions(), pk=pk)
    after = request.query_params.get("after")
    segs = session.segments.all()
    if after:
        segs = segs.filter(pk__gt=after)
    latest = session.segments.order_by("-created_at").first()
    return Response({
        "session": SessionSerializer(session).data,
        "segments": SegmentSummarySerializer(segs, many=True).data,
        "latest": SegmentDetailSerializer(latest).data if latest else None,
        "quality_events": QualityEventSerializer(session.quality_events.all()[:20], many=True).data,
        "twin": services.twin_state(session.patient),
    })


@api_view(["POST"])
@authentication_classes(USER_AUTH)
@permission_classes([IsStaffUser])
def session_close(request, pk):
    s = get_object_or_404(MonitoringSession, pk=pk)
    s.close()
    return Response({"id": s.pk, "status": s.status})


@api_view(["GET"])
@authentication_classes(USER_AUTH)
@permission_classes([IsStaffUser])
def session_report(request, pk):
    s = get_object_or_404(MonitoringSession, pk=pk)
    rep = s.reports.first()
    if rep is None or rep.segments_included != s.segments.count():
        rep = create_session_report(s)
    return FileResponse(rep.file.open("rb"), content_type="application/pdf",
                        filename=f"biotwin_session_{s.pk}.pdf")


class SegmentDetail(generics.RetrieveAPIView):
    authentication_classes = USER_AUTH
    permission_classes = [IsStaffUser]
    queryset = SegmentAnalysis.objects.all()
    serializer_class = SegmentDetailSerializer


def _live_cache_key(device_id: str) -> str:
    return f"biotwin_live_{device_id}"


@api_view(["POST"])
@authentication_classes([DeviceKeyAuthentication])
@permission_classes([IsDevice])
def heartbeat(request):
    device = request.auth
    data = request.data if isinstance(request.data, dict) else {}
    now = timezone.now()
    updates = {"last_seen": now}
    if data.get("battery_v") is not None:
        try:
            updates["last_battery_v"] = float(data["battery_v"])
        except (TypeError, ValueError):
            pass
    if data.get("rssi") is not None:
        try:
            updates["last_rssi"] = int(data["rssi"])
        except (TypeError, ValueError):
            pass
    Device.objects.filter(pk=device.pk).update(**updates)

    live_payload = {
        "connected": bool(data.get("connected", False)),
        "leads_off": bool(data.get("leads_off", True)),
        "finger": bool(data.get("finger", False)),
        "hr_ecg": data.get("hr_ecg"),
        "hr_ppg": data.get("hr_ppg"),
        "spo2_est": data.get("spo2_est"),
        "breath_rate": data.get("breath_rate"),
        "battery_v": updates.get("last_battery_v", device.last_battery_v),
        "rssi": updates.get("last_rssi", device.last_rssi),
        "ml_buffer_s": data.get("ml_buffer_s", 0.0),
        "ml_segment_s": data.get("ml_segment_s", 10.0),
        "ml_state": data.get("ml_state"),
        "ml_detail": data.get("ml_detail"),
        "packets": data.get("packets"),
        "missing_packets": data.get("missing_packets"),
        "sensor_mode": data.get("sensor_mode"),
        "sensor_fallback": data.get("sensor_fallback"),
        "receiver_url": data.get("receiver_url"),
        "updated_at": now.isoformat(),
    }
    cache.set(_live_cache_key(device.device_id), live_payload, timeout=15)
    return Response({"ok": True, "device_id": device.device_id})


@api_view(["GET"])
@authentication_classes(USER_AUTH)
@permission_classes([IsStaffUser])
def live_status(request):
    now = timezone.now()
    devices_out = []
    for dev in Device.objects.select_related("patient").order_by("device_id"):
        live = cache.get(_live_cache_key(dev.device_id))
        recently_seen = bool(dev.last_seen and (now - dev.last_seen) <= timedelta(seconds=30))
        online = bool((live and live.get("connected")) or recently_seen)
        session = (
            MonitoringSession.objects.filter(device=dev, status=MonitoringSession.ACTIVE)
            .annotate(segment_count=Count("segments"))
            .order_by("-started_at")
            .first()
        )
        if session is None:
            session = (
                MonitoringSession.objects.filter(device=dev)
                .annotate(segment_count=Count("segments"))
                .order_by("-started_at")
                .first()
            )
        latest_seg = None
        if session is not None:
            seg = session.segments.order_by("-created_at").first()
            if seg is not None:
                res = seg.result or {}
                risk = res.get("risk") or {}
                latest_seg = {
                    "id": seg.pk,
                    "session_id": seg.session_id,
                    "created_at": seg.created_at.isoformat(),
                    "rhythm_label": seg.rhythm_label,
                    "rhythm_confidence": round(seg.rhythm_confidence, 3),
                    "risk_level": seg.risk_level,
                    "risk_score": seg.risk_score,
                    "risk_reasons": risk.get("reasons", []),
                    "heart_rate": round(seg.heart_rate, 1) if seg.heart_rate is not None else None,
                    "heart_rate_ppg": round(seg.heart_rate_ppg, 1) if seg.heart_rate_ppg is not None else None,
                    "spo2": round(seg.spo2, 1) if seg.spo2 is not None else None,
                    "respiration_rate": round(seg.respiration_rate, 1) if seg.respiration_rate is not None else None,
                    "abnormal_beats": seg.abnormal_beats,
                    "beats_analysed": seg.beats_analysed,
                    "abnormal_burden": round(seg.abnormal_burden, 4),
                    "processing_ms": round(seg.processing_ms, 1),
                    "explanation": res.get("explanation"),
                }
        q_events = [
            {"code": e.code, "message": e.message, "created_at": e.created_at.isoformat()}
            for e in QualityEvent.objects.filter(device=dev).order_by("-created_at")[:5]
        ]
        devices_out.append({
            "id": dev.pk,
            "device_id": dev.device_id,
            "name": dev.name,
            "is_active": dev.is_active,
            "firmware_version": dev.firmware_version,
            "last_seen": dev.last_seen.isoformat() if dev.last_seen else None,
            "last_battery_v": dev.last_battery_v,
            "last_rssi": dev.last_rssi,
            "online": online,
            "live": live,
            "patient": (
                {"id": dev.patient.pk, "code": dev.patient.code, "display_name": dev.patient.display_name}
                if dev.patient else None
            ),
            "session": (
                {
                    "id": session.pk,
                    "status": session.status,
                    "source": session.source,
                    "started_at": session.started_at.isoformat(),
                    "segment_count": session.segment_count,
                }
                if session else None
            ),
            "latest_segment": latest_seg,
            "quality_events": q_events,
        })

    patients_out = []
    for p in Patient.objects.all():
        active = p.sessions.filter(status=MonitoringSession.ACTIVE).order_by("-started_at").first()
        patients_out.append({
            "id": p.pk,
            "code": p.code,
            "display_name": p.display_name,
            "active_session_id": active.pk if active else None,
            "twin": services.twin_state(p),
        })

    sessions_data = SessionSerializer(annotated_sessions()[:15], many=True).data
    return Response({
        "server_time": now.isoformat(),
        "devices": devices_out,
        "patients": patients_out,
        "sessions": sessions_data,
    })
