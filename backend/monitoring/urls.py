from django.urls import path

from . import api, views

api_patterns = [
    path("health/", api.health, name="api-health"),
    path("analyze/", api.analyze, name="api-analyze"),
    path("ingest/", api.ingest, name="api-ingest"),
    path("heartbeat/", api.heartbeat, name="api-heartbeat"),
    path("live-status/", api.live_status, name="api-live-status"),
    path("patients/", api.PatientList.as_view(), name="api-patients"),
    path("patients/<int:pk>/", api.PatientDetail.as_view(), name="api-patient"),
    path("patients/<int:pk>/twin/", api.patient_twin, name="api-patient-twin"),
    path("sessions/", api.SessionList.as_view(), name="api-sessions"),
    path("sessions/<int:pk>/", api.session_detail, name="api-session"),
    path("sessions/<int:pk>/close/", api.session_close, name="api-session-close"),
    path("sessions/<int:pk>/report/", api.session_report, name="api-session-report"),
    path("segments/<int:pk>/", api.SegmentDetail.as_view(), name="api-segment"),
    path("waveforms/", api.ingest_waveforms, name="ingest-waveforms"),
]

web_patterns = [
    path("", views.dashboard, name="dashboard"),
    path("sessions/<int:pk>/", views.session_page, name="session-page"),
]
