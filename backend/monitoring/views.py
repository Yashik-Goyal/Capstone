from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, render

from . import services
from .api import annotated_sessions
from .models import Device, Patient


@login_required
def dashboard(request):
    patients = []
    for p in Patient.objects.all():
        patients.append({"patient": p, "twin": services.twin_state(p),
                         "active": p.sessions.filter(status="active").first()})
    return render(request, "monitoring/dashboard.html", {
        "patients": patients,
        "sessions": annotated_sessions()[:15],
        "devices": Device.objects.select_related("patient").all(),
    })


@login_required
def session_page(request, pk):
    session = get_object_or_404(annotated_sessions(), pk=pk)
    return render(request, "monitoring/session.html", {"session": session})
