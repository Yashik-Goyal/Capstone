from django.contrib import admin, messages

from .models import Device, MonitoringSession, Patient, QualityEvent, SegmentAnalysis, SessionReport


@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ("code", "display_name", "age", "sex", "created_at")
    search_fields = ("code", "display_name")


@admin.register(Device)
class DeviceAdmin(admin.ModelAdmin):
    list_display = ("device_id", "name", "patient", "is_active", "firmware_version", "last_seen", "last_battery_v")
    list_filter = ("is_active",)
    actions = ["regenerate_key"]

    def save_model(self, request, obj, form, change):
        if not obj.api_key_hash:
            key = obj.set_new_api_key()
            messages.warning(request, f"API key for {obj.device_id} (shown once): {key}")
        super().save_model(request, obj, form, change)

    @admin.action(description="Regenerate API key")
    def regenerate_key(self, request, queryset):
        for d in queryset:
            key = d.set_new_api_key()
            d.save()
            messages.warning(request, f"New API key for {d.device_id} (shown once): {key}")


class SegmentInline(admin.TabularInline):
    model = SegmentAnalysis
    fields = ("created_at", "heart_rate", "spo2", "respiration_rate", "rhythm_label", "abnormal_burden",
              "risk_level", "risk_score")
    readonly_fields = fields
    extra = 0
    can_delete = False
    show_change_link = True


@admin.register(MonitoringSession)
class SessionAdmin(admin.ModelAdmin):
    list_display = ("id", "patient", "device", "source", "status", "started_at", "last_segment_at")
    list_filter = ("status", "source")
    inlines = [SegmentInline]


@admin.register(SegmentAnalysis)
class SegmentAdmin(admin.ModelAdmin):
    list_display = ("id", "session", "created_at", "heart_rate", "spo2", "rhythm_label", "risk_level")
    list_filter = ("risk_level", "rhythm_label")
    exclude = ("ecg", "resp")


admin.site.register(QualityEvent)
admin.site.register(SessionReport)
admin.site.site_header = "Bio-Digital Twin administration"
