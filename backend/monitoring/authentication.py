from django.utils import timezone
from rest_framework import authentication, exceptions, permissions

from .models import Device


class DevicePrincipal:

    is_authenticated = True
    is_anonymous = False
    is_staff = False

    def __init__(self, device: Device):
        self.device = device
        self.pk = None
        self.username = f"device:{device.device_id}"

    def __str__(self):
        return self.username


class DeviceKeyAuthentication(authentication.BaseAuthentication):
    def authenticate(self, request):
        device_id = request.META.get("HTTP_X_DEVICE_ID")
        key = request.META.get("HTTP_X_DEVICE_KEY")
        if not device_id and not key:
            return None
        if not device_id or not key:
            raise exceptions.AuthenticationFailed("Both X-Device-ID and X-Device-Key are required.")
        try:
            device = Device.objects.select_related("patient").get(device_id=device_id)
        except Device.DoesNotExist:
            raise exceptions.AuthenticationFailed("Unknown device.")
        if not device.is_active or not device.check_key(key):
            raise exceptions.AuthenticationFailed("Invalid device credentials.")
        Device.objects.filter(pk=device.pk).update(last_seen=timezone.now())
        return DevicePrincipal(device), device

    def authenticate_header(self, request):
        return "X-Device-Key"


class IsDevice(permissions.BasePermission):
    message = "This endpoint is for registered sensor devices."

    def has_permission(self, request, view):
        return isinstance(request.auth, Device)


class IsStaffUser(permissions.BasePermission):

    def has_permission(self, request, view):
        return bool(request.user and request.user.is_authenticated and not isinstance(request.auth, Device))
