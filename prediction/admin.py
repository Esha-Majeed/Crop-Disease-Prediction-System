from django.contrib import admin
from .models import ContactMessage, CropPrediction

@admin.register(ContactMessage)
class ContactMessageAdmin(admin.ModelAdmin):
    list_display = ('name', 'email', 'created_at')
    search_fields = ('name', 'email', 'message')
    readonly_fields = ('created_at',)


@admin.register(CropPrediction)
class CropPredictionAdmin(admin.ModelAdmin):
    list_display = ('plant', 'disease', 'confidence', 'user', 'created_at')
    list_filter = ('plant', 'disease', 'created_at')
    search_fields = ('plant', 'disease', 'user__username')
    readonly_fields = ('created_at',)

