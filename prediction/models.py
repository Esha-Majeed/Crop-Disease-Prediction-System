from django.db import models
from django.contrib.auth import get_user_model

class ContactMessage(models.Model):
    name = models.CharField(max_length=255)
    email = models.EmailField()
    phone = models.CharField(max_length=20, blank=True, null=True)
    message = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Message from {self.name}"

User = get_user_model()

class ChatMessage(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='chat_messages')
    user_message = models.TextField()
    bot_response = models.TextField()
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Chat at {self.timestamp}"


class CropPrediction(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='predictions', null=True, blank=True)
    image = models.ImageField(upload_to='crop_uploads/')
    plant = models.CharField(max_length=100, blank=True)
    disease = models.CharField(max_length=100, blank=True)
    confidence = models.FloatField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.plant} - {self.disease} ({self.confidence or 0.0:.2f}%)"

    def save(self, *args, **kwargs):
        # Auto-predict using deep learning if plant or disease fields are left blank
        if not self.plant or not self.disease:
            if self.image:
                import os
                import tempfile
                try:
                    # Read uploaded file content
                    file_content = self.image.read()
                    # Reset pointer so Django can save the file normally afterwards
                    self.image.seek(0)
                    
                    suffix = os.path.splitext(self.image.name)[1]
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(file_content)
                        tmp_path = tmp.name
                    
                    # Run deep learning prediction on the temp file
                    from .views import predict_disease
                    plant, disease, confidence, is_crop = predict_disease(tmp_path)
                    
                    # Clean up temp file
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
                    
                    # Populate fields before saving to database
                    self.plant = plant
                    self.disease = disease
                    self.confidence = confidence
                except Exception as e:
                    print(f"Auto-prediction failed before database write: {e}")
        
        # Call super().save once. No database lock is held during the 17-second model load time.
        super().save(*args, **kwargs)


