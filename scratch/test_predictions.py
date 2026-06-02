import os
import django
import numpy as np
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'crop_disease_project.settings')
django.setup()

from prediction.views import predict_disease

media_dir = 'media'
files = [f for f in os.listdir(media_dir) if f.startswith('camera_') and f.endswith('.jpg')]

for filename in files:
    path = os.path.join(media_dir, filename)
    plant, disease, confidence, is_crop = predict_disease(path)
    print(f"File: {filename} => Plant: {plant}, Disease: {disease}, Confidence: {confidence}%, IsCrop: {is_crop}")
