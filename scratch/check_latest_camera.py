import os
import django
import numpy as np
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'crop_disease_project.settings')
django.setup()

from prediction.views import _is_image_a_plant, predict_disease
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from PIL import Image

media_dir = 'media'
files = [f for f in os.listdir(media_dir) if f.startswith('camera_') and f.endswith('.jpg')]
if not files:
    print("No camera files found")
    exit()

latest_file = max(files, key=lambda f: os.path.getmtime(os.path.join(media_dir, f)))
latest_path = os.path.join(media_dir, latest_file)
print(f"Latest camera file: {latest_path}")

# Run validation
res = _is_image_a_plant(latest_path)
print(f"_is_image_a_plant returned: {res}")

# Check MobileNetV2
img = Image.open(latest_path).convert('RGB')
img = img.resize((224, 224))
x = np.array(img, dtype=np.float32)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)

model = MobileNetV2(weights='imagenet')
preds = model.predict(x)
decoded = decode_predictions(preds, top=5)[0]
print("MobileNetV2 Top 5 predictions:")
for dec in decoded:
    print(dec)

# Run predict_disease
plant, disease, confidence, is_crop = predict_disease(latest_path)
print(f"predict_disease: {plant}, {disease}, {confidence}%, is_crop={is_crop}")
