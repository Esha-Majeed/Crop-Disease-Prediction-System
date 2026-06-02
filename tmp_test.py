import os
import django
import numpy as np
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'crop_disease_project.settings')
django.setup()

from prediction.views import _get_model_and_classes
from PIL import Image

def test_config(img_path, size, normalize, convert_rgb):
    model, class_names = _get_model_and_classes()
    img = Image.open(img_path)
    if convert_rgb: img = img.convert('RGB')
    img = img.resize(size)
    img_array = np.array(img, dtype=np.float32)
    if normalize: img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(predictions[0])
    confidence = round(float(predictions[0][predicted_index]) * 100, 2)
    predicted_class = class_names[predicted_index]
    return f"size={size}, norm={normalize}, rgb={convert_rgb} => {predicted_class} ({confidence}%)"

if __name__ == '__main__':
    path = os.path.join('media', 'Orange.jfif')
    print("Testing variations on", path)
    for size in [(224, 224), (256, 256)]:
        for norm in [False, True]:
            for rgb in [False, True]:
                res = test_config(path, size, norm, rgb)
                print(res)
