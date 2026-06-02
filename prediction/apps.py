from django.apps import AppConfig


class PredictionConfig(AppConfig):
    name = "prediction"

    def ready(self):
        # Preload massive AI deep learning models on server startup using a background daemon thread
        # This keeps the server startup instantaneous while ensuring model is hot when needed
        import threading
        def preload_models():
            try:
                from .views import _get_model_and_classes
                print("Preloading CropAI Deep Learning model...")
                _get_model_and_classes()
                print("CropAI model loaded and ready in memory!")
            except Exception as e:
                print(f"CropAI model preloading warning: {e}")

        threading.Thread(target=preload_models, daemon=True).start()

