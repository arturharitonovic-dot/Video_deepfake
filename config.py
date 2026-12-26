import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
MODEL_WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "resnet18_deepfake.pth")

# Параметры модели и предобработки
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Параметры временного анализатора
WINDOW_SIZE = 30
EMA_ALPHA = 0.25
PROB_THRESHOLD = 0.60
VARIANCE_THRESHOLD = 0.005

# Параметры интерфейса
APP_TITLE = "Локальная система детекции ИИ-видео (Deepfake Detector)"
APP_GEOMETRY = "1120x740"
MAX_DISPLAY_SIZE = 680
