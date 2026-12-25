import cv2
import torch
import numpy as np
from torchvision import transforms, models
from facenet_pytorch import MTCNN
from PIL import Image
from typing import Optional, Tuple

import config


class DeepfakeDetector:
    """
    Модуль локализации лиц (MTCNN) и пространственной классификации (ResNet18).
    """

    def __init__(self, model_weights_path: Optional[str] = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weights_loaded = False

        # Каскадный детектор лиц MTCNN
        self.mtcnn = MTCNN(
            keep_all=False,
            device=self.device,
            post_process=False,
            min_face_size=40
        )

        # Модифицированная архитектура ResNet18 под бинарную классификацию
        self.model = models.resnet18(weights=None)
        in_features = self.model.fc.in_features
        self.model.fc = torch.nn.Linear(in_features, 1)

        if model_weights_path:
            try:
                state_dict = torch.load(model_weights_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state_dict)
                self.weights_loaded = True
            except FileNotFoundError:
                print(f"[!] Файл весов не найден: {model_weights_path}. Используются случайные веса.")
            except Exception as exc:
                print(f"[!] Ошибка загрузки весов: {exc}. Используются случайные веса.")

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
        ])

    @staticmethod
    def align_face(pil_img: Image.Image, landmarks: Optional[np.ndarray]) -> Image.Image:
        """
        Аффинное выравнивание лица по координатам глаз.
        """
        if landmarks is None or len(landmarks) < 2:
            return pil_img

        left_eye, right_eye = landmarks[0], landmarks[1]
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        angle = float(np.degrees(np.arctan2(dy, dx)))

        if abs(angle) < 1.5:
            return pil_img

        return pil_img.rotate(angle, resample=Image.BILINEAR)

    def process_frame(self, frame: np.ndarray) -> Tuple[Optional[float], Optional[Tuple[int, int, int, int]]]:
        """
        Обрабатывает один кадр OpenCV (BGR).
        Возвращает кортеж (вероятность_ИИ, (x1, y1, x2, y2)) или (None, None), если лицо не найдено.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)

        boxes, probs, landmarks = self.mtcnn.detect(pil_img, landmarks=True)
        if boxes is None or len(boxes) == 0:
            return None, None

        box = boxes[0].astype(int)
        width, height = pil_img.size

        x1 = max(0, min(int(box[0]), width - 1))
        y1 = max(0, min(int(box[1]), height - 1))
        x2 = max(0, min(int(box[2]), width))
        y2 = max(0, min(int(box[3]), height))

        if x2 <= x1 or y2 <= y1:
            return None, None

        face_crop = pil_img.crop((x1, y1, x2, y2))

        if landmarks is not None and len(landmarks) > 0 and landmarks[0] is not None:
            local_landmarks = landmarks[0] - np.array([x1, y1])
            face_crop = self.align_face(face_crop, local_landmarks)

        face_crop = face_crop.resize((config.IMAGE_SIZE, config.IMAGE_SIZE), Image.BILINEAR)
        input_tensor = self.transform(face_crop).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)
            probability = torch.sigmoid(output).item()

        return float(probability), (x1, y1, x2, y2)
