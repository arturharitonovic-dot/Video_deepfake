## Локальная система детекции ИИ-видео (Deepfake Detector)

Локальная система детекции ИИ-видео (Deepfake Detector)

Харитонович Артур Александрович, Кибербезопасность, СДП-КБ-231

Локальное десктопное приложение на Python для автономного анализа видеопотока и выявления признаков искусственной генерации (Deepfake) без передачи видеоданных на внешние серверы. Система объединяет детекцию лиц (MTCNN), пространственную классификацию кадров (ResNet18) и анализ временной согласованности.

## Требования
- Python 3.13
- pip

## Как запустить

1. Клонируйте репозиторий:
   git clone [https://github.com/arturharitonovic-dot/Video_deepfake.git](https://github.com/arturharitonovic-dot/Video_deepfake.git)
   cd Video_deepfake

2. Создайте и активируйте виртуальное окружение:
   python -m venv .venv
   .venv\Scripts\activate

3. Установите зависимости:
   pip install -r requirements.txt

4. Запустите приложение:
   .\.venv\Scripts\python.exe main.py