# Chair Detection Web Application

Веб-приложение для анализа заполненности помещений по детектированию стульев с помощью YOLOv8.

![ScreenShot](page.png)

## Возможности

- **Анализ изображений** — загрузка и автоматическая обработка изображений
- **Режим камеры** — реал-тайм анализ с вебкамеры
- **Парсинг папок** — массовая обработка изображений из папки
- **История** — сохранение всех результатов в SQLite, экспорт в Excel

## Установка (локально)

### Зависимости
- Python 3.10+
- PyTorch / OpenCV
- YOLOv8

### Быстрый старт

```bash
# Установить зависимости и torch
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 # пример

# Скачать датасет (опционально)
python extract_chair_images.py --download

# Запустить приложение
python app.py
```

Приложение будет доступно на `http://localhost:5000`

## Docker

### Сборка образа

```bash
docker build -t chair-detector .
```

### Запуск с Docker

```bash
docker run -p 5000:5000 chair-detector
```

### Использование Docker Compose

```bash
docker-compose up --build
```

## Переменные окружения

- `MODEL_PATH` — путь к YOLOv8 модели (по умолчанию: `model/yolov8n.pt`)
- `CHAIR_CONF_THRESHOLD` — порог уверенности для детекции стульев (по умолчанию: `0.35`)

## API Endpoints

### POST `/infer`
Обработка загруженного изображения.

**Request:** multipart/form-data с полем `image`

**Response:**
```json
{
  "filename": "image.jpg",
  "detected_chairs": 5,
  "total_detections": 5,
  "processing_time": 1.23,
  "boxes": [...]
}
```

### POST `/infer_dir`
Массовая обработка папки.

**Request:** `{ "dir": "chair_images", "limit": 100 }`

### GET `/history`
Получить историю всех обработок.

### GET `/export`
Скачать историю в формате Excel.

### POST `/clear_history`
Очистить историю и удалить файлы результатов.
