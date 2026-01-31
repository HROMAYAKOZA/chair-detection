import os
import io
import sys
import time
import json
import sqlite3
import shutil
from datetime import datetime
from flask import Flask, request, jsonify, send_file, send_from_directory
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# Настройки
MODEL_PATH = os.environ.get('MODEL_PATH', 'model/yolov8n.pt')  # или 'yolov8n-seg.pt'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ONLY_CHAIRS = True
CHAIR_CONF_THRESHOLD = float(os.environ.get('CHAIR_CONF_THRESHOLD', 0.35))

DB_PATH = 'history.sqlite'
# RESULTS_DIR = os.path.join(BASE_DIR, 'results')
# UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
UPLOAD_DIR = 'uploads'
RESULTS_DIR = 'results'
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Инициализация
app = Flask(__name__, static_folder='static', static_url_path='', template_folder='static')
model = YOLO(MODEL_PATH)   # загружается при старте
MODEL_NAMES = model.model.names if hasattr(model, 'model') else getattr(model, 'names', None)
CHAIR_LABEL = 'chair'  # на COCO это 'chair'

# БД
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY,
            ts TEXT,
            filename TEXT,
            detected_chairs INTEGER,
            total_detections INTEGER,
            result_json TEXT,
            vis_path TEXT,
            processing_time REAL
        )
    ''')
    conn.commit()
    conn.close()

    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("ALTER TABLE history ADD COLUMN processing_time REAL")
        conn.commit()
    except Exception:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass

init_db()

def save_history(filename, detected_chairs, total_detections, result_json, vis_path, processing_time=None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
        INSERT INTO history (ts, filename, detected_chairs, total_detections, result_json, vis_path, processing_time)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (datetime.utcnow().isoformat(), filename, detected_chairs, total_detections, json.dumps(result_json), vis_path, processing_time))
    conn.commit()
    conn.close()

# Вспомогательные
def count_chairs_from_result(res):
    """
    res: ultralytics Results object (single image)
    Returns: (detected_chairs, total_detections, details_list)
    """
    detected = 0
    total = 0
    details = []

    boxes = getattr(res, 'boxes', None)
    if boxes is not None and len(boxes) > 0:
        try:
            cls_arr = boxes.cls.cpu().numpy().tolist()
        except Exception:
            try:
                data = boxes.data.cpu().numpy()
                cls_arr = data[:, 5].tolist()
            except Exception:
                cls_arr = []
        for i, cls in enumerate(cls_arr):
            try:
                conf = float(boxes.conf[i])
            except Exception:
                try:
                    conf = float(boxes.data.cpu().numpy()[i, 4])
                except Exception:
                    conf = None

            # treshold
            if conf is not None and conf < CHAIR_CONF_THRESHOLD:
                continue

            total += 1
            name = MODEL_NAMES[int(cls)] if MODEL_NAMES and int(cls) in MODEL_NAMES else str(int(cls))
            if not ONLY_CHAIRS or name == CHAIR_LABEL:
                details.append({'class_id': int(cls), 'class_name': name, 'conf': conf})
            if name == CHAIR_LABEL:
                detected += 1

    # для модели сегментации
    if total == 0:
        masks = getattr(res, 'masks', None)
        if masks is not None and len(masks) > 0:
            # masks.xy or masks.data might exist; количество сегментов = len(masks.data)
            try:
                n_masks = len(masks.data)
            except Exception:
                n_masks = 0
            total = n_masks
            # при отсутствии классов — считаем все как потенциальные объекты
            detected = n_masks

    return detected, total, details

def save_visualization(res, out_path):
    """
    получает Results object (single image), строит визуализацию и сохраняет
    """
    try:
        # только стулья
        if ONLY_CHAIRS:
            if not hasattr(res, 'orig_img') or res.orig_img is None:
                print("Warning: orig_img недоступен для фильтрации визуализации")
                return False
            
            img = res.orig_img.copy()  # BGR формат от OpenCV
            
            if hasattr(res, 'boxes') and res.boxes is not None:
                boxes_data = res.boxes.data.cpu().numpy()
                for box in boxes_data:
                    x1, y1, x2, y2, conf, cls = box
                    cls = int(cls)
                    # фильтруем по порогу уверенности
                    if conf < CHAIR_CONF_THRESHOLD:
                        continue
                    if MODEL_NAMES and cls in MODEL_NAMES and MODEL_NAMES[cls] == CHAIR_LABEL:
                        # рисуем только стулья
                        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        label = f"{CHAIR_LABEL} {conf:.2f}"
                        cv2.putText(
                            img, 
                            label, 
                            (int(x1), int(y1) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            0.5, 
                            (0, 255, 0), 
                            1
                        )
            
            cv2.imwrite(out_path, img)
            return True
        
        # режим без фильтрации
        img = res.plot()
        if img is not None:
            if img.shape[-1] == 3:
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            else:
                img_bgr = img
            cv2.imwrite(out_path, img_bgr)
            return True
    except Exception as e:
        print('visual save error', e)
    return False

# Эндпоинты
@app.route('/')
def index():
    print("working")
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/camera')
def camera_page():
    return app.send_static_file('camera.html')

@app.route('/infer', methods=['POST'])
def infer_image():
    """
    Принимает multipart/form-data с полем 'image' (файл).
    Возвращает JSON: detected_chairs, total_detections, boxes (список), saved_vis (путь), details.
    """
    if 'image' not in request.files:
        return jsonify({'error': 'no image provided'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'empty filename'}), 400

    ts = int(time.time())
    filename = f"{ts}_{file.filename}"
    in_path = os.path.join(UPLOAD_DIR, filename)
    file.save(in_path)

    # инференс
    start_t = time.time()
    results = model.predict(source=in_path, conf=CHAIR_CONF_THRESHOLD, imgsz=640, device='cpu')  # на GPU: device=0
    res = results[0] if isinstance(results, (list, tuple)) else results

    # Собираем боксы в удобный формат
    boxes_out = []
    total = 0
    detected_chairs = 0
    try:
        # boxes.data: [x1,y1,x2,y2,score,class]
        data = res.boxes.data.cpu().numpy() if hasattr(res.boxes, 'data') else None
        if data is not None:
            for row in data:
                x1, y1, x2, y2, score, cls = row.tolist()
                cls = int(cls)
                # filter by confidence threshold
                if score < CHAIR_CONF_THRESHOLD:
                    continue
                name = MODEL_NAMES[cls] if MODEL_NAMES and cls in MODEL_NAMES else str(cls)
                if not ONLY_CHAIRS or name == CHAIR_LABEL:
                    boxes_out.append({
                        'xyxy': [float(x1), float(y1), float(x2), float(y2)],
                        'score': float(score),
                        'class_id': cls,
                        'class_name': name
                    })
                total += 1
                if name == CHAIR_LABEL:
                    detected_chairs += 1
    except Exception as e:
        print('box extraction error', e)

    # if ONLY_CHAIRS:
    #     boxes_out = [b for b in boxes_out if b['class_name'] == CHAIR_LABEL]

    # сохранить визуализацию
    vis_name = f"vis_{filename}"
    vis_path = os.path.join(RESULTS_DIR, vis_name)
    ok = save_visualization(res, vis_path)
    if not ok:
        vis_path = None

    processing_time = time.time() - start_t

    result_json = {
        'filename': filename,
        'detected_chairs': detected_chairs,
        'total_detections': total,
        'boxes': boxes_out,
        'processing_time': processing_time
    }

    save_history(filename, detected_chairs, total, result_json, vis_path, processing_time)
    return jsonify(result_json)

@app.route('/infer_dir', methods=['POST'])
def infer_dir():
    """
    Обработать все файлы в указанной папке на сервере (например chair_images).
    Тело: JSON { "dir": "chair_images", "limit": 100 }
    """
    data = request.get_json() or {}
    dir_rel = data.get('dir', 'chair_images')
    limit = int(data.get('limit', 200))
    src_dir = os.path.abspath(dir_rel)
    if not os.path.isdir(src_dir):
        return jsonify({'error': 'dir not found', 'path': src_dir}), 400

    out = []
    files = [f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:limit]
    for f in files:
        path = os.path.join(src_dir, f)
        start_t = time.time()
        results = model.predict(source=path, conf=CHAIR_CONF_THRESHOLD, imgsz=640, device=0)
        res = results[0] if isinstance(results, (list, tuple)) else results
        detected_chairs, total_detections, details = count_chairs_from_result(res)
        processing_time = time.time() - start_t
        ts = int(time.time())
        vis_name = f"vis_{ts}_{f}"
        vis_path = os.path.join(RESULTS_DIR, vis_name)
        save_visualization(res, vis_path)
        result_json = {
            'filename': f,
            'detected_chairs': detected_chairs,
            'total_detections': total_detections,
            'processing_time': processing_time
        }
        save_history(f, detected_chairs, total_detections, result_json, vis_path, processing_time)
        out.append(result_json)
    return jsonify({'processed': len(out), 'results': out})

@app.route('/history', methods=['GET'])
def history():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, ts, filename, detected_chairs, total_detections, vis_path, processing_time FROM history ORDER BY ts DESC LIMIT 200")
    rows = cur.fetchall()
    conn.close()
    out = [{'id': r[0], 'ts': r[1], 'filename': r[2], 'detected_chairs': r[3], 'total_detections': r[4], 'vis_path': r[5], 'processing_time': r[6]} for r in rows]
    return jsonify(out)


@app.route('/clear_history', methods=['POST'])
def clear_history():
    """
    Удаляет папку `results`, `uploads` и очищает таблицу истории в БД.
    """
    try:
        # Удаляем папки целиком
        if os.path.exists(RESULTS_DIR):
            shutil.rmtree(RESULTS_DIR)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        if os.path.exists(UPLOAD_DIR):
            shutil.rmtree(UPLOAD_DIR)
        os.makedirs(UPLOAD_DIR, exist_ok=True)

        # Очищаем таблицу истории
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute('DELETE FROM history')
        conn.commit()
        conn.close()

        return jsonify({'status': 'ok'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/export', methods=['GET'])
def export_excel():
    """
    Экспорт всей истории в Excel
    """
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM history ORDER BY ts DESC", conn)
    conn.close()
    out_path = os.path.join(RESULTS_DIR, f"report_{int(time.time())}.xlsx")
    df.to_excel(out_path, index=False)
    return send_file(out_path, as_attachment=True)

@app.route('/vis/<path:filename>', methods=['GET'])
def get_vis(filename):
    # Убираем префикс 'results/' если есть
    if filename.startswith('results/'):
        filename = filename[len('results/'):]
    
    safe_path = os.path.join(RESULTS_DIR, filename)
    # print(f"Full path: '{safe_path}'", flush=True)
    # print(f"File exists: {os.path.exists(safe_path)}", flush=True)
    
    if not os.path.exists(safe_path):
        print(f"NOT FOUND: {safe_path}", flush=True)
        return jsonify({'error': 'visualization not found'}), 404
    
    return send_from_directory(RESULTS_DIR, filename)

# Запуск
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
