import os
import shutil
import sys
import zipfile
from pycocotools.coco import COCO
from tqdm import tqdm
import urllib.request

ANN_FILE = 'coco/annotations/instances_val2017.json'
IMG_DIR = 'coco/val2017'
OUT_DIR = 'chair_images'
DOWNLOAD_DIR = "coco"

URLS = [
    "http://images.cocodataset.org/zips/val2017.zip",
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
]

CHAIR_ID = 62
MAX_IMAGES = 200  # сколько картинок взять

download = False
if len(sys.argv) > 1:
    if sys.argv[1] == "--download":
        download = True
else:
    ask = input('Скачать валидационный датасет COCO? (y/n): ')
    if ask.lower() == 'y':
        download = True
if download.lower() == 'y':
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    for url in URLS:
        filename = os.path.basename(url)
        zip_path = os.path.join(DOWNLOAD_DIR, filename)
        if os.path.exists(zip_path):
            print(f"Файл уже существует: {zip_path}")
            continue
        print(f"Скачивание: {url}")
        urllib.request.urlretrieve(url, zip_path)
        print(f"Распаковка: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(DOWNLOAD_DIR)

os.makedirs(OUT_DIR, exist_ok=True)

coco = COCO(ANN_FILE)
img_ids = coco.getImgIds(catIds=[CHAIR_ID])

for img_id in tqdm(img_ids[:MAX_IMAGES]):
    img = coco.loadImgs(img_id)[0]
    src = os.path.join(IMG_DIR, img['file_name'])
    dst = os.path.join(OUT_DIR, img['file_name'])
    shutil.copy(src, dst)

print(f'Скопировано {len(img_ids[:MAX_IMAGES])} изображений')
