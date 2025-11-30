# Rice Leaf Segmentation API - Backend

Backend API untuk aplikasi segmentasi daun padi menggunakan model SegFormer.

## 📋 Daftar Isi

- [Fitur](#fitur)
- [Struktur Proyek](#struktur-proyek)
- [Instalasi](#instalasi)
- [Konfigurasi](#konfigurasi)
- [Menjalankan Aplikasi](#menjalankan-aplikasi)
- [API Endpoints](#api-endpoints)
- [Contoh Penggunaan](#contoh-penggunaan)

## ✨ Fitur

- **Single Image Prediction**: Upload satu gambar untuk mendapatkan hasil segmentasi
- **Batch Prediction**: Upload multiple gambar sekaligus
- **Visualisasi**: Mendapatkan hasil dalam bentuk binary mask atau overlay
- **Base64 Encoding**: Hasil image dikembalikan dalam format base64 untuk kemudahan integrasi
- **Model Variants**: Mendukung SegFormer B0, B3, dan B5
- **CORS Support**: Siap diintegrasikan dengan frontend

## 📁 Struktur Proyek

```
be-semantic-segformer/
├── app/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── segformer.py          # Arsitektur model SegFormer
│   ├── services/
│   │   ├── __init__.py
│   │   └── segmentation_service.py  # Service untuk prediksi
│   ├── routes/
│   │   ├── __init__.py
│   │   └── segmentation_routes.py   # API endpoints
│   └── utils/
│       ├── __init__.py
│       └── image_utils.py         # Utility functions
├── saved_models/
│   └── segformer_B5_final.pth    # Model weights (letakkan di sini)
├── uploads/                       # Temporary upload folder
├── outputs/                       # Output images folder
├── app.py                         # Main application
├── config.py                      # Configuration
├── requirements.txt               # Dependencies
├── .env.example                   # Environment variables template
└── README.md

```

## 🚀 Instalasi

### 1. Clone Repository

```bash
cd be-semantic-segformer
```

### 2. Buat Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup Model

Letakkan file model SegFormer (`.pth`) Anda di folder `saved_models/`:

```bash
# Pastikan file model ada di folder saved_models
saved_models/segformer_B5_final.pth
```

## ⚙️ Konfigurasi

### 1. Copy file environment

```bash
cp .env.example .env
```

### 2. Edit `.env` file

```env
FLASK_ENV=development
FLASK_DEBUG=True
SECRET_KEY=your-secret-key-here

MODEL_PATH=saved_models/segformer_B5_final.pth
MODEL_VARIANT=B5
NUM_CLASSES=2

DEVICE=auto  # auto, cuda, atau cpu
CORS_ORIGINS=*
PORT=5000
```

## 🏃 Menjalankan Aplikasi

### Development Mode

```bash
python app.py
```

Server akan berjalan di `http://localhost:5000`

### Production Mode

```bash
# Set environment
export FLASK_ENV=production  # Linux/Mac
set FLASK_ENV=production     # Windows

python app.py
```

## 📡 API Endpoints

### 1. Root Endpoint

**GET** `/`

Response:
```json
{
  "message": "Rice Leaf Segmentation API",
  "version": "1.0.0",
  "endpoints": {
    "health": "/api/segmentation/health",
    "model_info": "/api/segmentation/model-info",
    "predict": "/api/segmentation/predict",
    "predict_batch": "/api/segmentation/predict-batch"
  }
}
```

### 2. Health Check

**GET** `/api/segmentation/health`

Response:
```json
{
  "success": true,
  "service": "segmentation",
  "status": "ready"
}
```

### 3. Model Information

**GET** `/api/segmentation/model-info`

Response:
```json
{
  "success": true,
  "data": {
    "variant": "B5",
    "num_classes": 2,
    "input_size": [256, 256],
    "device": "cuda"
  }
}
```

### 4. Single Image Prediction

**POST** `/api/segmentation/predict`

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body:
  - `file`: Image file (PNG, JPG, JPEG)
  - `visualization` (optional): `mask` | `overlay` | `both` (default: `mask`)

**Response:**
```json
{
  "success": true,
  "data": {
    "mask_base64": "iVBORw0KGgoAAAANS...",
    "overlay_base64": "iVBORw0KGgoAAAANS...",
    "original_size": [512, 512],
    "predictions": {
      "disease_pixels": 12345,
      "total_pixels": 262144,
      "disease_percentage": 4.71
    }
  }
}
```

### 5. Batch Prediction

**POST** `/api/segmentation/predict-batch`

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body:
  - `files`: Multiple image files

**Response:**
```json
{
  "success": true,
  "data": {
    "results": [
      {
        "filename": "image1.jpg",
        "success": true,
        "mask_base64": "iVBORw0KGgoAAAANS...",
        "predictions": {
          "disease_pixels": 12345,
          "total_pixels": 262144,
          "disease_percentage": 4.71
        }
      }
    ],
    "total_processed": 1
  }
}
```

### 6. Evaluate with Ground Truth

**POST** `/api/segmentation/evaluate`

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body:
  - `image`: Image file
  - `mask`: Ground truth mask file
  - `return_mask` (optional): `true` | `false` (default: `true`)

**Response:**
```json
{
  "success": true,
  "data": {
    "metrics": {
      "mean_iou": 0.8523,
      "pixel_accuracy": 0.9214,
      "per_class": {
        "class_0": {
          "iou": 0.9145,
          "class_accuracy": 0.9523,
          "total_pixels": 50000
        },
        "class_1": {
          "iou": 0.7901,
          "class_accuracy": 0.8456,
          "total_pixels": 15000
        }
      },
      "total_pixels": 65000,
      "correct_pixels": 59891
    },
    "predictions": {
      "disease_pixels": 12345,
      "total_pixels": 65000,
      "disease_percentage": 18.99
    },
    "mask_base64": "..."
  }
}
```

## 💻 Contoh Penggunaan

### Menggunakan cURL

```bash
# Single prediction
curl -X POST http://localhost:5000/api/segmentation/predict \
  -F "file=@path/to/image.jpg" \
  -F "visualization=both"

# Batch prediction
curl -X POST http://localhost:5000/api/segmentation/predict-batch \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg"

# Evaluate with ground truth
curl -X POST http://localhost:5000/api/segmentation/evaluate \
  -F "image=@test_image.jpg" \
  -F "mask=@ground_truth_mask.png"
```

### Menggunakan Python Requests

```python
import requests
import base64
from PIL import Image
from io import BytesIO

# Single prediction
url = "http://localhost:5000/api/segmentation/predict"
files = {'file': open('image.jpg', 'rb')}
data = {'visualization': 'both'}

response = requests.post(url, files=files, data=data)
result = response.json()

if result['success']:
    # Decode mask image
    mask_data = base64.b64decode(result['data']['mask_base64'])
    mask_image = Image.open(BytesIO(mask_data))
    mask_image.show()

    # Print statistics
    print(f"Disease percentage: {result['data']['predictions']['disease_percentage']:.2f}%")

# Evaluate with ground truth
url = "http://localhost:5000/api/segmentation/evaluate"
files = {
    'image': open('test_image.jpg', 'rb'),
    'mask': open('ground_truth_mask.png', 'rb')
}

response = requests.post(url, files=files)
result = response.json()

if result['success']:
    metrics = result['data']['metrics']
    print(f"Mean IoU: {metrics['mean_iou']:.4f}")
    print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")
    print(f"Class 0 IoU: {metrics['per_class']['class_0']['iou']:.4f}")
    print(f"Class 1 IoU: {metrics['per_class']['class_1']['iou']:.4f}")
```

### Menggunakan JavaScript (Frontend)

```javascript
// Single prediction
const formData = new FormData();
formData.append('file', fileInput.files[0]);
formData.append('visualization', 'both');

fetch('http://localhost:5000/api/segmentation/predict', {
  method: 'POST',
  body: formData
})
.then(response => response.json())
.then(data => {
  if (data.success) {
    // Display mask image
    const maskImg = document.getElementById('mask-img');
    maskImg.src = `data:image/png;base64,${data.data.mask_base64}`;

    // Display statistics
    console.log('Disease percentage:', data.data.predictions.disease_percentage);
  }
});
```

## 📊 Model Evaluation

### Menggunakan Script Test Evaluation

Untuk mengevaluasi model secara batch pada test dataset:

```bash
python test_evaluation.py \
  --model saved_models/segformer_B5_final.pth \
  --test-images path/to/test/images \
  --test-masks path/to/test/masks \
  --variant B5
```

Output:
```
============================================================
EVALUATION RESULTS
============================================================

Overall Metrics:
  Mean IoU (MIoU):      0.8523 (85.23%)
  Pixel Accuracy (PA):  0.9214 (92.14%)

Per-Class IoU:
  Class 0 (Background): 0.9145 (91.45%)
  Class 1 (Disease):    0.7901 (79.01%)

Standard Deviation:
  MIoU std:  0.0342
  PA std:    0.0189

============================================================
```

### Validasi Perhitungan Metrics

Untuk memvalidasi bahwa perhitungan metrics benar:

```bash
python test_metrics.py
```

Ini akan menjalankan test cases untuk memastikan:
- Perfect prediction → 100% accuracy
- Known scenarios → Nilai yang diharapkan
- Realistic scenarios → Hasil yang masuk akal

## 🛠️ Troubleshooting

### Model tidak ditemukan
```
WARNING: Model file not found at saved_models/segformer_B5_final.pth
```
**Solusi**: Pastikan file model ada di folder `saved_models/`

### CUDA out of memory
```
RuntimeError: CUDA out of memory
```
**Solusi**: Set `DEVICE=cpu` di file `.env`

### Port sudah digunakan
```
OSError: [Errno 48] Address already in use
```
**Solusi**: Ubah `PORT` di file `.env` atau stop aplikasi yang menggunakan port tersebut

### Metrics Rendah (<50%)

Jika hasil evaluasi MIoU dan PA lebih rendah dari training:

**Kemungkinan Penyebab:**
1. **Ground truth mask tidak dimapping dengan benar**
   - Pastikan nilai pixel 38 dimapping ke class 1
   - Check dengan: `np.unique(mask_array)`

2. **Preprocessing berbeda antara training dan inference**
   - Pastikan normalisasi sama: `mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)`
   - Input size harus sama: `256x256`

3. **Model belum di-load dengan benar**
   - Pastikan variant model sama dengan yang ditraining
   - Check device compatibility (CUDA vs CPU)

**Cara Debugging:**
```bash
# 1. Test perhitungan metrics
python test_metrics.py

# 2. Evaluasi pada test dataset
python test_evaluation.py --model saved_models/segformer_B5_final.pth \
  --test-images path/to/test/images \
  --test-masks path/to/test/masks

# 3. Test single image via API
curl -X POST http://localhost:5000/api/segmentation/evaluate \
  -F "image=@test_image.jpg" \
  -F "mask=@ground_truth.png"
```

## 📝 Catatan

- Maximum file size untuk upload: **16MB**
- Supported image formats: **PNG, JPG, JPEG**
- Input image akan diresize ke **256x256** untuk inference
- Output mask akan diresize kembali ke ukuran original image

## 🤝 Kontribusi

Untuk kontribusi atau bug reports, silakan buat issue atau pull request.

## 📄 License

MIT License
