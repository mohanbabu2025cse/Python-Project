# 🌿 PlantDx — Plant Disease Identification System
### Stack: Django · MongoDB · TensorFlow (MobileNetV2)

Identifies diseases in **all 14 plant species** across **38 classes** — not just tomato.  
Every prediction is stored in MongoDB via MongoEngine.

---

## Project Structure

```
plantdx/
├── manage.py                    ← Django entry point
├── requirements.txt
├── .env                         ← MongoDB URI + secret key
├── plantdx/                     ← Django project config
│   ├── settings.py              ← MongoDB connected via MongoEngine
│   ├── urls.py
│   └── wsgi.py
├── api/                         ← Django REST Framework backend
│   ├── views.py                 ← predict, history, stats, health, classes
│   ├── models.py                ← MongoEngine documents (MongoDB)
│   └── urls.py
├── frontend/                    ← Django frontend app
│   ├── views.py
│   ├── templates/
│   │   ├── index.html
│   │   └── history.html         ← Browse MongoDB scan history
│   └── static/
│       ├── css/style.css
│       └── js/main.js
└── model/
    ├── train.py                 ← MobileNetV2 training (all 38 classes)
    ├── predict.py               ← Inference + full disease metadata
    └── saved/                   ← Model files go here after training
        ├── plant_disease_model.keras
        └── class_indices.json
```

---

## Quick Start

### 1. Install MongoDB
```bash
# Ubuntu/Debian
sudo apt install mongodb
sudo systemctl start mongodb

# macOS
brew install mongodb-community
brew services start mongodb-community
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment
Edit `.env` if needed (default connects to localhost MongoDB):
```
MONGO_URI=mongodb://localhost:27017/plantdx
```

### 4. Run the server (demo mode — no model needed)
```bash
python manage.py runserver
```
Open http://localhost:8000  
The app works in **demo mode** without a trained model.

---

## Train the Model (all 38 classes)

### Download PlantVillage dataset
```bash
pip install kaggle
# Put kaggle.json in ~/.kaggle/
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p dataset/ --unzip
```
Or download manually: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset  
Extract to `dataset/plantvillage/`

### Train
```bash
python model/train.py --data_dir dataset/plantvillage --epochs 25
```
- Phase 1: Trains classification head (MobileNetV2 frozen)
- Phase 2: Fine-tunes last 30 layers
- Best model saved to `model/saved/plant_disease_model.keras`
- `class_indices.json` maps index → class name for **all 38 classes**

### Restart server with trained model
```bash
python manage.py runserver
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict/` | Upload image → disease diagnosis |
| GET | `/api/history/?limit=20` | Fetch predictions from MongoDB |
| GET | `/api/stats/` | Aggregated disease statistics |
| GET | `/api/health/` | Server + model + MongoDB status |
| GET | `/api/classes/` | List all 38 detectable classes |

### Example — predict
```bash
curl -X POST http://localhost:8000/api/predict/ \
  -F "file=@apple_leaf.jpg"
```

Response:
```json
{
  "success": true,
  "result": {
    "plant": "Apple",
    "disease": "Apple scab",
    "confidence": 91.3,
    "severity": "moderate",
    "description": "...",
    "treatment": "...",
    "prevention": ["..."],
    "alternatives": [{"name": "Apple — Black rot", "confidence": 5.2}],
    "image_url": "/media/abc123.jpg"
  }
}
```

---

## All 38 Supported Classes

| Plant | Diseases |
|-------|---------|
| Apple | Apple scab, Black rot, Cedar apple rust, Healthy |
| Blueberry | Healthy |
| Cherry | Powdery mildew, Healthy |
| Corn | Cercospora leaf spot, Common rust, Northern leaf blight, Healthy |
| Grape | Black rot, Esca, Leaf blight, Healthy |
| Orange | Citrus greening (HLB) |
| Peach | Bacterial spot, Healthy |
| Pepper | Bacterial spot, Healthy |
| Potato | Early blight, Late blight, Healthy |
| Raspberry | Healthy |
| Soybean | Healthy |
| Squash | Powdery mildew |
| Strawberry | Leaf scorch, Healthy |
| Tomato | Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Yellow leaf curl virus, Mosaic virus, Healthy |

---

## MongoDB Collections

| Collection | Description |
|-----------|-------------|
| `prediction_records` | Every scan — image, result, confidence, timestamp |
| `disease_stats` | Per-disease aggregated counts and average confidence |

View your data:
```bash
mongosh plantdx
db.prediction_records.find().sort({created_at:-1}).limit(5).pretty()
db.disease_stats.find().sort({total_count:-1}).pretty()
```

---

## Why the old version only worked for Tomato

The previous Flask version used a model trained only on tomato classes, and `predict.py` had a hard-coded disease map limited to tomato. This version:
- Trains on **all 38 PlantVillage classes** from the full dataset
- `class_indices.json` is generated from actual training data (all plants)
- `ALL_DISEASE_META` in `predict.py` covers every single class with specific treatment/prevention info
- The fuzzy fallback in `get_meta()` handles any class not in the metadata map

---

*For research and educational use. Consult a certified agronomist for critical decisions.*
