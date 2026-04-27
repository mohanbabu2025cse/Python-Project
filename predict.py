"""
model/predict.py
Inference for all 38 PlantVillage classes.
MobileNetV2 backbone — returns structured result dict.
"""

import os, json
import numpy as np
from PIL import Image
import tensorflow as tf

IMG_SIZE = 224

# ── Full 38-class metadata ─────────────────────────────────────────────────
# Every PlantVillage class has: severity, description, treatment, prevention
ALL_DISEASE_META = {

    # ── Apple ───────────────────────────────────────────────────────────────
    "Apple___Apple_scab": {
        "severity": "moderate",
        "description": "Fungal disease (Venturia inaequalis) producing olive-green to dark-brown velvety lesions on leaves, reducing photosynthesis.",
        "treatment": "Apply captan or myclobutanil fungicide every 7–10 days from bud break. Remove and destroy fallen leaves.",
        "prevention": ["Rake and burn fallen leaves in autumn", "Prune for better air circulation", "Apply lime-sulfur dormant spray"],
    },
    "Apple___Black_rot": {
        "severity": "severe",
        "description": "Fungal disease (Botryosphaeria obtusa) causing circular brown lesions with purple margins; can kill branches.",
        "treatment": "Prune infected wood 15 cm below visible canker. Apply captan or copper fungicide. Remove mummified fruit.",
        "prevention": ["Remove dead wood during dormancy", "Avoid bark wounds", "Apply bordeaux mixture in spring"],
    },
    "Apple___Cedar_apple_rust": {
        "severity": "moderate",
        "description": "Rust fungus (Gymnosporangium juniperi-virginianae) creating bright orange-yellow spots with spore tubes on leaf undersides.",
        "treatment": "Apply myclobutanil or propiconazole fungicide at pink bud stage; repeat every 7–10 days for 3–4 applications.",
        "prevention": ["Remove nearby juniper/cedar hosts", "Plant resistant apple varieties (Liberty, Redfree)", "Apply preventive fungicide early season"],
    },
    "Apple___healthy": {
        "severity": "healthy",
        "description": "Leaf appears healthy with normal green coloration and no visible disease lesions or pest damage.",
        "treatment": "No treatment required. Continue regular orchard management practices.",
        "prevention": ["Regular scouting", "Balanced fertilization", "Adequate irrigation"],
    },

    # ── Blueberry ───────────────────────────────────────────────────────────
    "Blueberry___healthy": {
        "severity": "healthy",
        "description": "Healthy blueberry leaf with normal appearance and no signs of disease or nutrient deficiency.",
        "treatment": "No treatment required.",
        "prevention": ["Maintain soil pH 4.5–5.5", "Regular mulching", "Proper irrigation scheduling"],
    },

    # ── Cherry ──────────────────────────────────────────────────────────────
    "Cherry_(including_sour)___Powdery_mildew": {
        "severity": "moderate",
        "description": "Fungal disease (Podosphaera clandestina) forming white powdery patches on upper leaf surfaces, curling young leaves.",
        "treatment": "Apply sulfur-based or potassium bicarbonate fungicide. Neem oil sprays are effective for mild infections.",
        "prevention": ["Ensure good air circulation by pruning", "Avoid overhead irrigation", "Apply preventive sulfur at bud swell"],
    },
    "Cherry_(including_sour)___healthy": {
        "severity": "healthy",
        "description": "Cherry leaf is healthy with typical glossy green appearance and no disease indicators.",
        "treatment": "No treatment required.",
        "prevention": ["Annual pruning for open canopy", "Weed control under trees", "Balanced NPK fertilization"],
    },

    # ── Corn ────────────────────────────────────────────────────────────────
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "severity": "moderate",
        "description": "Fungal disease (Cercospora zeae-maydis) producing rectangular gray-brown lesions between leaf veins, reducing grain yield.",
        "treatment": "Apply azoxystrobin or propiconazole fungicide at tasseling. Effective in high-humidity conditions.",
        "prevention": ["Crop rotation with non-host crops", "Tillage to bury infected residue", "Plant resistant hybrids"],
    },
    "Corn_(maize)___Common_rust_": {
        "severity": "moderate",
        "description": "Rust fungus (Puccinia sorghi) producing small brick-red to brown oval pustules on both leaf surfaces.",
        "treatment": "Apply triazole (tebuconazole) or strobilurin (azoxystrobin) fungicide if disease is widespread before tasseling.",
        "prevention": ["Plant resistant hybrids (most modern varieties carry Rp resistance)", "Early planting to avoid peak spore season", "Monitor regularly from V6 stage"],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "severity": "moderate",
        "description": "Fungal disease (Setosphaeria turcica) producing long cigar-shaped tan to gray lesions 2.5–15 cm long on leaves.",
        "treatment": "Apply fungicide (propiconazole or azoxystrobin) at early tasseling if lesions appear on lower leaves before VT.",
        "prevention": ["Plant resistant hybrids (Ht1/Ht2 genes)", "Crop rotation", "Residue management by deep tillage"],
    },
    "Corn_(maize)___healthy": {
        "severity": "healthy",
        "description": "Corn leaf is healthy with vibrant green color and no disease symptoms visible.",
        "treatment": "No treatment required.",
        "prevention": ["Balanced fertilization", "Adequate plant spacing", "Scout regularly from emergence"],
    },

    # ── Grape ───────────────────────────────────────────────────────────────
    "Grape___Black_rot": {
        "severity": "severe",
        "description": "Fungal disease (Guignardia bidwellii) causing tan circular lesions with dark borders on leaves; shrivels fruit to hard black mummies.",
        "treatment": "Apply myclobutanil or mancozeb fungicide from pre-bloom through 4 weeks post-bloom. Remove mummified clusters.",
        "prevention": ["Remove all mummified fruit and infected canes", "Train vines for air circulation", "Apply dormant lime-sulfur spray"],
    },
    "Grape___Esca_(Black_Measles)": {
        "severity": "severe",
        "description": "Complex fungal disease causing tiger-stripe pattern on leaves, dried fruit with black spots, and internal wood discoloration.",
        "treatment": "No curative treatment available. Remove and destroy severely infected vines. Protect pruning wounds with fungicide paste.",
        "prevention": ["Apply wound protectant (Trichoderma) after pruning", "Avoid large pruning cuts", "Replace severely affected vines"],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "severity": "moderate",
        "description": "Fungal disease (Pseudocercospora vitis) causing dark angular brown lesions that may coalesce, causing premature leaf drop.",
        "treatment": "Apply copper-based or mancozeb fungicide at first sign of symptoms. Repeat every 10–14 days in humid weather.",
        "prevention": ["Improve air circulation through canopy management", "Avoid overhead irrigation", "Apply copper fungicide preventively"],
    },
    "Grape___healthy": {
        "severity": "healthy",
        "description": "Grapevine leaf appears healthy with characteristic lobed shape and no disease symptoms.",
        "treatment": "No treatment required.",
        "prevention": ["Maintain balanced vine nutrition", "Annual cane pruning", "Monitor for early disease signs"],
    },

    # ── Orange ──────────────────────────────────────────────────────────────
    "Orange___Haunglongbing_(Citrus_greening)": {
        "severity": "severe",
        "description": "Devastating bacterial disease (Candidatus Liberibacter asiaticus) spread by psyllid insects; causes yellowing in asymmetric blotchy mottle pattern.",
        "treatment": "No cure exists. Remove and destroy infected trees immediately to prevent spread. Control Asian citrus psyllid vectors with systemic insecticides.",
        "prevention": ["Inspect and quarantine new plant material", "Control psyllid with imidacloprid or spinosad", "Plant certified disease-free nursery stock"],
    },

    # ── Peach ───────────────────────────────────────────────────────────────
    "Peach___Bacterial_spot": {
        "severity": "moderate",
        "description": "Bacterial disease (Xanthomonas arboricola pv. pruni) causing water-soaked angular spots that turn purple-brown; leaves may have shot-hole appearance.",
        "treatment": "Apply copper-based bactericide (copper hydroxide) at petal fall and repeat every 10–14 days during wet weather.",
        "prevention": ["Plant resistant varieties (Contender, Redhaven)", "Avoid overhead irrigation", "Prune for air circulation"],
    },
    "Peach___healthy": {
        "severity": "healthy",
        "description": "Peach leaf shows healthy appearance with normal lanceolate shape and no disease signs.",
        "treatment": "No treatment required.",
        "prevention": ["Regular pruning for open center form", "Balanced fertilization", "Monitor for peach leaf curl in spring"],
    },

    # ── Pepper ──────────────────────────────────────────────────────────────
    "Pepper,_bell___Bacterial_spot": {
        "severity": "moderate",
        "description": "Bacterial disease (Xanthomonas euvesicatoria) causing small water-soaked lesions that turn brown with yellow halos on leaves.",
        "treatment": "Apply copper bactericide + mancozeb mixture. Remove heavily infected plants. Avoid working in wet fields.",
        "prevention": ["Use certified disease-free transplants", "Crop rotation (3+ years)", "Avoid overhead irrigation"],
    },
    "Pepper,_bell___healthy": {
        "severity": "healthy",
        "description": "Bell pepper leaf is healthy with normal deep-green color and no visible disease or pest damage.",
        "treatment": "No treatment required.",
        "prevention": ["Regular scouting for aphids and thrips", "Drip irrigation preferred", "Balanced fertilization with calcium"],
    },

    # ── Potato ──────────────────────────────────────────────────────────────
    "Potato___Early_blight": {
        "severity": "moderate",
        "description": "Fungal disease (Alternaria solani) causing dark brown concentric-ring (target-like) lesions, starting on older lower leaves.",
        "treatment": "Apply chlorothalonil, mancozeb, or azoxystrobin fungicide every 7–10 days starting at first sign.",
        "prevention": ["Crop rotation (3-year minimum)", "Plant certified seed potatoes", "Maintain adequate plant nutrition (especially nitrogen)"],
    },
    "Potato___Late_blight": {
        "severity": "severe",
        "description": "Oomycete disease (Phytophthora infestans) causing irregular water-soaked patches turning dark brown, with white mold on underside in humid conditions.",
        "treatment": "Apply metalaxyl + mancozeb or cymoxanil fungicide immediately. Destroy severely infected plants. Do not compost.",
        "prevention": ["Use resistant varieties (Sarpo Mira, Defender)", "Avoid overhead irrigation", "Remove volunteer potato plants"],
    },
    "Potato___healthy": {
        "severity": "healthy",
        "description": "Potato leaf appears healthy with normal compound leaf structure and no disease symptoms.",
        "treatment": "No treatment required.",
        "prevention": ["Use certified disease-free seed tubers", "Hilling to prevent tuber greening", "Scout regularly from emergence"],
    },

    # ── Raspberry ───────────────────────────────────────────────────────────
    "Raspberry___healthy": {
        "severity": "healthy",
        "description": "Raspberry leaf is healthy with normal pinnate structure and no signs of disease.",
        "treatment": "No treatment required.",
        "prevention": ["Prune old floricanes after fruiting", "Maintain trellis for air circulation", "Remove wild brambles nearby"],
    },

    # ── Soybean ─────────────────────────────────────────────────────────────
    "Soybean___healthy": {
        "severity": "healthy",
        "description": "Soybean leaf is healthy with normal trifoliate structure and uniform green color.",
        "treatment": "No treatment required.",
        "prevention": ["Crop rotation with corn or wheat", "Scout for sudden death syndrome after cold wet spring", "Monitor for soybean aphid from V2"],
    },

    # ── Squash ──────────────────────────────────────────────────────────────
    "Squash___Powdery_mildew": {
        "severity": "moderate",
        "description": "Fungal disease (Podosphaera xanthii) forming white powdery colonies on leaf surfaces, causing premature senescence.",
        "treatment": "Apply potassium bicarbonate, neem oil, or sulfur fungicide at first sign. Repeat every 7–10 days.",
        "prevention": ["Plant resistant varieties (Butternut, Dunja)", "Maintain plant spacing for airflow", "Avoid excess nitrogen fertilization"],
    },

    # ── Strawberry ──────────────────────────────────────────────────────────
    "Strawberry___Leaf_scorch": {
        "severity": "moderate",
        "description": "Fungal disease (Diplocarpon earliana) causing small purple to brown spots with red-purple halos, giving scorched appearance.",
        "treatment": "Apply captan or myclobutanil fungicide. Remove and destroy old infected leaves after harvest.",
        "prevention": ["Plant in well-drained soil", "Renovate beds after harvest by mowing foliage", "Avoid overhead irrigation"],
    },
    "Strawberry___healthy": {
        "severity": "healthy",
        "description": "Strawberry leaf appears healthy with typical trifoliate structure and no disease symptoms.",
        "treatment": "No treatment required.",
        "prevention": ["Annual bed renovation", "Avoid planting in Verticillium-infected soil", "Mulch with straw to prevent splash"],
    },

    # ── Tomato ──────────────────────────────────────────────────────────────
    "Tomato___Bacterial_spot": {
        "severity": "moderate",
        "description": "Bacterial disease (Xanthomonas perforans) causing small water-soaked spots that turn brown with yellow halos on leaves and fruit.",
        "treatment": "Apply copper bactericide + mancozeb. Remove infected plant debris. Avoid working in wet conditions.",
        "prevention": ["Use disease-free certified seed", "Crop rotation", "Drip irrigation to keep foliage dry"],
    },
    "Tomato___Early_blight": {
        "severity": "moderate",
        "description": "Fungal disease (Alternaria solani) causing dark brown bull's-eye concentric lesions, beginning on older lower leaves.",
        "treatment": "Apply chlorothalonil, mancozeb, or azoxystrobin fungicide every 7–10 days. Remove lower infected leaves.",
        "prevention": ["Mulch to reduce soil splash", "Crop rotation", "Stake plants to improve air circulation"],
    },
    "Tomato___Late_blight": {
        "severity": "severe",
        "description": "Oomycete (Phytophthora infestans) causing water-soaked gray-green patches turning brown with white mold underside in humid weather.",
        "treatment": "Apply copper fungicide or metalaxyl immediately. Remove and bag infected plants. Do not compost.",
        "prevention": ["Plant resistant varieties (Iron Lady, Mountain Merit)", "Avoid overhead irrigation", "Space plants for airflow"],
    },
    "Tomato___Leaf_Mold": {
        "severity": "moderate",
        "description": "Fungal disease (Passalora fulva) causing pale yellow spots on upper leaf surface with olive-green to grayish-brown mold on underside.",
        "treatment": "Apply chlorothalonil or copper fungicide. Improve ventilation in greenhouse settings. Remove lower infected leaves.",
        "prevention": ["Maintain humidity below 85% in greenhouse", "Ensure adequate plant spacing", "Use resistant varieties (Jasper, Plum Regal)"],
    },
    "Tomato___Septoria_leaf_spot": {
        "severity": "moderate",
        "description": "Fungal disease (Septoria lycopersici) causing numerous small circular spots with dark borders and light centers, leading to defoliation.",
        "treatment": "Apply chlorothalonil, mancozeb, or copper fungicide. Remove heavily infected lower leaves. Mulch soil surface.",
        "prevention": ["Crop rotation (2–3 years)", "Avoid overhead watering", "Stake plants off the ground"],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "severity": "moderate",
        "description": "Pest infestation (Tetranychus urticae) causing stippled yellow-bronze discoloration on leaves with fine webbing on underside.",
        "treatment": "Apply miticide (abamectin, bifenazate) or insecticidal soap. Spray undersides of leaves. Repeat after 5–7 days.",
        "prevention": ["Maintain adequate soil moisture (drought stress worsens outbreaks)", "Introduce predatory mites (Phytoseiulus persimilis)", "Avoid excessive nitrogen"],
    },
    "Tomato___Target_Spot": {
        "severity": "moderate",
        "description": "Fungal disease (Corynespora cassiicola) causing circular brown lesions with concentric rings and yellow halos on leaves.",
        "treatment": "Apply fluxapyroxad + pyraclostrobin or chlorothalonil fungicide. Remove infected leaves.",
        "prevention": ["Improve air circulation", "Avoid prolonged leaf wetness", "Rotate with non-solanaceous crops"],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "severity": "severe",
        "description": "Viral disease (TYLCV) spread by whiteflies causing upward leaf curling, yellowing, and severe stunting; no cure once infected.",
        "treatment": "Remove and destroy infected plants. Control whitefly vector with imidacloprid or thiamethoxam soil drench.",
        "prevention": ["Plant resistant varieties (Ty-1/Ty-3 gene)", "Use reflective mulch to deter whiteflies", "Install insect-proof mesh in greenhouse"],
    },
    "Tomato___Tomato_mosaic_virus": {
        "severity": "severe",
        "description": "Viral disease (ToMV) causing mottled yellow-green mosaic pattern on leaves, leaf distortion, and reduced fruit quality.",
        "treatment": "No cure. Remove and destroy infected plants. Disinfect tools with 10% bleach solution between cuts.",
        "prevention": ["Use certified virus-free seed", "Wash hands before handling plants", "Control aphid and thrips vectors"],
    },
    "Tomato___healthy": {
        "severity": "healthy",
        "description": "Tomato leaf appears healthy with normal pinnate structure and deep-green coloration.",
        "treatment": "No treatment required.",
        "prevention": ["Regular scouting", "Balanced fertilization", "Maintain adequate calcium to prevent blossom-end rot"],
    },
}


def get_meta(class_name: str) -> dict:
    if class_name in ALL_DISEASE_META:
        return ALL_DISEASE_META[class_name]
    # Fuzzy fallback: strip underscores and try partial match
    for key in ALL_DISEASE_META:
        if class_name.lower().replace("_", "") in key.lower().replace("_", ""):
            return ALL_DISEASE_META[key]
    is_healthy = "healthy" in class_name.lower()
    parts = class_name.replace("___", " — ").replace("_", " ").title()
    return {
        "severity": "healthy" if is_healthy else "moderate",
        "description": f"{'Healthy plant detected.' if is_healthy else f'Disease detected: {parts}. Consult a plant pathologist for specific guidance.'}",
        "treatment": "No treatment required." if is_healthy else "Apply appropriate pesticide or fungicide based on causal agent. Consult an agronomist.",
        "prevention": ["Regular crop monitoring", "Good sanitation practices", "Crop rotation"],
    }


class PlantDiseasePredictor:
    def __init__(self, model_path: str, class_indices_path: str):
        print(f"[*] Loading model from {model_path}")
        self.model = tf.keras.models.load_model(model_path)
        with open(class_indices_path) as f:
            raw = json.load(f)
        # Support both {idx: name} and {name: idx} formats
        first_key = next(iter(raw))
        if first_key.isdigit():
            self.class_map = {int(k): v for k, v in raw.items()}
        else:
            self.class_map = {int(v): k for k, v in raw.items()}
        print(f"[✓] Model ready — {len(self.class_map)} classes loaded")

    def preprocess(self, image_path: str) -> np.ndarray:
        img = Image.open(image_path).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    def predict(self, image_path: str, top_k: int = 3) -> dict:
        tensor   = self.preprocess(image_path)
        probs    = self.model.predict(tensor, verbose=0)[0]
        top_idxs = np.argsort(probs)[::-1][:top_k]

        top_idx    = int(top_idxs[0])
        class_name = self.class_map[top_idx]
        confidence = float(probs[top_idx]) * 100

        # Parse plant and disease names
        parts      = class_name.split("___")
        plant      = parts[0].replace("_", " ").replace(",", "").strip()
        disease    = parts[1].replace("_", " ").strip() if len(parts) > 1 else "Healthy"

        meta = get_meta(class_name)

        alternatives = []
        for idx in top_idxs[1:]:
            alt_name = self.class_map[int(idx)]
            alt_parts = alt_name.split("___")
            alt_plant   = alt_parts[0].replace("_", " ").strip()
            alt_disease = alt_parts[1].replace("_", " ").strip() if len(alt_parts) > 1 else "Healthy"
            alternatives.append({
                "name":       f"{alt_plant} — {alt_disease}",
                "confidence": round(float(probs[int(idx)]) * 100, 1),
            })

        return {
            "class_name":  class_name,
            "plant":       plant,
            "disease":     disease,
            "confidence":  round(confidence, 1),
            "severity":    meta["severity"],
            "description": meta["description"],
            "treatment":   meta["treatment"],
            "prevention":  meta["prevention"],
            "alternatives": alternatives,
        }


# ── Singleton ──────────────────────────────────────────────────────────────
_predictor = None

_MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved")
MODEL_PATH  = os.path.join(_MODEL_DIR, "plant_disease_model.keras")
CLASS_PATH  = os.path.join(_MODEL_DIR, "class_indices.json")


def model_ready() -> bool:
    return os.path.exists(MODEL_PATH) and os.path.exists(CLASS_PATH)


def get_predictor() -> PlantDiseasePredictor:
    global _predictor
    if _predictor is None:
        _predictor = PlantDiseasePredictor(MODEL_PATH, CLASS_PATH)
    return _predictor


def predict_image(image_path: str) -> dict:
    return get_predictor().predict(image_path)
