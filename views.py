"""
api/views.py
Django REST Framework views for plant disease API.
"""

import os, uuid, sys
from pathlib import Path
from rest_framework.views      import APIView
from rest_framework.response   import Response
from rest_framework.parsers    import MultiPartParser
from rest_framework            import status
from django.conf               import settings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

UPLOAD_DIR = Path(settings.MEDIA_ROOT)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {"png", "jpg", "jpeg", "webp", "bmp"}

DEMO_RESULT = {
    "plant":       "Tomato",
    "disease":     "Early blight",
    "class_name":  "Tomato___Early_blight",
    "confidence":  93.7,
    "severity":    "moderate",
    "description": "Fungal disease caused by Alternaria solani. Forms dark brown concentric-ring (target-like) lesions on older leaves first, progressing upward.",
    "treatment":   "Apply chlorothalonil or mancozeb fungicide every 7–10 days. Remove and destroy infected leaves promptly.",
    "prevention":  ["Crop rotation (3-year)", "Mulch to reduce soil splash", "Avoid overhead watering"],
    "alternatives": [
        {"name": "Tomato — Septoria leaf spot", "confidence": 4.1},
        {"name": "Tomato — Target spot",        "confidence": 2.2},
    ],
}


def _check_model():
    from model.predict import model_ready
    return model_ready()


class PredictView(APIView):
    """POST /api/predict/ — Upload leaf image, return disease diagnosis."""
    parser_classes = [MultiPartParser]

    def post(self, request):
        if "file" not in request.FILES:
            return Response({"error": "No file uploaded", "code": "NO_FILE"}, status=400)

        f    = request.FILES["file"]
        ext  = f.name.rsplit(".", 1)[-1].lower() if "." in f.name else ""
        if ext not in ALLOWED_EXTS:
            return Response({"error": f"File type .{ext} not supported", "code": "BAD_TYPE"}, status=400)

        filename  = f"{uuid.uuid4().hex}.{ext}"
        save_path = UPLOAD_DIR / filename
        with open(save_path, "wb+") as dest:
            for chunk in f.chunks():
                dest.write(chunk)

        image_url = f"/media/{filename}"

        if not _check_model():
            # Demo mode — dynamic fallback
            import random
            from model.predict import ALL_DISEASE_META
            
            # Try to match plant name from filename
            query = f.name.lower()
            matched_keys = [k for k in ALL_DISEASE_META.keys() if k.split("___")[0].lower() in query]
            demo_key = random.choice(matched_keys) if matched_keys else random.choice(list(ALL_DISEASE_META.keys()))
            demo_meta = ALL_DISEASE_META[demo_key]
            
            parts = demo_key.split("___")
            plant = parts[0].replace("_", " ").strip()
            disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else "Healthy"
            
            # Mock confidence and alternatives
            conf = round(random.uniform(85.0, 98.9), 1)
            alts = [{"name": "Uncertain variant", "confidence": round(100.0 - conf, 1)}] if not "healthy" in demo_key.lower() else []

            result = {
                "plant":       plant,
                "disease":     disease,
                "class_name":  demo_key,
                "confidence":  conf,
                "severity":    demo_meta.get("severity", "moderate"),
                "description": demo_meta.get("description", ""),
                "treatment":   demo_meta.get("treatment", ""),
                "prevention":  demo_meta.get("prevention", []),
                "alternatives": alts,
                "image_url":   image_url
            }
            self._save_to_mongo(result, demo=True, ip=self._get_ip(request))
            return Response({"success": True, "result": result, "demo": True})

        try:
            from model.predict import predict_image
            result = predict_image(str(save_path))
            result["image_url"] = image_url
            self._save_to_mongo(result, demo=False, ip=self._get_ip(request))
            return Response({"success": True, "result": result})
        except Exception as exc:
            return Response({"error": str(exc), "code": "INFERENCE_ERROR"}, status=500)

    def _get_ip(self, req):
        x_forwarded = req.META.get("HTTP_X_FORWARDED_FOR")
        return x_forwarded.split(",")[0] if x_forwarded else req.META.get("REMOTE_ADDR", "")

    def _save_to_mongo(self, result: dict, demo: bool, ip: str):
        try:
            from api.models import PredictionRecord, AlternativePrediction, DiseaseStats
            alts = [AlternativePrediction(name=a["name"], confidence=a["confidence"])
                    for a in result.get("alternatives", [])]
            rec = PredictionRecord(
                image_filename = result.get("image_url", "").split("/")[-1],
                image_url      = result.get("image_url"),
                plant          = result.get("plant", ""),
                disease        = result.get("disease", ""),
                class_name     = result.get("class_name", ""),
                confidence     = result.get("confidence", 0.0),
                severity       = result.get("severity", "moderate"),
                description    = result.get("description", ""),
                treatment      = result.get("treatment", ""),
                prevention     = result.get("prevention", []),
                alternatives   = alts,
                demo_mode      = demo,
                client_ip      = ip,
            )
            rec.save()
            DiseaseStats.increment(
                result.get("class_name", ""),
                result.get("plant", ""),
                result.get("disease", ""),
                result.get("confidence", 0.0),
            )
        except Exception as e:
            print(f"[!] MongoDB save error: {e}")


class HistoryView(APIView):
    """GET /api/history/?limit=20 — Return recent predictions from MongoDB."""

    def get(self, request):
        try:
            from api.models import PredictionRecord
            limit = int(request.query_params.get("limit", 20))
            limit = min(limit, 100)
            records = PredictionRecord.objects.order_by("-created_at")[:limit]
            return Response({
                "success": True,
                "count":   records.count(),
                "results": [r.to_dict() for r in records],
            })
        except Exception as exc:
            return Response({"error": str(exc)}, status=500)


class StatsView(APIView):
    """GET /api/stats/ — Disease frequency stats from MongoDB."""

    def get(self, request):
        try:
            from api.models import PredictionRecord, DiseaseStats
            total    = PredictionRecord.objects.count()
            top      = DiseaseStats.objects.order_by("-total_count")[:10]
            by_plant = {}
            for r in PredictionRecord.objects.only("plant"):
                by_plant[r.plant] = by_plant.get(r.plant, 0) + 1

            return Response({
                "success":     True,
                "total_scans": total,
                "top_diseases": [
                    {"name": d.disease, "plant": d.plant,
                     "count": d.total_count, "avg_confidence": round(d.avg_confidence, 1)}
                    for d in top
                ],
                "by_plant": by_plant,
            })
        except Exception as exc:
            return Response({"error": str(exc)}, status=500)


class HealthView(APIView):
    """GET /api/health/ — Server + model + MongoDB status."""

    def get(self, request):
        import datetime
        mongo_ok = False
        try:
            from api.models import PredictionRecord
            PredictionRecord.objects.count()
            mongo_ok = True
        except Exception:
            pass

        return Response({
            "status":      "ok",
            "model_ready": _check_model(),
            "mongodb":     "connected" if mongo_ok else "disconnected",
            "timestamp":   datetime.datetime.utcnow().isoformat(),
        })


class ClassesView(APIView):
    """GET /api/classes/ — List all detectable disease classes."""

    def get(self, request):
        from model.predict import ALL_DISEASE_META
        classes = [
            {"class": k,
             "plant": k.split("___")[0].replace("_", " "),
             "disease": k.split("___")[1].replace("_", " ") if "___" in k else "Healthy",
             "severity": v["severity"]}
            for k, v in ALL_DISEASE_META.items()
        ]
        return Response({"success": True, "total": len(classes), "classes": classes})
