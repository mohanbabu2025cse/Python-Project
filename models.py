"""
api/models.py
MongoEngine document models — stored in MongoDB
"""

import datetime
import mongoengine as me


class AlternativePrediction(me.EmbeddedDocument):
    """Runner-up disease predictions."""
    name       = me.StringField(required=True)
    confidence = me.FloatField(required=True)


class PredictionRecord(me.Document):
    """
    One prediction result saved to MongoDB.
    Collection: prediction_records
    """
    # Core result
    image_filename = me.StringField(required=True)
    image_url      = me.StringField()
    plant          = me.StringField(required=True)
    disease        = me.StringField(required=True)
    class_name     = me.StringField(required=True)
    confidence     = me.FloatField(required=True)
    severity       = me.StringField(choices=["healthy","mild","moderate","severe"])

    # Detail fields
    description    = me.StringField()
    treatment      = me.StringField()
    prevention     = me.ListField(me.StringField())
    alternatives   = me.EmbeddedDocumentListField(AlternativePrediction)

    # Metadata
    created_at     = me.DateTimeField(default=datetime.datetime.utcnow)
    client_ip      = me.StringField()
    demo_mode      = me.BooleanField(default=False)

    meta = {
        "collection":  "prediction_records",
        "ordering":    ["-created_at"],
        "indexes":     ["plant", "severity", "created_at"],
    }

    def to_dict(self):
        return {
            "id":             str(self.pk),
            "image_url":      self.image_url,
            "plant":          self.plant,
            "disease":        self.disease,
            "class_name":     self.class_name,
            "confidence":     self.confidence,
            "severity":       self.severity,
            "description":    self.description,
            "treatment":      self.treatment,
            "prevention":     self.prevention,
            "alternatives":   [{"name": a.name, "confidence": a.confidence}
                                for a in self.alternatives],
            "created_at":     self.created_at.isoformat(),
            "demo_mode":      self.demo_mode,
        }


class DiseaseStats(me.Document):
    """
    Aggregated stats per disease — updated on each prediction.
    Collection: disease_stats
    """
    class_name   = me.StringField(required=True, unique=True)
    plant        = me.StringField(required=True)
    disease      = me.StringField(required=True)
    total_count  = me.IntField(default=0)
    avg_confidence = me.FloatField(default=0.0)

    meta = {"collection": "disease_stats"}

    @classmethod
    def increment(cls, class_name: str, plant: str, disease: str, confidence: float):
        doc = cls.objects(class_name=class_name).first()
        if doc:
            total = doc.total_count + 1
            doc.avg_confidence = (doc.avg_confidence * doc.total_count + confidence) / total
            doc.total_count    = total
            doc.save()
        else:
            cls(class_name=class_name, plant=plant, disease=disease,
                total_count=1, avg_confidence=confidence).save()
