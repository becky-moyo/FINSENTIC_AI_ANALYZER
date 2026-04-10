from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    comment = db.Column(db.Text, nullable=False)
    likes = db.Column(db.Integer, default=0)
    dislikes = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class ChatHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    message = db.Column(db.Text, nullable=False)
    response = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    sentiment_score = db.Column(db.Float)
    sentiment_label = db.Column(db.String(20))
    analyzed_at = db.Column(db.DateTime)
    intent_detected = db.Column(db.String(100), nullable=True) 

class SentimentResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    source_type = db.Column(db.String(20), nullable=False) 
    source_id = db.Column(db.Integer, nullable=False) 
    sentiment_score = db.Column(db.Float, nullable=False)
    sentiment_label = db.Column(db.String(20), nullable=False)
    category = db.Column(db.String(50))
    platform = db.Column(db.String(20))
    analyzed_at = db.Column(db.DateTime, default=datetime.utcnow)

class Recommendation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    category = db.Column(db.String(50), nullable=False)
    sentiment_label = db.Column(db.String(20), nullable=False)
    recommendation_text = db.Column(db.Text, nullable=False)
    action_plan = db.Column(db.Text)
    priority = db.Column(db.String(20), default='medium') 
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)