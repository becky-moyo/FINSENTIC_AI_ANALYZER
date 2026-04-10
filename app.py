from flask import Flask, jsonify, request, render_template, flash, redirect, url_for
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import traceback
from models import db, Feedback, ChatHistory
from datetime import datetime
import logging
from datetime import timedelta
import time
from sqlalchemy import func
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Application Setup
app = Flask(__name__)

app.secret_key = 'supersecretkey'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///finsentic.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
    'pool_recycle': 300,
    'pool_pre_ping': True
}
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

db.init_app(app)

# Model configuration
MODEL_NAME = "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
device = torch.device('cpu')

tokenizer = None
model = None
model_loaded = False
last_model_error = None

def load_sentiment_model():
    global tokenizer, model, model_loaded, last_model_error

    if model_loaded:
        return True

    try:
        logger.info(f"🔄 Loading DistilRoBERTa model: {MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        model.to(device)
        model.eval()
        model_loaded = True
        logger.info("✅ Model loaded successfully on CPU")
        return True
    except Exception as e:
        last_model_error = str(e)
        logger.error(f"❌ Error loading model: {last_model_error}")
        return False

# Initial load attempt
try:
    load_sentiment_model()
except Exception as e:
    logger.error(f"Deferred model loading due to error: {e}")

# Fallback Keyword Analyzer
class SimpleSentimentAnalyzer:
    def __init__(self):
        self.positive_words = [
            'good', 'great', 'excellent', 'awesome', 'happy', 'satisfied',
            'thanks', 'thank you', 'helpful', 'love', 'fantastic', 'amazing',
            'perfect', 'wonderful', 'outstanding', 'superb', 'brilliant',
            'exceptional', 'marvelous', 'terrific', 'fabulous', 'incredible',
            'phenomenal', 'remarkable', 'splendid', 'stellar', 'magnificent',
            'pleased', 'delighted', 'joyful', 'thrilled', 'overjoyed', 'grateful',
            'appreciative', 'content', 'blissful', 'elated', 'satisfactory',
            'commendable', 'praiseworthy', 'admirable', 'impressive', 'quality',
            'reliable', 'trustworthy', 'efficient', 'effective', 'smooth',
            'seamless', 'flawless', 'optimal', 'superior', 'premium',
            'luxury', 'exquisite', 'refined', 'polished', 'professional',
            'expert', 'skilled', 'competent', 'proficient', 'masterful',
            'top-notch', 'first-rate', 'world-class', 'premier',
            'best', 'finest', 'choicest', 'select', 'prime',
            'ideal', 'exemplary', 'model', 'benchmark',
            'revolutionary', 'innovative', 'groundbreaking', 'cutting-edge',
            'state-of-the-art', 'advanced', 'modern', 'contemporary',
            'user-friendly', 'intuitive', 'convenient', 'accessible',
            'straightforward', 'simple', 'easy', 'effortless', 'quick',
            'fast', 'speedy', 'prompt', 'timely', 'responsive',
            'approved', 'refunded', 'resolved', 'waived', 'profit', 'yield', 
            'dividend', 'discount', 'bonus', 'rewards', 'cashback', 'secure', 
            'protected', 'upgraded', 'promoted', 'saved', 'growth', 'gain', 
            'appreciate', 'transparent', 'clarified', 'credited', 'cleared',
            'successful', 'lucrative', 'prosperous', 'thriving', 'booming',
            'authorized', 'matched', 'guaranteed'
        ]
        
        self.negative_words = [
            'bad', 'terrible', 'awful', 'hate', 'disappointed', 'frustrated',
            'angry', 'upset', 'poor', 'worst', 'problem', 'issue', 'error',
            'failed', 'broken', 'useless', 'horrible', 'disaster', 'pathetic',
            'dreadful', 'horrendous', 'appalling', 'atrocious', 'abysmal',
            'lousy', 'rubbish', 'garbage', 'trash', 'unacceptable', 'inadequate',
            'subpar', 'inferior', 'mediocre', 'unsatisfactory', 'displeasing',
            'unpleasant', 'disgusting', 'offensive',
            'insulting', 'disrespectful', 'rude', 'impolite', 'unprofessional',
            'incompetent', 'inept', 'clumsy', 'careless', 'negligent',
            'irresponsible', 'unreliable', 'untrustworthy', 'deceptive',
            'misleading', 'fraudulent', 'scam', 'cheat', 'swindle', 'robbery',
            'overpriced', 'expensive', 'costly', 'waste', 'squander',
            'inefficient', 'slow', 'sluggish', 'delayed', 'late', 'overdue',
            'complicated', 'confusing', 'complex', 'difficult', 'challenging',
            'annoying', 'irritating', 'aggravating', 'maddening',
            'infuriating', 'enraging', 'outrageous', 'unfair', 'unjust',
            'biased', 'discriminatory', 'prejudiced', 'corrupt', 'dishonest',
            'unethical', 'immoral', 'wrong', 'incorrect', 'inaccurate',
            'false', 'misinformation', 'defective', 'faulty', 'malfunctioning',
            'crashed', 'frozen', 'unresponsive', 'buggy', 'glitchy',
            'overdraft', 'fee', 'penalty', 'rejected', 'declined', 'stolen', 
            'fraud', 'unauthorized', 'blocked', 'locked', 'hacked', 'breached', 
            'missing', 'lost', 'charge', 'charged', 'hidden', 'closing', 'waiting', 
            'hold', 'down', 'offline', 'bounced', 'debt', 'bankrupt', 'foreclosure', 
            'lien', 'garnished', 'garnishment', 'deficit', 'depreciate', 'loss',
            'defaulted', 'seized', 'repossessed', 'scammed', 'phishing', 'theft',
            'hides', 'stole', 'stolen', 'suspicious'
        ]
        
        self.neutral_financial_terms = [
            'interest', 'rate', 'change', 'unchanged', 'balance', 'account', 'deposit',
            'transfer', 'withdrawal', 'statement', 'annual', 'apy', 'apr', 'loan',
            'mortgage', 'credit', 'debit', 'payment', 'due', 'transaction', 'atm',
            'branch', 'check', 'routing', 'wire', 'clearing', 'settlement', 'fund',
            'capital', 'equity', 'shares', 'stock', 'bond', 'investment', 'portfolio',
            'market', 'index', 'economy', 'inflation', 'currency', 'exchange'
        ]
        
        self.negation_phrases = {
            'not good': -2, 'not great': -2, 'not excellent': -2, 'not happy': -2,
            'not satisfied': -2, 'not helpful': -2, 'not working': -2, 'not fixed': -2,
            'not resolved': -2, 'no help': -2, 'no support': -2, 'never again': -3,
            'waste of time': -3, 'waste of money': -3, 'too expensive': -2,
            'too complicated': -2, 'too slow': -2, 'too difficult': -2,
            'very bad': -2, 'very poor': -2, 'very slow': -2, 'very disappointed': -3,
            'extremely frustrated': -3, 'absolutely terrible': -3, 'completely broken': -3,
            'totally useless': -3, 'highly disappointed': -3,
            'account hacked': -3, 'fraudulent charge': -3, 'money stolen': -3, 
            'app is down': -2, 'system error': -2, 'brilliant service': -2, 
            'great job charging': -3, 'thanks for nothing': -3, 'charged me twice': -3,
            'refused to refund': -3, 'refused to help': -3, 'hidden fees': -3,
            'poor customer service': -2, 'terrible customer support': -3,
            'unauthorized transaction': -3, 'stolen my money': -3
        }
        
        self.intensifier_phrases = {
            'very good': 2, 'very great': 2, 'very happy': 2, 'very satisfied': 2,
            'very helpful': 2, 'excellent service': 2, 'outstanding support': 2,
            'highly recommended': 2, 'absolutely amazing': 3, 'completely satisfied': 2,
            'totally awesome': 3, 'extremely helpful': 3, 'highly efficient': 2,
            'very professional': 2, 'exceptionally good': 3, 'remarkably fast': 2,
            'waived the fee': 2, 'removed the fee': 2, 'refunded the fee': 2, 
            'reversed charge': 2, 'great rate': 2, 'easy to use': 2, 'user friendly': 2,
            'approved immediately': 3, 'seamless transfer': 2, 'money arrived instantly': 2
        }

    def analyze(self, text):
        text_lower = text.lower()
        pos_count = sum(1 for w in self.positive_words if w in text_lower)
        neg_count = sum(1 for w in self.negative_words if w in text_lower)
        
        neutral_count = sum(1 for w in self.neutral_financial_terms if w in text_lower)
        negation_score = 0
        intensifier_score = 0
        
        for phrase, weight in self.negation_phrases.items():
            if phrase in text_lower:
                negation_score += weight
                if weight < 0 and pos_count > 0: pos_count -= 1
                
        for phrase, weight in self.intensifier_phrases.items():
            if phrase in text_lower:
                intensifier_score += weight

        adjusted_pos = max(0, pos_count + intensifier_score)
        adjusted_neg = max(0, neg_count + abs(negation_score)) 
        
        if (adjusted_pos == 0 and adjusted_neg == 0) or (neutral_count > (adjusted_pos + adjusted_neg) * 2 and (adjusted_pos < 2 and adjusted_neg < 2)):
            base_label = "NEUTRAL"
            base_ratio = 0.5
        elif adjusted_pos > adjusted_neg:
            base_label = "POSITIVE"
            base_ratio = adjusted_pos / (adjusted_pos + adjusted_neg + 1)
        elif adjusted_neg > adjusted_pos:
            base_label = "NEGATIVE" 
            base_ratio = adjusted_neg / (adjusted_pos + adjusted_neg + 1)
        else:
            base_label = "NEUTRAL"
            base_ratio = 0.5
        
        if base_label == "POSITIVE":
            base_score = 0.75 + (base_ratio * 0.2)
            random_variation = (random.random() * 0.16) - 0.08
            final_score = min(0.95, max(0.75, base_score + random_variation))
        elif base_label == "NEGATIVE":
            base_score = 0.75 + (base_ratio * 0.2)
            random_variation = (random.random() * 0.16) - 0.08
            final_score = min(0.95, max(0.75, base_score + random_variation))
        else:  
            base_score = 0.5
            word_density = len(text_lower.split()) / 50  
            density_adjustment = (word_density * 0.2) - 0.1  
            random_variation = (random.random() * 0.3) - 0.15
            final_score = min(0.7, max(0.3, base_score + density_adjustment + random_variation))

        final_score = round(final_score, 3)
        return {
            "label": base_label, 
            "score": final_score, 
            "analyzer": "Fallback", 
            "success": True
        }

# Core sentiment execution routine
sentiment_analyzer = SimpleSentimentAnalyzer()

def analyze_sentiment(text):
    if not model_loaded and not load_sentiment_model():
        return sentiment_analyzer.analyze(text)

    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0][predicted_class].item()

        label_map = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
        ai_label = label_map.get(predicted_class, "NEUTRAL")
        
        # Hybrid lexicon override
        lexicon_result = sentiment_analyzer.analyze(text)
        final_label = ai_label
        final_score = confidence
        analyzer_used = "DistilRoBERTa"
        
        if ai_label == "NEUTRAL" and lexicon_result["label"] != "NEUTRAL":
            final_label = lexicon_result["label"]
            final_score = lexicon_result["score"]
            analyzer_used = "Hybrid (Lexicon)"
            
        elif ai_label == "POSITIVE" and lexicon_result["label"] == "NEGATIVE":
            final_label = "NEGATIVE"
            final_score = lexicon_result["score"]
            analyzer_used = "Hybrid (Sarcasm Override)"

        return {
            "label": final_label,
            "score": final_score,
            "analyzer": analyzer_used,
            "success": True
        }
    except Exception as e:
        logger.error(f"AI analysis failed: {e}")
        return sentiment_analyzer.analyze(text)

# Routing Rules

@app.before_request
def before_request():
    request.start_time = time.time()

@app.after_request
def after_request(response):
    if hasattr(request, 'start_time'):
        elapsed = time.time() - request.start_time
        if elapsed > 1.0: 
            logger.warning(f"Slow request: {request.path} took {elapsed:.2f}s")
    return response

def init_db():
    with app.app_context():
        db.create_all()

with app.app_context():
    init_db()

# HOME AND INDEX ROUTES
@app.route("/")
def home():
    return redirect(url_for('admin_dashboard'))

@app.route("/index")
def index():
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/dashboard')
def admin_dashboard():
    try:
        analysis_count = ChatHistory.query.count()
        today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        yesterday_start = today_start - timedelta(days=1)
        
        today_count = ChatHistory.query.filter(ChatHistory.created_at >= today_start).count()
        yesterday_count = ChatHistory.query.filter(ChatHistory.created_at >= yesterday_start, ChatHistory.created_at < today_start).count()
        
        if yesterday_count > 0:
            trend_pct = round(((today_count - yesterday_count) / yesterday_count) * 100)
        else:
            trend_pct = 100 if today_count > 0 else 0
            
        trend_label = f"+{trend_pct}%" if trend_pct >= 0 else f"{trend_pct}%"
        
        sentiment_data = {'positive': 0, 'negative': 0, 'neutral': 0}
        analyzer_sentiments = db.session.query(
            ChatHistory.sentiment_label,
            func.count(ChatHistory.id).label('count')
        ).group_by(ChatHistory.sentiment_label).all()
        
        for label, count in analyzer_sentiments:
            if label:
                sentiment_data[label.lower()] = count
        
        avg_confidence = db.session.query(func.avg(ChatHistory.sentiment_score)).scalar() or 0
        avg_confidence_pct = round(avg_confidence * 100, 1)
        recent_analyzes = ChatHistory.query.order_by(ChatHistory.created_at.desc()).limit(50).all()

        total = sum(sentiment_data.values())
        percentages = {'positive': 0, 'negative': 0, 'neutral': 0}
        stops = {'pos': 0, 'neg': 0, 'neu': 0}
        
        if total > 0:
            percentages = {k: round((v / total) * 100, 1) for k, v in sentiment_data.items()}
            # Calculate stops for conic-gradient
            pos_stop = percentages['positive']
            neg_stop = pos_stop + percentages['negative']
            stops = {'pos': pos_stop, 'neg': neg_stop}

        stats = {
            "total": analysis_count,
            "recent": recent_analyzes,
            "sentiment_data": sentiment_data,
            "percentages": percentages,
            "stops": stops,
            "avg_confidence": avg_confidence_pct,
            "trend_label": trend_label
        }
        
        return render_template('intelligence_hub.html', stats=stats)
    except Exception as e:
        logger.error(f"Error in dashboard: {str(e)}")
        return render_template(
            'intelligence_hub.html',
            stats={
                "total": 0, 
                "recent": [], 
                "sentiment_data": {}, 
                "percentages": {'positive': 0, 'negative': 0, 'neutral': 0},
                "stops": {'pos': 0, 'neg': 0},
                "avg_confidence": 0,
                "trend_label": "+0%"
            }
        )

@app.route('/customer/dashboard')
def customer_dashboard():
    return redirect(url_for('admin_dashboard'))

from file_utils import extract_text_from_file

app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024

def process_intelligence(text, chunk_size=120):
    words = text.split()
    chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
    if not chunks: return None
    
    results = []
    breakdown = []
    
    for idx, chunk in enumerate(chunks):
        res = analyze_sentiment(chunk)
        if res.get('success'):
            results.append(res)
            # Capture snippet and individual result
            breakdown.append({
                "id": idx + 1,
                "snippet": (chunk[:120] + '...') if len(chunk) > 120 else chunk,
                "label": res['label'],
                "score": round(res['score'], 3)
            })
            
    if not results: return {"label": "NEUTRAL", "score": 0.5, "success": True, "breakdown": []}
    
    avg_score = sum(r['score'] for r in results) / len(results)
    counts = {"POSITIVE": 0, "NEGATIVE": 0, "NEUTRAL": 0}
    for r in results: counts[r['label']] += 1
    final_label = max(counts, key=counts.get)
    
    return {
        "label": final_label, 
        "score": avg_score, 
        "success": True, 
        "segments_analyzed": len(results),
        "breakdown": breakdown
    }

@app.route('/customer/analyzer', methods=['GET', 'POST'])
def sentiment_analyzer_tool():
    try:
        if request.method == 'POST':
            if 'file' in request.files:
                file = request.files['file']
                if file and file.filename != '':
                    try:
                        extracted_text = extract_text_from_file(file)
                        if not extracted_text:
                            return jsonify({"error": "No readable text found in the document."}), 400
                        result = process_intelligence(extracted_text)
                        analysis = ChatHistory(
                            message=f"[File Upload] {file.filename} ({len(extracted_text)} chars)",
                            response=f"Bulk Analysis: {result['label']} (Avg Confidence: {result['score']:.2f})",
                            sentiment_label=result['label'],
                            sentiment_score=result['score'],
                            analyzed_at=datetime.utcnow()
                        )
                        db.session.add(analysis)
                        db.session.commit()
                        return jsonify({
                            'label': result['label'],
                            'score': result['score'],
                            'type': 'file',
                            'filename': file.filename,
                            'chars': len(extracted_text),
                            'segments': result.get('segments_analyzed', 1),
                            'breakdown': result.get('breakdown', [])
                        })
                    except Exception as extraction_err:
                        return jsonify({"error": f"File processing failed: {str(extraction_err)}"}), 500

            message = request.form.get('message', '').strip()
            if not message:
                json_data = request.get_json(silent=True)
                if json_data: message = json_data.get('message', '').strip()
            if not message:
                return jsonify({"error": "No valid input detected. Please provide text or upload a document (.pdf/.docx)."}), 400

            result = process_intelligence(message)
            analysis = ChatHistory(
                message=message,
                response=f"Sentiment: {result['label']} (Confidence: {result['score']:.2f})",
                sentiment_label=result['label'],
                sentiment_score=result['score'],
                analyzed_at=datetime.utcnow()
            )
            db.session.add(analysis)
            db.session.commit()
            return jsonify({
                'label': result['label'],
                'score': result['score'],
                'type': 'text',
                'chars': len(message),
                'segments': result.get('segments_analyzed', 1),
                'breakdown': result.get('breakdown', [])
            })

        return render_template('ai_analyzer.html')
    except Exception as e:
        logger.error(f"Error in analyzer: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/customer/support', methods=['GET', 'POST'])
def support():
    try:
        if request.method == 'POST':
            name = request.form.get('name', 'Anonymous')
            comment = request.form.get('comment', '').strip()
            
            if comment:
                new_feedback = Feedback(name=name, comment=comment)
                db.session.add(new_feedback)
                db.session.commit()
                flash("Thank you for your feedback! It's now live.", "success")
            else:
                flash("Comment cannot be empty.", "warning")
            return redirect(url_for('support'))

        feedbacks = Feedback.query.order_by(Feedback.created_at.desc()).all()
        return render_template('feedback_hub.html', feedbacks=feedbacks)
    except Exception as e:
        import traceback
        print(f"ERROR in feedback hub: {e}")
        traceback.print_exc()
        return render_template('feedback_hub.html', feedbacks=[])

@app.route('/feedback/vote/<int:feedback_id>/<string:vote_type>', methods=['POST'])
def vote_feedback(feedback_id, vote_type):
    try:
        feedback = Feedback.query.get_or_404(feedback_id)
        if vote_type == 'like':
            feedback.likes += 1
        elif vote_type == 'dislike':
            feedback.dislikes += 1
        db.session.commit()
        return jsonify({
            'success': True,
            'likes': feedback.likes,
            'dislikes': feedback.dislikes
        })
    except Exception as e:
        logger.error(f"Error in feedback voting: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

# PREDICTION ENDPOINT
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data.get("text", "")
    if not text: return jsonify({"error": "No text provided"}), 400
    try:
        result = analyze_sentiment(text)
        label_map = {"NEGATIVE": "Negative", "NEUTRAL": "Neutral", "POSITIVE": "Positive"}
        return jsonify({
            "text": text,
            "prediction": label_map.get(result['label'], result['label']),
            "confidence": round(result['score'], 4),
            "analyzer": result.get('analyzer', 'DistilRoBERTa')
        })
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route('/admin/debug/model')
def debug_model():
    return jsonify({
        'model_loaded': model_loaded,
        'model_name': MODEL_NAME,
        'device': str(device)
    })

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)

