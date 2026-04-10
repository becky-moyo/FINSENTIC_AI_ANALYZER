# FinSentic: Banking Sentiment Intelligence

FinSentic is a high-performance, enterprise-grade sentiment analysis pipeline tailored for the financial and banking sector. It leverages a hybrid confidence engine combining a robust NLP transformer model with domain-specific lexicons to rapidly ingest and evaluate customer feedback, financial reports, and news artifacts.

## Architecture & Tech Stack

- **Frontend**: HTML5, Vanilla CSS, Bootstrap 5.3 (Glassmorphism & Deep Space aesthetic), Chart.js
- **Backend Core**: Python 3.9+, Flask, SQLAlchemy (SQLite)
- **AI Inference Engine**: `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` (CPU-optimized PyTorch execution)
- **Document Processing**: `pdfplumber`, `python-docx`
- **Lexicon Override**: Custom-built Domain Specific Evaluator designed natively to counteract news-bias applied to direct customer support contexts.

## Key Features

1. **Intelligent File Deep Dive**: Upload PDFs or DOCX reports. The engine automatically segments the text and provides rapid granular scoring across the entire asset.
2. **Hybrid Confidence System**: Merges DistilRoBERTa inference with hard-coded linguistic heuristics to accurately capture extreme sarcasm and proprietary financial terms (e.g., 'overdraft fees').
3. **Enterprise Telemetry Hub**: Admin-restricted monitoring interface displaying real-time AI confidence metrics, recent verdict history, and volume tracking with Day-over-Day variance.
4. **Interactive Social Hub**: A decoupled feedback hub supporting real-time AJAX voting interfaces without requiring user account management configurations.

## Visual Tour

### Intelligence Dashboard
> *Global real-time sentiment monitoring across all analyzed assets.*  
![Intelligence Hub Screenshot](static/assets/intelligence%20hub.png)

### AI Document Analyzer
> *Real-time deep processing of textual input, financial PDFs, and DOCX files.*  
![Text Analyzer Screenshot](static/assets/text_postive_ai_analyzer.png)
<br>
![Document Deep Dive Screenshot](static/assets/doc_deep_dive.png)

### Feedback Hub
> *User engagement and sentiment ingestion pipeline.*  
![Feedback Hub Screenshot](static/assets/feedback_hub.png)

## Local Development Setup

To run FinSentic locally without causing container conflicts:

1. Clone the repository and navigate into the directory.
2. Create and activate a Virtual Environment.
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the Application:
   ```bash
   python app.py
   ```
5. Access the Local Server:
   Navigate to `http://127.0.0.1:5000` in your web browser.

---
*Built defensively. Analyzed effectively.*
