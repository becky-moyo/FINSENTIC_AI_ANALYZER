import pdfplumber
from docx import Document
import io
import logging

logger = logging.getLogger(__name__)

def extract_text_from_file(file):
    #Extract text from documents
    filename = file.filename.lower()
    content = ""

    try:
        file.seek(0)
        
        if filename.endswith('.pdf'):
            content = _extract_from_pdf(file)
        elif filename.endswith('.docx'):
            content = _extract_from_docx(file)
        else:
            raise ValueError("Unsupported file format. Please upload .pdf or .docx files.")
        
        extracted_text = content.strip()
        logger.info(f"✅ Successfully extracted {len(extracted_text)} characters from {filename}")
        return extracted_text

    except Exception as e:
        logger.error(f"❌ Text extraction failed for {filename}: {str(e)}")
        raise e

def _extract_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def _extract_from_docx(file):
    doc = Document(file)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text
