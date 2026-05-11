import fitz  # PyMuPDF
import re
import spacy

nlp = spacy.load("en_core_web_sm")

class TextPreprocessor:

    def load_pdf(self, file_path):
        text = ""
        doc = fitz.open(file_path)
        for page in doc:
            text += page.get_text()
        return text

    def clean_text(self, text):
            # Replace newlines and tabs with spaces
            text = re.sub(r'[\n\r\t\f\v]+', ' ', text)

            # Replace multiple spaces with a single space
            text = re.sub(r' +', ' ', text)

            # 1. Normalize multiple punctuation (!!! → !)
            text = re.sub(r'[.!?]+(?=\s)', '.', text)
    
            # Insert spaces around non-alphabetic characters to prevent word merging
            text = re.sub(r'([^a-zA-Z])', r' \1 ', text)
    
            # Remove math expressions (equations, formulas)
            text = re.sub(r'[\w]*[\+\-\*/\^=<>]+[\w\+\-\*/\^=<>]*', ' ', text)
    
            # Remove dollar sign math wrappers
            text = re.sub(r'\$\$[^$]+\$\$', ' ', text)
            text = re.sub(r'\$[^$\n]+?\$', ' ', text)
    
            # Remove numbers 
            text = re.sub(r'\b\d+\b', ' ', text)
    
            # Remove interval/set notation
            text = re.sub(r'[\(\[]\s*-?\d*\s*,?\s*-?\d*\s*[\)\]]', ' ', text)
    
            # Remove absolute value notation
            text = re.sub(r'\|[^|]+\|', ' ', text)
            
            # Remove special characters
            text = re.sub(r'[^a-zA-Z\s\.\!\?\;\'\-]', ' ', text)

            # Remove words with repeated consecutive characters (vvvaaallluuu)
            text = re.sub(r'\b\w*(\w)\1{2,}\w*\b', ' ', text)
            
            # Remove single characters (variables like x, f, g, c)
            text = re.sub(r'\b[a-zA-Z]\b', ' ', text)

            # Remove repeated punctuation (,,,,, ....... :::::)
            text = re.sub(r'([^\w\s])(\s*\1)+', ' ', text)
            
            # Remove words without vowels (garbage like ggg, px, ln, sqrt)
            text = re.sub(r'\b[^aeiouAEIOU\s]+\b', ' ', text)
            
            # Clean up extra whitespace
            text = re.sub(r'\s+', ' ', text)
            return text.lower().strip()
    
    def process(self, text):
        doc = nlp(text)  # use spaCy to split text into tokens and identify sentences by assigning POS tags
        return doc