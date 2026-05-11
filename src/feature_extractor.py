import numpy as np
import pdfplumber
import csv
import re
import os
import spacy

class FeatureExtractor:

    def __init__(self):
        # Load spaCy once to avoid reloading on every call
        self.nlp = spacy.load("en_core_web_sm")
        self.nlp.max_length = 2000000  # set to 2 million characters

    @staticmethod
    def extract_text_from_pdf(file_path):
        """Extract raw text from PDF using pdfplumber"""
        text = ""
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() or ""
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
        return text

    @staticmethod
    def clean_text(text):
        """Basic text cleaning"""
        text = re.sub(r'\s+', ' ', text) # Replace multiple whitespace with single space
        text = re.sub(r'[^\w\s\.\!\?]', '', text) # Keep only words, spaces, and sentence endings
        return text.strip()

    def extract(self, doc):
        """Main extraction method - takes spaCy doc as input"""
        text = doc.text

        lexical = self.extract_lexical_features(text)
        syntactic = self.extract_syntactic_features(doc)
        semantic = self.extract_semantic_features(text)
        readability = self.extract_readability_features(text)

        # Merge all features into one dictionary
        return {**lexical, **syntactic, **semantic, **readability}

    def extract_POS_tags(self, doc):
        words = [token.text for token in doc if token.is_alpha]
        if not words:
            return {"noun_ratio": 0, "verb_ratio": 0}

        noun_count = sum(1 for token in doc if token.pos_ == "NOUN")
        verb_count = sum(1 for token in doc if token.pos_ == "VERB")

        return {
            "noun_ratio": noun_count / len(words),
            "verb_ratio": verb_count / len(words)
        }

    # Extract lexical features
    def extract_lexical_features(self, text):
        words = re.findall(r'\b\w+\b', text.lower())
        word_count = len(words)
        vocab = set(words)

        # Type-Token Ratio (TTR)
        ttr = len(vocab) / max(word_count, 1)

        # STTR (windowed TTR)
        window = 50
        sttrs = [
            len(set(words[i:i+window])) / len(words[i:i+window])
            for i in range(0, word_count, window)
            if len(words[i:i+window]) > 0
        ]
        sttr = np.mean(sttrs) if sttrs else 0

        avg_word_length = np.mean([len(w) for w in words]) if words else 0

        return {
            "ttr": ttr,
            "sttr": sttr,
            "avg_word_length": avg_word_length,
        }

    # Extract syntactic features using spaCy doc
    def extract_syntactic_features(self, doc):
        sentences = list(doc.sents)
        words = [token.text for token in doc if token.is_alpha]

        sent_count = len(sentences)
        word_count = len(words)
        avg_sentence_length = word_count / sent_count if sent_count > 0 else 0

        # Dependency depth
        depths = [self.get_dependency_depth(sent.root) for sent in sentences if sent.root]
        avg_tree_depth = np.mean(depths) if depths else 0

        return {
            "sentence_count": sent_count,
            "avg_sentence_length": avg_sentence_length,
            "avg_tree_depth": avg_tree_depth
        }

    def get_dependency_depth(self, token):
        if not list(token.children):
            return 1
        else:
            return 1 + max(self.get_dependency_depth(child) for child in token.children)

    # Extract semantic features
    def extract_semantic_features(self, text):
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) < 2:
            return {
                "coherence_score": 0.0,
                "coherence_min": 0.0,
                "coherence_max": 0.0
            }

        overlaps = []
        stopwords = {
            'the','a','an','is','are','was','were','of','in','to','and','or','but',
            'it','that','this','with','for','on','at','by','from','as','be','some',
            'any','not','if','then','else','when','while','have','has','had','do',
            'does','did','can','could','should','would'
        }

        for i in range(len(sentences) - 1):
            words_current = set(sentences[i].lower().split()) - stopwords
            words_next = set(sentences[i + 1].lower().split()) - stopwords

            if not words_current or not words_next:
                continue

            intersection = words_current & words_next
            union = words_current | words_next
            if union:
                overlap = len(intersection) / len(union)
                overlaps.append(overlap)

        if not overlaps:
            return {
                "coherence_score": 0.0,
                "coherence_min": 0.0,
                "coherence_max": 0.0
            }

        return {
            "coherence_score": round(np.mean(overlaps), 6),
            "coherence_min": round(min(overlaps), 6),
            "coherence_max": round(max(overlaps), 6),
        }

    def extract_readability_features(self, text):
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        words = re.findall(r'\b\w+\b', text.lower())

        sent_count = len(sentences)
        word_count = len(words)
        if sent_count == 0 or word_count == 0:
            return {
                "flesch_reading_ease": 50.0,
                "avg_sentence_length": 0.0,
                "avg_syllables_per_word": 0.0
            } 

        # Syllable count
        def count_syllables(word):
            word = word.lower()
            vowels = "aeiouy"
            syllables = 0
            prev_is_vowel = False
            for char in word:
                is_vowel = char in vowels
                if is_vowel and not prev_is_vowel:
                    syllables += 1
                prev_is_vowel = is_vowel
            if word.endswith('e'):
                syllables -= 1
            return max(1, syllables)

        syllable_count = sum(count_syllables(w) for w in words)
        avg_sentence_length = word_count / sent_count
        avg_syllables_per_word = syllable_count / word_count if word_count > 0 else 0

        # Flesch Reading Ease: 90-100 = very easy, 0-30 = very difficult
        flesch = 206.835 - 1.015 * avg_sentence_length - 84.6 * avg_syllables_per_word

        flesch = max(0, min(100, flesch))

        return {
            "flesch_reading_ease": flesch,
            "avg_sentence_length": avg_sentence_length,
            "avg_syllables_per_word": avg_syllables_per_word
        }

    def compute_metadata(self, text, filename, file_category):
        #Compute all features + metadata for a single text document. Returns a dict of all features and metadata.
        doc = self.nlp(text) # Process text using spaCy

        base = {
            "file_name": filename,
            "module": file_category,
            "word_count": len([t for t in doc if t.is_alpha]),
        }

        # Calling instance methods
        return {
            **base,
            **self.extract_lexical_features(text),
            **self.extract_syntactic_features(doc),
            **self.extract_semantic_features(text),
            **self.extract_readability_features(text)
        }

    def process_corpus(self, corpus_folder):
        #Process all PDF files in corpus folder and save features to a CSV file. Returns list of metadata dicts for all processed files.
        metadata = []

        for folder in os.listdir(corpus_folder):
            path = os.path.join(corpus_folder, folder)

            if os.path.isdir(path):
                for file in os.listdir(path):
                    if file.endswith(".pdf"):
                        file_path = os.path.join(path, file)

                        # Extract text
                        raw = self.extract_text_from_pdf(file_path)
                        if not raw.strip():
                            continue

                        # Clean text
                        clean = self.clean_text(raw)

                        # Compute features
                        data = self.compute_metadata(clean, file, folder)
                        metadata.append(data)
                        print(f"Processed: {file}")

        if metadata:
            output_file = "Extracted_Features.csv"
            with open(output_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=metadata[0].keys())
                writer.writeheader()
                writer.writerows(metadata)
            print(f"Features saved to {output_file}")
        else:
            print("No PDFs found or processed.")

        return metadata

############################### RUN THE PIPELINE ###############################
if __name__ == "__main__":
    corpus_folder = "corpus"
    extractor = FeatureExtractor() # Create instance
    extractor.process_corpus(corpus_folder)