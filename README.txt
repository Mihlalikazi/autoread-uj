# AutoRead-UJ Readability System

## Overview

The **AutoRead-UJ Readability System** is an AI-powered academic readability analysis platform developed using **Natural Language Processing (NLP)** and **Machine Learning**. The system allows users to upload academic PDF documents and automatically evaluates their readability and comprehensibility.

The platform combines:
- NLP preprocessing
- Linguistic feature extraction
- Traditional readability formulas
- Machine learning prediction

to generate a readability score between **0 and 100**.

The project is designed to assist:
- Students
- Lecturers
- Researchers
- Curriculum developers
- Educational institutions

in evaluating whether academic content is suitable for different educational levels.

---

# Features

## PDF Readability Analysis
- Upload academic PDF documents
- Automatic text extraction and cleaning
- Readability prediction using Machine Learning
- Traditional readability evaluation

## NLP-Based Feature Extraction
The system extracts:
- Lexical features
- Syntactic features
- Semantic coherence features
- Readability metrics

## Interactive Dashboard
Built with Streamlit and Plotly:
- Readability gauge chart
- Feature visualizations
- Text statistics
- Recommendations

## Machine Learning Prediction
Uses:
- Gradient Boosting Regressor
- StandardScaler Pipeline
- Cross Validation

---

# Technologies Used

## Programming Language
- Python 3.10+

## Libraries and Frameworks

### NLP
- spaCy
- textstat

### Machine Learning
- scikit-learn
- joblib

### Data Processing
- pandas
- numpy

### Visualization
- streamlit
- plotly

### PDF Processing
- PyMuPDF
- pdfplumber

---

# Project Structure

```bash
AutoRead-UJ/
│
├── app.py
│
├── gui/
│   └── dashboard.py
│
├── src/
│   ├── preprocess.py
│   ├── feature_extractor.py
│   └── readability_metrics.py
│   
│   
│
├── models/
│   ├── gradientboost_model.pkl
|   ├── predictor.py
|   └── ReadabilityTrainer.py
│
├── corpus/
│   ├── Notes/
│   ├── Tests/
│   └── Textbook/
│
├── Extracted_Features.csv
├── requirements.txt
└── README.md
```

---

# Installation Guide

## Step 1: Clone the Repository

```bash
git clone https://github.com/Mihlalikazi/autoread-uj.git
cd autoread-uj
```

---

## Step 2: Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / MacOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 4: Download spaCy Language Model

```bash
python -m spacy download en_core_web_sm
```

---

# Required Dependencies

Example `requirements.txt`

```txt
streamlit
plotly
pandas
numpy
scikit-learn
joblib
spacy
textstat
PyMuPDF
pdfplumber
```

---

# Running the Application

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

The application will open in your browser:

```text
http://localhost:8501
```

---

# Dataset Preparation

Place all academic PDF documents inside the `corpus/` directory using category-based folders.

Your folder structure should look like this:

```bash
corpus/
├── Notes/
│   ├── note1.pdf
│   ├── note2.pdf
│   └── ...
│
├── Tests/
│   ├── test1.pdf
│   ├── test2.pdf
│   └── ...
│
├── Textbook/
│   ├── textbook1.pdf
│   ├── textbook2.pdf
│   └── ...
```

## Corpus Descriptions

| Folder   | Description                               |
|----------|-------------------------------------------|
| Notes    | Lecture notes and study materials         |
| Tests    | Test papers, quizzes, and assessments     |
| Textbook | Academic textbooks and reference material |

The system automatically:
1. Traverses each folder
2. Reads all PDF files
3. Extracts text
4. Computes linguistic features
5. Generates the training dataset

---

# Feature Extraction Pipeline

Run the feature extraction pipeline:

```bash
python src/feature_extractor.py
```

The system will:
- Scan all PDF files inside `corpus/`
- Process each category folder
- Extract NLP and readability features
- Save the dataset as:

```text
Extracted_Features.csv
```

Example console output:

```text
Processed: note1.pdf
Processed: test1.pdf
Processed: textbook1.pdf

Features saved to Extracted_Features.csv
```

---

# Training the Machine Learning Model

Run:

```bash
python models/train_gradientboost.py
```

The model will:
1. Load extracted features
2. Train Gradient Boosting Regressor
3. Perform 5-Fold Cross Validation
4. Save the trained model

Saved model:

```models/gradientboost_model.pkl
```

---

# Machine Learning Pipeline

The model pipeline consists of:

```python
Pipeline([
    ('scaler', StandardScaler()),
    ('gb', GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        random_state=42
    ))
])
```

---

# Cross Validation

The model uses:
- 5-Fold K-Fold Cross Validation

Evaluation metrics:
- R^2 Score
- Mean Absolute Error (MAE)

---

# Readability Interpretation

| Score Range | Difficulty Level |
|-------------|------------------|
| 70 – 100    | Easy             |
| 40 – 69     | Moderate         |
| 0 – 39      | Difficult        |

---

# Extracted Features

## Lexical Features

### Type-Token Ratio (TTR)
Measures vocabulary diversity.

### Standardized TTR (STTR)
Measures vocabulary diversity using fixed-size windows.

### Average Word Length
Average number of characters per word.

---

## Syntactic Features

### Sentence Count
Total number of sentences.

### Average Sentence Length
Average number of words per sentence.

### Dependency Tree Depth
Measures syntactic complexity.

---

## Semantic Features

### Coherence Score
Measures semantic overlap between consecutive sentences.

### Coherence Minimum / Maximum
Measures minimum and maximum sentence overlap.

---

## Traditional Readability Features

### Flesch Reading Ease
Measures readability on a scale from 0–100.

### Flesch-Kincaid Grade
Estimated educational grade level.

### Gunning Fog Index
Measures writing complexity.

### Dale-Chall Score
Measures vocabulary difficulty.

---

# Dashboard Features

## Readability Gauge

Displays:
- Overall readability score
- Difficulty classification

Color indicators:
- Red = Difficult
- Yellow = Moderate
- Green = Easy

---

## Feature Visualization

Interactive Plotly charts display:
- Top extracted linguistic features

---

## Text Statistics

Displays:
- Word count
- Sentence count
- Average sentence length

---

## Recommendations

Provides suggestions such as:
- Simplify technical vocabulary
- Add explanations
- Improve clarity

---

# Example Workflow

## Step 1
Upload an academic PDF.

## Step 2
System extracts text from the PDF.

## Step 3
Text is cleaned and processed using spaCy.

## Step 4
Linguistic and readability features are extracted.

## Step 5
The machine learning model predicts readability.

## Step 6
Dashboard visualizes the results.

---

# Error Handling

The system handles:
- Missing files
- Corrupted PDFs
- Empty extracted text
- Missing trained models
- Invalid datasets

If the trained ML model is unavailable:
- The system automatically falls back to traditional Flesch Reading Ease scoring.

---

# Example Dashboard Output

The dashboard displays:
- Readability score
- Linguistic feature charts
- Traditional readability metrics
- Text statistics
- Recommendations

---

# Future Improvements

Potential future enhancements include:

## Deep Learning Models
- Transformer-based readability prediction

## OCR Support
- Support for scanned/image-based PDFs

## Multilingual Support
- Readability analysis for multiple languages

## Export Reports
- PDF and Excel report generation

## Real-Time Feedback
- Sentence-level readability suggestions

## User Authentication
- Personalized dashboards

---

# Research Applications

The system can be applied in:
- Educational Technology
- Curriculum Design
- Academic Research
- E-learning Platforms
- NLP Research
- Automated Readability Assessment

---

# Authors

Developed by Mihlalikazi Mtwa as part of an academic research project in:
- Natural Language Processing
- Machine Learning
- Educational Technology

---

# Acknowledgements

Libraries and tools used:
- spaCy
- Streamlit
- Plotly
- scikit-learn
- textstat
- PyMuPDF
- pdfplumber

---

# Contact

For questions, contributions, or collaboration:

GitHub: https://github.com/Mihlalikazi/autoread-uj