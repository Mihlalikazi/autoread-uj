import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import os
import numpy as np
import joblib
from src.preprocess import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.readability_metrics import TraditionalReadability

class Predictor:
    # Create a constructor to initialize a new Predictor object
    # Load the trained ML model into a pickle file with feature order
    def __init__(self, model_path="models/saved_model.pkl"):
        # Check if the pickle file exist in the disk
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"File not found at {model_path}")
        # Load the model file from the disk
        data = joblib.load(model_path)
        self.model = data['model'] # Stores the extracted model as th object's attribute
        self.feature_names = data['features'] # Stores the extrcated list features as the object's attributes

    # Create a function that predicts the readability score
    def predict(self, features):
        # Order features the same way as during the training to avoid incorrect results
        ordered = [features[f] for f in self.feature_names]
        X = np.array(ordered).reshape(1, -1)  # Stores feature values as a list where the the number of columns depend on the number of features
        return float(self.model.predict(X)[0])

class Dashboard:

    def difficulty_label(self, score):
        # Readability Score interpretation: 0-100 scale
        if score >= 70:
            return "Easy (Suitable for First-Year)"
        elif score >= 40:
            return "Moderate (Undergraduate Level)"
        else:
            return "Difficult (Advanced Level)"

    def recommendation(self, score):
        if score < 40: # Difficult
            return [
                "Simplify technical vocabulary",
                "Add examples and explanations"
            ]
        elif score < 70: # Moderate
            return [
                "Clarify complex sections"
            ]
        else: # Easy
            return ["Content is compatible for entry-level students"
            ]

    def gauge_chart(self, score):
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            title={'text': "Comprehensibility Score", 'font': {'size': 25}},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkblue", 'thickness': 0.3},
                'steps': [
                    {'range': [0, 40], 'color': "#ff4d4d"}, # Red = Difficult
                    {'range': [40, 70], 'color': "#ffcc00"}, # Yellow = Moderate
                    {'range': [70, 100], 'color': "#00cc44"}, # Green = Easy
                ],
                'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': score}
            }
        ))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        return fig

    def run(self):
        st.set_page_config(layout="wide", page_title="AutoRead-UJ Readability System")  # Set the browser tab title and make the layout to be full screen.
        st.title("AutoRead-UJ Readability System")
        st.markdown("###  Academic Text Analysis using NLP + Machine Learning")

        uploaded_file = st.file_uploader("Upload Learning Material (PDF)", type=["pdf"])

        if uploaded_file is None:
            st.info("Upload a PDF to start analysis")
            st.markdown("""
            **How it works:**
            1. Extract text from PDF using spaCy
            2. Compute linguistic features: TTR, sentence length, syllables, coherence
            3. Predict readability score 0-100 using trained ML model
            4. 70-100 = Easy, 40-70 = Moderate, 0-40 = Difficult
            """)
            return

        # Save uploaded file temporarily
        temp_path = "temp.pdf"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            # Do the NLP pipeline
            with st.spinner("Processing text... This may take 10-30 seconds for large PDFs"):
                pre = TextPreprocessor()
                text = pre.load_pdf(temp_path)

                if not text or len(text.strip()) < 50:
                    st.error("Could not extract enough text from PDF. Try another file or check if PDF is scanned/image-based.")
                    return

                text = pre.clean_text(text)
                doc = pre.process(text)

                feat = FeatureExtractor().extract(doc)
                trad = TraditionalReadability().compute(text)

                # Use ML model if available, otherwise display Flesch score to avoid not showing anything
                if os.path.exists("models/gradientboost_model.pkl"):
                    predictor = Predictor()
                    score = predictor.predict(feat)
                    model_source = "ML Model"
                else:
                    score = trad['flesch_reading_ease']
                    model_source = "Traditional Flesch Reading Ease"
                    st.warning("ML model not found. Showing Traditional Readability score only. Run `python src/ReadabilityTrainer.py` to train the model.")

            ################### LAYOUT ###################
            col1, col2 = st.columns([2, 1])

            # LEFT PANEL
            with col1:
                st.subheader("Readability Analysis")
                st.plotly_chart(self.gauge_chart(score), use_container_width=True)

                st.markdown(f"### **Score: {round(score, 2)} / 100**")
                st.markdown(f"### {self.difficulty_label(score)}")
                st.caption(f"Source: {model_source}")

                # Feature Chart (Show only top 10 features)
                st.subheader("Top Linguistic Features")
                feature_df = pd.DataFrame({
                    'Feature': list(feat.keys()),
                    'Value': [round(float(v), 4) for v in feat.values()]
                }).sort_values('Value', ascending=False).head(10)

                fig = px.bar(
                    feature_df,
                    x='Feature',
                    y='Value',
                    labels={'Feature': "Features", 'Value': "Values"},
                    title="Extracted Features"
                )
                fig.update_layout(xaxis_tickangle=-45, height=400)
                st.plotly_chart(fig, width='stretch')

            # RIGHT PANEL
            with col2:
                st.subheader("Text Summary")
                word_count = len([t for t in doc if t.is_alpha])
                sentence_count = len(list(doc.sents))
                avg_sent_len = word_count / sentence_count if sentence_count > 0 else 0

                st.metric("Words", f"{word_count:,}")
                st.metric("Sentences", sentence_count)
                st.metric("Avg Sentence Length", f"{avg_sent_len:.1f}")

                st.subheader("Traditional Metrics")
                for k, v in trad.items():
                    st.metric(k.replace('_', ' ').title(), round(v, 2))

                st.subheader("Recommendations")
                for rec in self.recommendation(score):
                    st.write(f"• {rec}")

            # EXPANDABLE TEXT VIEW
            with st.expander("View Extracted Text"):
                st.text_area("Extracted Text Preview", text[:5000], height=300)

        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)

if __name__ == "__main__":
    dashboard = Dashboard()
    dashboard.run()