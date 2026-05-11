import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, make_scorer
import joblib
import os

class ReadabilityTrainer:
    # Training a Gradient Boost model to predict readability score using text features
    def train(self, dataset_path): 
        print("Loading dataset...")
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found at {dataset_path}")

        # Loading the created CSV into a pandas DataFrame
        df = pd.read_csv(dataset_path)
        df['flesch_reading_ease']

        print(f"Dataset loaded: {df.shape}")
        print(f"Score distribution:\n{df['flesch_reading_ease'].describe()}")

        feature_columns = [
            'ttr', 'sttr', 'avg_word_length',
            'sentence_count', 'avg_sentence_length', 'avg_tree_depth',
            'coherence_score', 'coherence_min', 'coherence_max',
            'avg_syllables_per_word'
        ]
        feature_columns = [col for col in feature_columns if col in df.columns]
        X = df[feature_columns].fillna(0).replace([float('inf'), float('-inf')], 0) # X = feature matrix
        y = df['flesch_reading_ease'] # y = target vector

        pipeline = Pipeline([
            ('scaler', StandardScaler()), # Standardize features to mean=0, std=1.
            ('gb', GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42)) #Number of tree = 200
        ])

        # Setting up 5-fold cross validation and randomize the data
        cv = KFold(n_splits=5, shuffle=True, random_state=42)

        # Evaluate the model using R^2 score and Mean Absolute Error through cross validation
        # R^2:Show how well the model explains variance. 1 = perfect, 0 = no better than mean
        # MAE: average absolute error between prediction and true score
        r2_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='r2')
        mae_scores = cross_val_score(pipeline, X, y, cv=cv, scoring=make_scorer(mean_absolute_error))

        print("\n GradientBoosting 5-Fold CV Results ")
        print(f"R^2 Mean: {r2_scores.mean():.3f}, Standard deviation: {r2_scores.std():.3f}")
        print(f"MAE Mean: {mae_scores.mean():.2f}, Standard deviation: {mae_scores.std():.2f}")

        # fit the model using pipleine
        pipeline.fit(X, y)

        # Save both the model and features
        os.makedirs("models", exist_ok=True)
        joblib.dump({"model": pipeline, "features": feature_columns}, "models/gradientboost_model.pkl")
        print(f"\nModel + features saved at: models/gradientboost_model.pkl")

# To run the file directly, execute this code
if __name__ == "__main__":
    trainer = ReadabilityTrainer()
    trainer.train("Extracted_Features.csv")