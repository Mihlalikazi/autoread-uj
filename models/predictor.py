import joblib
import numpy as np

class Predictor:
    #Load scikit-learn model from disk using joblib and stores the expected feature order
    def __init__(self,feature_order):
        self.model = joblib.load("models/gradientboost_model.pkl")
        self.feature_order = feature_order # Save it during training
    
    # Take a dict of features, converts it to a 2D numpy array, and return the model’s prediction for that 1 sample.
    def predict(self, features):
        X = np.array(list(features.values())).reshape(1, -1)
        return self.model.predict(X)[0]