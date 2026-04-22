import joblib
import pandas as pd
import numpy as np

from src.preprocess import generate_embeddings
from src.similarity import search_similar

# ---------------- LOAD MODELS ---------------- #
try:
    priority_model = joblib.load('models/priority_model.pkl')
    eta_model = joblib.load('models/eta_model.pkl')
    priority_encoder = joblib.load('models/priority_encoder.pkl')
except Exception as e:
    raise Exception(f"❌ Error loading models: {str(e)}")

# ---------------- LOAD OFFICERS ---------------- #
try:
    officers_df = pd.read_csv('data/officers.csv')
except Exception as e:
    raise Exception(f"❌ Error loading officers data: {str(e)}")


# ---------------- OFFICER ROUTING ---------------- #
def route_officer(complaint_text, category):
    """
    Simple routing based on category match.
    Can be upgraded later using embeddings similarity.
    """
    try:
        filtered = officers_df[
            officers_df['department'].str.lower() == category.lower()
        ]

        if len(filtered) > 0:
            # Choose most experienced officer
            best_officer = filtered.sort_values(
                by="experience_years", ascending=False
            ).iloc[0]

            return best_officer['officer_id']

        # fallback if no category match
        return officers_df.iloc[0]['officer_id']

    except Exception:
        return "O001"  # safe fallback


# ---------------- MAIN PREDICTION ---------------- #
def predict(complaint_text, category):
    """
    Full inference pipeline:
    - Embedding generation
    - Priority prediction
    - ETA prediction
    - Officer routing
    - Similarity search
    """

    if not complaint_text or not isinstance(complaint_text, str):
        raise ValueError("Invalid complaint text")

    try:
        # Generate embedding
        embedding = generate_embeddings([complaint_text])

        # Convert to numpy (safe for sklearn)
        embedding = np.array(embedding)

        # -------- PRIORITY -------- #
        pred_priority = priority_model.predict(embedding)
        priority = priority_encoder.inverse_transform(pred_priority)[0]

        # -------- ETA -------- #
        eta = float(eta_model.predict(embedding)[0])

        # -------- OFFICER -------- #
        officer = route_officer(complaint_text, category)

        # -------- SIMILARITY -------- #
        similar_df = search_similar(embedding)

        similar_cases = similar_df['text'].tolist()

        return {
            "priority": priority,
            "eta_days": round(eta, 2),
            "officer": officer,
            "similar_cases": similar_cases
        }

    except Exception as e:
        raise Exception(f"❌ Prediction failed: {str(e)}")