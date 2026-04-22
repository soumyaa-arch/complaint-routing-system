from sentence_transformers import SentenceTransformer
import pandas as pd

# Load model (offline after first download)
model = SentenceTransformer('all-MiniLM-L6-v2')

def load_data(path):
    return pd.read_csv(path)

def generate_embeddings(text_list):
    return model.encode(text_list)

def preprocess_complaints(df):
    embeddings = generate_embeddings(df['text'].tolist())
    return embeddings