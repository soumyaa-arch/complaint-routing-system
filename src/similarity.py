import faiss
import numpy as np
import pandas as pd
from src.preprocess import preprocess_complaints

df = pd.read_csv('data/complaint_history.csv')
embeddings = preprocess_complaints(df)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))

def search_similar(query_embedding, k=3):
    D, I = index.search(query_embedding, k)
    return df.iloc[I[0]]