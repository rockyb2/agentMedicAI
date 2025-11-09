import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import mysql.connector as mysql

conDB = mysql.connect(
    host="localhost",
    user="root",
    password="",
    database="agentia_medical")

cursor = conDB.cursor(dictionary=True)
# --- Récupération des données ---
def get_symptoms_texts():
    cursor.execute("SELECT * FROM symptoms")
    results = cursor.fetchall()
    return [f"ID: {row['id']}, Nom: {row['name']}, Description: {row['description']}" for row in results]

def get_diseases_texts():
    cursor.execute("SELECT * FROM diseases")
    results = cursor.fetchall()
    return [f"ID: {row['id']}, Nom: {row['name']}, ShortName: {row['short_name']} ,Description: {row['description']}, cause typique: {row['typical_cause']} , contagieuse: {row['contagious']} " for row in results]

# --- Préparer les textes pour l’index ---
texts = get_symptoms_texts() + get_diseases_texts()

# --- Encodage ---
model_vecteur = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
embeddings = model_vecteur.encode(texts, convert_to_numpy=True).astype("float32")

# --- Création de l’index FAISS ---
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# --- Sauvegarde ---
faiss.write_index(index, "faiss_index.index")

# --- Sauvegarde des textes alignés avec les vecteurs ---
import pickle
with open("texts.pkl", "wb") as f:
    pickle.dump(texts, f)

print("✅ Index FAISS créé et sauvegardé avec succès !")
