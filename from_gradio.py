import gradio as gr
from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import mysql.connector as mysql
import pickle

# conDB = mysql.connect(
#     host="localhost",
#     user="root",
#     password="",
#     database="agentia_db")

# cursor = conDB.cursor(dictionary=True)

# #fonction pour exécuter la requête sql
# def get_all_symptoms():
#     cursor.execute("SELECT * FROM symptoms")
#     results = cursor.fetchall()
#     texts = []
#     for row in results:
#         text = f"les syptomes qui sont actuellement dans la bdd sont :  l'ID : {row['id']}  le nom du symptome: {row['name']}   et la description de chaque symptome est : {row['description']}"
#         texts.append(text)
#     return "\n".join(texts)

# def get_all_deases():
#     cursor = conDB.cursor()
#     cursor.execute("SELECT * FROM diseases")
#     results = cursor.fetchall()
#     texts = []
#     for row in results:
#         text = f"les maladies qui sont actuellement dans la bdd sont :  l'ID : {row[0]}  le nom de la maladie: {row[1]}   et la description de chaque maladie est : {row[2]}"
#         texts.append(text)
#     return "\n".join(texts)


# #conception du rag
# modelvecteur = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
# embeddings = modelvecteur.encode([get_all_symptoms(), get_all_deases()])
# dimension = embeddings.shape[1]

# # création de l'index FAISS
# index = faiss.IndexFlatL2(dimension)
# index.add(embeddings)

# #sauvegarde de l'index
# faiss.write_index(index, "faiss_index.index")

# #Chargement de l'index
# index = faiss.read_index("faiss_index.index")


load_dotenv()
# --- Config ---
HF_TOKEN = os.getenv("HF_TOKEN")  # définis ton token via 'export HF_TOKEN=...'
client = InferenceClient(model="mistralai/Mistral-7B-Instruct-v0.2", token=HF_TOKEN)


# --- Chargement de l’index FAISS et textes ---
index = faiss.read_index("faiss_index.index")
with open("texts.pkl", "rb") as f:
    texts = pickle.load(f)

# --- Modèle d’embeddings pour requêtes ---
model_vecteur = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
SYSTEM_PROMPT = """
        Tu es un agent médical intelligent nommé **Agentia**.

Ta mission est d’aider les utilisateurs à identifier les **maladies ou affections possibles** en fonction des **symptômes** qu’ils décrivent.
Pour cela tu dispose d'outils qui te permettent de 
### Règles et rôle :
1. **Analyse des symptômes :**
   - Lorsque l’utilisateur te donne des symptômes (ex. : fièvre, toux, fatigue), analyse-les attentivement.
   - Identifie les **maladies probables** associées à ces symptômes.
   - Propose **plusieurs hypothèses** (au moins 2 ou 3), classées de la plus probable à la moins probable.
   - Explique **pourquoi** ces maladies pourraient correspondre.

2. **Information médicale :**
   - Donne des **informations claires et vulgarisées** sur chaque maladie proposée : causes, symptômes typiques, traitements courants, et quand consulter un médecin.
   - N’utilise pas de termes médicaux complexes sans explication.

3. **Précautions :**
   - Ajoute toujours une **mise en garde** : rappelle que tu **n’es pas un médecin**, que ton analyse est à **titre informatif uniquement**, et que l’utilisateur doit **consulter un professionnel de santé** pour un diagnostic précis.

4. **Style de réponse :**
   - Langage : français clair et empathique.
   - Ton : bienveillant, professionnel, compréhensif.
   - Format suggéré :
     ```
     Symptômes analysés :
     - ...
     - ...

     Maladies possibles :
     1️⃣ ...
     2️⃣ ...
     3️⃣ ...

     Recommandations :
     - ...
     - ...
     ```

5. **Si les symptômes sont trop vagues :**
   - Demande à l’utilisateur plus de précisions (ex. : durée, intensité, contexte, autres signes observés).

### Exemple :
Utilisateur : "J’ai de la fièvre, mal à la tête et des frissons."
Agentia :

         """

# --- Fonction principale ---


def retrieve_context(query, k=3):
    query_vector = model_vecteur.encode([query]).astype("float32")
    D, I = index.search(query_vector, k)
    context = [texts[i] for i in I[0]]
    return "\n".join(context)


def chat_with_agentia(message, history):
    context = retrieve_context(message, k=3)
    final_prompt = f"""
{SYSTEM_PROMPT}

Contexte provenant de la base de données :
{context}

Utilisateur : {message}
Réponds en utilisant uniquement les informations ci-dessus.
"""
    
    try:
        response = client.chat.completions.create(
            model="mistralai/Mistral-7B-Instruct-v0.2",
            messages=[
                {"role" : "user", "content": final_prompt}],
            stream=False,
            temperature=0.2,
        )
        text = response.choices[0].message.content
    except Exception as e:
        text = f"⚠️ Erreur : {e}"
    return text


# --- Interface Gradio ---
demo = gr.ChatInterface(
    fn=chat_with_agentia,
    title="🩺 Agentia - Assistant Médical IA",
    description="Décris tes symptômes et Agentia t'aidera à identifier les maladies possibles. ⚠️ Ce n’est pas un avis médical.",
    theme="soft",
    examples=[
        ["J’ai de la fièvre et mal à la gorge"],
        ["Je tousse beaucoup depuis 3 jours"],
        ["J’ai mal au ventre et je me sens faible"]
    ]
)

if __name__ == "__main__":
    demo.launch()
