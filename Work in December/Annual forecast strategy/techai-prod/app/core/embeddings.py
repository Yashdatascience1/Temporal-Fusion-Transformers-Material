import os
from app.core.azure_clients import client
from azure.search.documents.models import VectorizedQuery
from dotenv import load_dotenv
load_dotenv()

AZURE_OPENAI_EMB_MODEL_NAME = os.environ.get('AZURE_OPENAI_EMB_MODEL_NAME')

def compute_text_embedding(q: str):
    dimensions_args = {"dimensions": 3072}
    embedding = client.embeddings.create(
        model=AZURE_OPENAI_EMB_MODEL_NAME,
        input=q,
        **dimensions_args,
    )
    query_vector = embedding.data[0].embedding
    return [VectorizedQuery(vector=query_vector, k_nearest_neighbors=50, fields="vector")]
