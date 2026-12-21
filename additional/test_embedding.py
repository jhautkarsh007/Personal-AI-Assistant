import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# connection to ll model
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

response = client.embeddings.create(
    model=os.getenv("EMDEB_MODEL"),
    input=["this a embedding model","VACATION","HOLIDAY"],
)

for i,emb in enumerate(response.data):
    print(f"Embedding {i} length: {len(emb.embedding)}")
    print(emb.embedding[:5])