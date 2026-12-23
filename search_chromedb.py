import chromadb,os

from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

KB_FOLDER= os.getenv("KB_FOLDER")
EMBED_MODEL = os.getenv("EMBED_MODEL")

if not KB_FOLDER or not EMBED_MODEL:
    raise ValueError("Set KB_FOLDER and EMBED_MODEL in your .env file.")

#Get the embedding of a text using EMBED_MODEL
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding


def load_documents(folder=KB_FOLDER):
    documents = []
    
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source": filename,
                    "text":f.read(),
                }
            )
        
    return documents

# Takes one file and create multiple chunks from it. One Section = One Chunk
def chunk_document(document):
    chunks = []

    chunk_id = 0
    for part in document["text"].split("\n\n"):
        part = part.strip()
        if part:
            chunks.append(
                {
                    "id": f"{document['source']}_c{chunk_id}",
                    "text": part,
                    "source": document["source"],
                }
            )
            chunk_id += 1
    
    return chunks

#loads the knowledge base and create chunks from each document
def create_chunks():
    documents = load_documents()
    chunks = []

    for document in documents:
        chunks.extend(chunk_document(document))

    return chunks


chunks = create_chunks()

ids = [chunk["id"] for chunk in chunks]
documents = [chunk["text"] for chunk in chunks]
embeddings = [get_embedding(doc) for doc in documents]

chroma = chromadb.PersistentClient(path="./chromadbStorage")

zorvex_collection = chroma.get_or_create_collection(
    name="zorvex_technology",
    configuration={
        "hnsw":{
            "space": "cosine",
        }
    }
)

if ids:
    zorvex_collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
    )




def search(query,top_k=2):
    query_embedding = get_embedding(query)
    results = zorvex_collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )
    final_result = []

    for rank, (full_id, doc, dist) in enumerate(
        zip(
            results["ids"][0],
            results["documents"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        source, chunk_id = full_id.rsplit("_", 1)

        # print(f"\n--- Result {rank} | {source} ({chunk_id}) | distance: {dist:.4f} ---")
        # print(doc)

        final_result.append({
            "source": source,
            "chunk_id": chunk_id,
            "text": doc,
            "size": len(doc),
        })
    return final_result
