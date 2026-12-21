import os
import numpy

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# connection to ll model
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

def get_embedding(text):
    response = client.embeddings.create(
        model=os.getenv("EMDEB_MODEL"),
        input=text,
    )
    return response.data[0].embedding

def cosine_similarity(A, B):
    dot_prod = numpy.dot(A, B)
    norm_a = numpy.linalg.norm(A)
    norm_b = numpy.linalg.norm(B)
    return dot_prod / (norm_a * norm_b)

text1 = "Python"
text2 = "Snake"
text3 = "Apple"

embedding1 = get_embedding(text1)
embedding2 = get_embedding(text2)
embedding3 = get_embedding(text3)

similarity12 = cosine_similarity(embedding1,embedding2)
similarity11 = cosine_similarity(embedding1,embedding1)
similarity13 = cosine_similarity(embedding1,embedding3)
similarity23 = cosine_similarity(embedding2,embedding3)

print(f"{similarity11:.2f}")
print(f"{similarity12:.2f}")
print(f"{similarity13:.2f}")
print(f"{similarity23:.2f}")