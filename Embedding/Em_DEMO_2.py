
# embedding create with batch size in details using gemini api
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

embeddings=GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
vectors=embeddings.embed_documents(
    [
        "Today is monday",
        "Today is sunday",
        "Today is april fool days"
    ]
)
len(vectors),len(vectors[0])