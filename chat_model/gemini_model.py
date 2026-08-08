from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    google_api_key=os.getenv("GEMINI_API_KEY")  # অথবা GOOGLE_API_KEY
)

res = model.invoke("What's the capital of Bangladesh?")

print(res.content)