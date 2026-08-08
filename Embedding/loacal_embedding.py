
# locally model use by useing hugging face in details

from langchain_huggingface import HuggingFaceEmbeddings
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
documents= [
    'I love machine learning',
    'I love AI',
    'I love deep learning'
]

vector = embedding.embed_documents(documents)
print(len(vector))