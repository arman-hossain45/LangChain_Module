from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
embedding= HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents= [
    'I love programming in python and its my favorite language ',
    'Mahine learning is my core research topic and I feel really interest on it',
    'Python is awesome for data science and machine learning',
    'I enjoy hyking in summer and also I love mountaint and sea'

]

query= 'I like python'

doc_vector = embedding.embed_documents(documents)
query_vector = embedding.embed_query(query)
scores = cosine_similarity([query_vector],doc_vector)# query vector ar sathe documents vector ar similarity deklam
print(scores)