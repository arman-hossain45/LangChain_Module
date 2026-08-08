#in local modelrun to check similarity and details 

from sentence_transformers import SentenceTransformer,util

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
s1= 'I love machine learning'
s2='Python is my fav language'

#one different
s3='I enjoy eating pizza'

emb1=model.encode(s1)
emb2=model.encode(s2)
emb3=model.encode(s3)

print(emb1)

# cosine simillarity check
print(util.cos_sim(emb1,emb2))#check the two sentence embedding is that related this sentence or not
print(util.cos_sim(emb1,emb3))
