from langchain_huggingface import  HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity


embedding = HuggingFaceEmbeddings(
    model_name="D:/GenAI/local-llm/models/all-MiniLM-L6-v2",
    model_kwargs={
        "device" : "cuda"
    }
)

documents = [
    "Albert Einstein was a theoretical physicist who developed the theory of relativity, fundamentally changing our understanding of space, time, gravity, and the universe, and received the Nobel Prize in Physics in 1921.",
    "Albert Einstein was also known for extraordinary curiosity, imagination, and contributions to quantum mechanics, while the famous equation E equals mc squared demonstrated the relationship between mass and energy.",
    "Leonardo da Vinci was an Italian polymath who excelled in painting, engineering, anatomy, architecture, and scientific investigation, becoming one of the most influential figures of the Renaissance period.",
    "Leonardo da Vinci's famous artworks, including the Mona Lisa and The Last Supper, demonstrate extraordinary artistic abilities, while personal notebooks contain innovative ideas about machines, human anatomy, and flying devices.",
    "Marie Curie was a pioneering physicist and chemist who conducted groundbreaking research on radioactivity and became the first woman to receive a Nobel Prize in scientific history.",
    "Marie Curie received Nobel Prizes in both Physics and Chemistry, becoming the first person to win Nobel Prizes in two different scientific fields and inspiring generations of researchers.",
    "Nelson Mandela was a South African anti-apartheid revolutionary and political leader who spent twenty-seven years in prison before becoming the country's first Black president in 1994.",
    "Nelson Mandela dedicated a significant part of life to fighting racial discrimination, promoting equality, encouraging reconciliation, and establishing a democratic society after decades of institutionalized racial segregation.",
    "A. P. J. Abdul Kalam was an Indian aerospace scientist who played an important role in India's missile development programs and later served as the eleventh President of India.",
    "A. P. J. Abdul Kalam popularly known as the Missile Man of India and inspired millions of students through dedication to education, scientific development, innovation, and national progress."
]

query = "Who was Leonardo da Vinci?"

# === 01 === embed all documents and store
doc_embeds = embedding.embed_documents(documents)

# === 02 === embed query and store
query_embed = embedding.embed_query(query)

# === 03 === Find Similarity by cosin
# print(cosine_similarity([query_embed],doc_embeds))
scores = cosine_similarity([query_embed],doc_embeds)[0] # as it gives us 2D array

# Let's give each similarity a index
# print(list(enumerate(scores))) # Give a list of touple [(index,similarity_score),(),()] 

# === 04 === Let's sort it according to score not index

index , score = sorted(list(enumerate(scores)),key=lambda x : x[1])[-1] # -1 as it give us asceding order we need greater similarity score

print(query)
print(documents[index])
print(score)