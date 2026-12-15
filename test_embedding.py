
from app.retrieval.embedding import generate_embedding

text = "Drupal 11 custom event subscriber"

vector = generate_embedding(text)

print("Embedding generated successfully!")
print("Dimensions:", len(vector))
print("First 5 values:", vector[:5])
