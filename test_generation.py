
from app.generation.ollama_generator import generate_answer


context = """
Source : CV-Marouan-Magento-drupal.pdf
"""

question = " ce qui Marouan Ben mansour ?."

answer = generate_answer(question, context)

print("\n========== BMMAI RESPONSE ==========\n")
print(answer)
