# BMMAI
BMMAI est mon projet personnel de recherche et développement autour des assistants IA privés et des architectures RAG.
Je développe une architecture associant modèles de langage locaux, recherche sémantique et bases de connaissances documentaires.

# Le projet concerné est bmm-ai-rag, avec :
- ChromaDB : collection bmm_ai_knowledge.
- Embedding : bge-m3.
- LLM : BMMAI:latest via Ollama.
- Génération : app/generation/ollama_generator.py.
- Recherche RAG : app/retrieval/rag_service.py.
  
# Lancer les quatre tests:
 - cd E:\AI\bmm-ai-rag
 - python test_embedding.py
 - python test_chroma.py
 - python test_pdf.py
 - python test_generation.py
# Structure de BMMAI
bmm-ai-rag/
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   └── rag.py
│   │
│   ├── database/
│   │   └── chroma.py
│   │
│   ├── retrieval/
│   │   ├── embedding.py
│   │   └── rag_service.py
│   │
│   ├── generation/
│   │   └── ollama_generator.py
│   │
│   └── ingestion/
│
├── documents/
├── chroma_db/
├── .env
└── requirements.txt
   
# Website:
https://www.marouan-ben-mansour.com/solutions-intelligence-artificielle/
