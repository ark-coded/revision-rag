from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient, models

COLLECTION_NAME = "youtube_playlist_hybrid"

dense_model = SentenceTransformer("BAAI/bge-m3", device="cpu")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

# "BAAI/bge-reranker-v2-m3" for Hinglish & "cross-encoder/ms-marco-MiniLM-L-6-v2" - fast english
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")
qdrant = QdrantClient(path="./qdrant_db")