from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient, models

COLLECTION_NAME = "youtube_playlist_hybrid"

dense_model = SentenceTransformer("BAAI/bge-m3", device="cpu")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")