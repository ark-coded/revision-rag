from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient, models

COLLECTION_NAME = "youtube_playlist_hybrid"

dense_model = SentenceTransformer("BAAI/bge-m3", device="cpu")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

# "BAAI/bge-reranker-v2-m3" for Hinglish & "cross-encoder/ms-marco-MiniLM-L-6-v2" - fast english
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")
qdrant = QdrantClient(path="./qdrant_db")

def hybrid_search_and_rerank(question: str, prefetch_k: int = 25, top_k: int = 5):
    # encode both dense and sparse
    q_dense = dense_model.encode([question], normalize_embeddings=True)[0].tolist()
    q_sparse_raw = next(sparse_model.query_embed(question))
    q_sparse = models.SparseVector(
        indices=q_sparse_raw.indices.tolist(),
        values=q_sparse_raw.values.tolist(),
    )

    # qdrant prefetch + reciprocal rank fusion (rrf)

    fused = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=q_dense, using="dense", limit=prefetch_k),
            models.Prefetch(query=q_sparse, using="sparse", limit=prefetch_k),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=prefetch_k,
    ).points
    if not fused:
        return []
    # reranking for fused candidates
    pairs = [[question, f"Video: {hit.payload['title']}\n{hit.payload['text']}"] for hit in fused]
    rerank_scores = reranker.predict(pairs)

    reranked = sorted(
        zip(fused, rerank_scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )
    return reranked[:top_k]