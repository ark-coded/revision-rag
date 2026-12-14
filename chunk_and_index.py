import json
import uuid
from pathlib import Path
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

COLLECTION_NAME = "youtube_playlist_hybrid"
EMBED_MODEL_NAME = "BAAI/bge-m3"

chunks = json.loads(Path("chunks.json").read_text(encoding="utf-8"))
texts = [f"Video: {c['title']}\n{c['text']}" for c in chunks]

# for semantic
dense_model = SentenceTransformer(EMBED_MODEL_NAME, device="cuda")
dense_vectors = dense_model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)

# for keywords
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
sparse_vectors = list(sparse_model.embed(texts, batch_size=64))

# semantic + keyword vectors
points = [
    models.PointStruct(
        id=str(uuid.uuid4()),
        vector={
            "dense": d_vec.tolist(),
            "sparse": models.SparseVector(
                indices=s_vec.indices.tolist(),
                values=s_vec.values.tolist(),
            ),
        },
        payload=chunk,
    )
    for chunk, d_vec, s_vec in zip(chunks, dense_vectors, sparse_vectors)
]

client = QdrantClient(path="./qdrant_db")
try:
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=dense_vectors.shape[1],
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        },
    )

    for idx in range(0, len(points), 256):
        client.upsert(collection_name=COLLECTION_NAME, points=points[idx:idx + 256], wait=True)

    print("Hybrid indexing complete")
finally:
    client.close()