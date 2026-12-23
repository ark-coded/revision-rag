from json import load
import os
import gradio as gr
from dotenv import load_dotenv
from groq import Groq
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient, models

load_dotenv()

COLLECTION_NAME = "youtube_playlist_hybrid"
 # as of 2026 dec, all models are working, so if you face model related issues, please check the model names and update them accordingly.
DENSE_MODEL_NAME = "BAAI/bge-m3"
SPARSE_MODEL_NAME = "Qdrant/bm25"
RERANK_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
LLM_MODEL_NAME = "openai/gpt-oss-120b"

# "BAAI/bge-reranker-v2-m3" for Hinglish & "cross-encoder/ms-marco-MiniLM-L-6-v2" - fast english
dense_model = SentenceTransformer(DENSE_MODEL_NAME, device="cpu") #keeping the gpu free for reranker
sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
reranker = CrossEncoder(RERANK_MODEL_NAME, device="cuda")

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
qdrant = QdrantClient(path="./qdrant_db")

def format_ts(seconds: int) -> str:
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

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

def ask_playlist(question: str, top_k: int = 5):
    if not question or not question.strip():
        return "Please enter a question.", ""

    top_hits = hybrid_search_and_rerank(question.strip(), prefetch_k=max(25, top_k * 5), top_k=int(top_k))
    if not top_hits:
        return "No matching segments found in the playlist.", ""
    context_blocks = []
    sources_md = ["### Matching Video Timestamps"]

    for rank, (hit, rerank_score) in enumerate(top_hits, 1):
        p = hit.payload
        ts_str = format_ts(p["start"])
        context_blocks.append(
            f"[{rank}] Video: {p['title']} | Timestamp: {ts_str} | URL: {p['youtube_url']}\n"
            f"Transcript: {p['text']}"
        )
        sources_md.append(
            f"{rank}. **[{p['title']} — {ts_str}]({p['youtube_url']})** (rerank: {float(rerank_score):.2f})"
        )
    system_prompt = (
        "You are a helpful DSA and lecture revision assistant. Answer the user's question strictly using "
        "the provided YouTube transcript excerpts. Always cite the exact video title and timestamp. "
        "If the topic is not covered in the excerpts, clearly state that it is not covered in the playlist."
    )
    user_prompt = (
        f"Question: {question.strip()}\n\n"
        f"Transcript Excerpts:\n" + "\n\n".join(context_blocks)
    )

    chat = groq_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    answer = chat.choices[0].message.content
    top = top_hits[0][0].payload
    embed_html = f"""
    <div style="margin-top: 12px;">
        <p><strong>Top Match:</strong> {top['title']} (starts at {format_ts(top['start'])})</p>
        <iframe width="100%" height="400"
        src="https://www.youtube.com/embed/{top['video_id']}?start={int(top['start'])}"
        frameborder="0"
        allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
        allowfullscreen>
        </iframe>
    </div>
    """
    return f"{answer}\n\n---\n" + "\n".join(sources_md), embed_html
with gr.Blocks(title="YouTube Playlist Hybrid RAG") as demo:
    gr.Markdown("# YouTube Playlist Revision RAG (Hybrid + Re-ranked)")
    query_box = gr.Textbox(
        label="Ask a question (English or Hinglish)",
        placeholder="e.g : What is RAG ?, qdrant db usage, what are guardrails in LLMs ?, etc.",
    )
    top_k_slider = gr.Slider(
        minimum=1,
        maximum=10,
        value=5,
        step=1,
        label="Number of Sources (Top K)",
    )
    ask_btn = gr.Button("Search & Answer", variant="primary")
    answer_out = gr.Markdown()
    video_out = gr.HTML()

    ask_btn.click(fn=ask_playlist, inputs=[query_box, top_k_slider], outputs=[answer_out, video_out])
    query_box.submit(fn=ask_playlist, inputs=[query_box, top_k_slider], outputs=[answer_out, video_out])


if __name__ == "__main__":
    demo.launch()