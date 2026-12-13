import json
from pathlib import Path

CHUNK_SECONDS = 75.0
chunks = []

for t_file in sorted(Path("transcripts").glob("*.json")):
    raw = t_file.read_text(encoding="utf-8").strip()
    if not raw:
        continue
    data = json.loads(raw)
    segments = data.get("segments", [])
    i = 0
    while i < len(segments):
        win_start = segments[i]["start"]
        win_end = segments[i]["end"]
        buf = [segments[i]["text"]]
        j = i + 1
        while j < len(segments) and (segments[j]["end"] - win_start) <= CHUNK_SECONDS:
            buf.append(segments[j]["text"])
            win_end = segments[j]["end"]
            j += 1

        start_sec = int(win_start)
        chunks.append({
            "video_id": data["video_id"],
            "title": data["title"],
            "start": start_sec,
            "end": int(win_end),
            "youtube_url": f"https://youtu.be/{data['video_id']}?t={start_sec}",
            "text": " ".join(buf),
        })
        i = max(i + 1, j - 1) if j < len(segments) else j

Path("chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {len(chunks)} chunks to chunks.json")