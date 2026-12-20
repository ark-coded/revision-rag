#!/usr/bin/env python3
"""
Download a YouTube playlist and save audio files with metadata.
Usage: python download_playlist.py <PLAYLIST_URL>
"""
import json
import subprocess
import tempfile
from pathlib import Path

import yt_dlp


def download_playlist(playlist_url: str, output_dir: Path = Path("audio")):
    """Download all videos from a YouTube playlist."""
    output_dir.mkdir(exist_ok=True)

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(output_dir / "%(playlist_index)03d_%(id)s.%(ext)s"),
        "writeinfojson": True,  # Save metadata as JSON
        "quiet": False,
        "no_warnings": True,
        "playlistend": 100,  # Limit to prevent runaway downloads
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "m4a",
            "preferredquality": "192",
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([playlist_url])

    print(f"Downloaded playlist to {output_dir}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python download_playlist.py <PLAYLIST_URL>")
        print("Example: python download_playlist.py https://www.youtube.com/playlist?list=PLx0sYbCqOb8TBPRdmBhHs6IftdvKfPBcE")
        sys.exit(1)

    playlist_url = sys.argv[1]
    download_playlist(playlist_url)