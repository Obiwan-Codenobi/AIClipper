import json
import subprocess
from pathlib import Path
from typing import List
from pydantic import BaseModel, Field
from google import genai
import yt_dlp


# 1. Schema enforcing 1-2 minute (60-120s) viral clips
class ClipCandidate(BaseModel):
    title: str = Field(description="Punchy short title")
    start_time: float = Field(description="Start time in seconds (clean sentence start)")
    end_time: float = Field(description="End time in seconds (60-120s after start_time)")
    hook_sentence: str = Field(description="Opening line that grabs attention in 3 seconds")
    virality_score: int = Field(description="Score from 1 to 100")
    reason: str = Field(description="Why this standalone moment performs well")


class ClipPlan(BaseModel):
    clips: List[ClipCandidate]


# 2. Download video + pull optional "Most Replayed" heatmap
def fetch_youtube(url: str, out_dir: Path) -> tuple[Path, list]:
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "outtmpl": str(out_dir / "source.%(ext)s"),
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        heatmap = info.get("heatmap") or []  # [{start_time, end_time, value}, ...]
        # Keep only the top replayed peaks to feed the LLM as extra signal
        top_peaks = sorted(heatmap, key=lambda h: h.get("value", 0), reverse=True)[:10]
        return Path(out_dir / "source.mp4"), top_peaks


# 3. Find 1-2 minute highlights using Gemini Interactions API structured output
def find_viral_clips(transcript_text: str, heatmap_peaks: list, num_clips: int = 5) -> ClipPlan:
    client = genai.Client()  # Reads GEMINI_API_KEY
    prompt = f"""
You are a short-form video editor. From the timestamped transcript below,
select the {num_clips} most engaging, standalone viral moments.

Rules:
- Each clip MUST be between 60 and 120 seconds long (1-2 minutes).
- Start on a strong hook (complete sentence, no awkward mid-word starts).
- End cleanly on a payoff, punchline, or complete thought.
- Prioritize segments overlapping these YouTube "Most Replayed" peaks if present:
{json.dumps(heatmap_peaks, indent=2)}

Transcript:
{transcript_text}
"""
    interaction = client.interactions.create(
        model="gemini-4-hydrogen",
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": ClipPlan.model_json_schema(),
        },
    )
    return ClipPlan.model_validate_json(interaction.output_text)


# 4. Cut & crop to 1080x1920 (9:16), optionally burning .ass captions
def render_short(src: Path, out_file: Path, start: float, end: float, ass_path: Path | None = None):
    vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    if ass_path:
        # On Windows, escape drive-letter colons and backslashes before passing to FFmpeg
        vf += f",ass='{ass_path.as_posix()}'"

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.2f}",
        "-to", f"{end:.2f}",
        "-i", str(src),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        str(out_file),
    ]
    subprocess.run(cmd, check=True)