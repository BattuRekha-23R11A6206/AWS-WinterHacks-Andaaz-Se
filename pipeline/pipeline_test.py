"""
Andaaz Se - pipeline test (run on your own laptop)

What it does, in order:
  1. Uploads a cooking video to S3
  2. Amazon Transcribe turns the speech into text with timestamps
  3. Amazon Bedrock turns the text into a recipe, finds the vague "konchem" moments,
     and lists questions to ask the cook
  4. For each vague moment, grabs the video frame at that second (ffmpeg)
  5. Bedrock looks at each frame and estimates the amount ("about 3/4 steel glass")
     - anything it can't see clearly becomes another "Ask Amma" question
  6. Saves everything to output/recipe.json and output/frames/

Usage (PowerShell):
  python pipeline_test.py amma.mp4 --bucket andaaz-se-rekha-123 --lang te-IN

Languages: te-IN Telugu, hi-IN Hindi, ta-IN Tamil, kn-IN Kannada, ml-IN Malayalam,
           mr-IN Marathi, bn-IN Bengali, gu-IN Gujarati, pa-IN Punjabi, or-IN Odia, en-IN English
Video formats Transcribe accepts: mp4, mp3, wav, flac, ogg, amr, webm, m4a
"""
import argparse
import json
import os
import re
import subprocess
import time
import uuid

import boto3

REGION = "us-east-1"
# Cheap model that understands both text and images.
# If you get an "access denied / model not available" error, open Bedrock in the
# console, try this model in the Playground once, then run again.
MODEL_ID = "us.amazon.nova-lite-v1:0"

s3 = boto3.client("s3", region_name=REGION)
transcribe = boto3.client("transcribe", region_name=REGION)
bedrock = boto3.client("bedrock-runtime", region_name=REGION)

SUPPORTED_FORMATS = {"mp4", "mp3", "wav", "flac", "ogg", "amr", "webm", "m4a"}

SYSTEM_PROMPT = (
    "You turn a home cook's spoken, casual commentary into a recipe that a first-time cook "
    "can follow. The cook measures by feel (andaaz), using words like 'konchem', 'thoda sa', "
    "'a little', 'like this', 'until it looks right'. Never invent exact quantities you cannot "
    "know from the words. When something is vague, keep the cook's original words and flag it."
)


# ---------- 1. Upload ----------
def ensure_bucket(bucket):
    try:
        s3.head_bucket(Bucket=bucket)
    except Exception:
        print(f"Creating S3 bucket {bucket} ...")
        s3.create_bucket(Bucket=bucket)  # us-east-1 needs no LocationConstraint


def upload_video(bucket, path):
    key = f"videos/{uuid.uuid4().hex[:8]}_{os.path.basename(path)}"
    print(f"Uploading {path} to s3://{bucket}/{key} ...")
    s3.upload_file(path, bucket, key)
    return key


# ---------- 2. Transcribe ----------
def transcribe_video(bucket, key, lang):
    ext = key.rsplit(".", 1)[-1].lower()
    if ext not in SUPPORTED_FORMATS:
        raise SystemExit(f"Transcribe can't read .{ext} files. Convert to mp4 first.")

    job = f"andaaz-{uuid.uuid4().hex[:10]}"
    out_key = f"transcripts/{job}.json"
    transcribe.start_transcription_job(
        TranscriptionJobName=job,
        LanguageCode=lang,
        MediaFormat=ext,
        Media={"MediaFileUri": f"s3://{bucket}/{key}"},
        OutputBucketName=bucket,
        OutputKey=out_key,
    )
    print(f"Transcription job {job} started (this takes a few minutes) ...")
    while True:
        info = transcribe.get_transcription_job(TranscriptionJobName=job)["TranscriptionJob"]
        status = info["TranscriptionJobStatus"]
        if status in ("COMPLETED", "FAILED"):
            break
        print(f"  status: {status}")
        time.sleep(15)
    if status == "FAILED":
        raise SystemExit(f"Transcription failed: {info.get('FailureReason')}")

    body = s3.get_object(Bucket=bucket, Key=out_key)["Body"].read()
    return json.loads(body)


def transcript_to_lines(transcript):
    """Group words into short lines, each with the second it starts at."""
    items = transcript["results"]["items"]
    lines, words, start, last_end = [], [], None, 0.0
    for it in items:
        word = it["alternatives"][0]["content"]
        if it["type"] == "punctuation":
            if words:
                words[-1] += word
                if word in ".?!":
                    lines.append((start, " ".join(words)))
                    words, start = [], None
            continue
        t0, t1 = float(it["start_time"]), float(it["end_time"])
        if words and (t0 - last_end > 1.2 or len(words) >= 18):
            lines.append((start, " ".join(words)))
            words, start = [], None
        if start is None:
            start = t0
        words.append(word)
        last_end = t1
    if words:
        lines.append((start, " ".join(words)))
    return lines


def fmt_time(seconds):
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


# ---------- 3. Bedrock: recipe + vague cues ----------
def ask_bedrock(content, max_tokens=4000):
    resp = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": content}],
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0.2},
    )
    return resp["output"]["message"]["content"][0]["text"]


def parse_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("Model did not return JSON:\n" + text)
    return json.loads(match.group(0))


def build_recipe(lines):
    transcript_text = "\n".join(f"[{t:.1f}s] {txt}" for t, txt in lines)
    instruction = f"""Below is the transcript of a home cook's video. Each line starts with the
second it was spoken. The speech may mix an Indian language with English.

TRANSCRIPT:
{transcript_text}

Return ONLY a JSON object with this exact shape:
{{
  "title": "dish name",
  "language_detected": "e.g. Telugu",
  "ingredients": [{{"name": "...", "amount": "... or 'unknown'", "original_words": "..."}}],
  "steps": [{{"number": 1, "instruction": "clear English instruction",
             "start_seconds": 0.0, "original_words": "..."}}],
  "vague_cues": [{{"seconds": 0.0, "original_words": "exact vague phrase",
                  "meaning": "what she is trying to say",
                  "needs_visual": true}}],
  "ask_amma": ["short, polite question for anything that cannot be known from the words"]
}}
Rules: use the timestamps from the transcript; translate instructions to simple English;
keep the cook's original words in original_words; never make up exact amounts."""
    return parse_json(ask_bedrock([{"text": instruction}]))


# ---------- 4. Frames ----------
def grab_frame(video_path, seconds, out_path):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(seconds, 0):.2f}",
         "-i", video_path, "-frames:v", "1", "-q:v", "3", out_path],
        check=True,
    )


# ---------- 5. Bedrock vision: decode the andaaz ----------
def decode_cue(frame_path, cue):
    with open(frame_path, "rb") as f:
        image_bytes = f.read()
    question = f"""This frame is from a cooking video. At this moment the cook said:
"{cue['original_words']}" (meaning: {cue['meaning']}).

Look at the image and estimate the amount or describe the visual cue a beginner should
look for. Use common Indian kitchen references (steel glass, katori, tablespoon, handful).
If the hands or vessel are not visible, or the image is too dark or blurry, say so honestly.

Return ONLY JSON:
{{"estimate": "...", "what_to_look_for": "...", "confidence": "clear" | "partial" | "unclear"}}"""
    content = [
        {"image": {"format": "jpeg", "source": {"bytes": image_bytes}}},
        {"text": question},
    ]
    return parse_json(ask_bedrock(content, max_tokens=500))


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="path to the cooking video")
    ap.add_argument("--bucket", required=True, help="S3 bucket name (globally unique, lowercase)")
    ap.add_argument("--lang", default="te-IN", help="language code, default te-IN (Telugu)")
    args = ap.parse_args()

    os.makedirs("output/frames", exist_ok=True)

    ensure_bucket(args.bucket)
    key = upload_video(args.bucket, args.video)
    transcript = transcribe_video(args.bucket, key, args.lang)
    lines = transcript_to_lines(transcript)

    with open("output/transcript.txt", "w", encoding="utf-8") as f:
        for t, txt in lines:
            f.write(f"[{fmt_time(t)}] {txt}\n")
    print(f"\nTranscript saved ({len(lines)} lines) -> output/transcript.txt")

    print("Asking Bedrock to build the recipe ...")
    recipe = build_recipe(lines)

    print(f"Decoding {len(recipe.get('vague_cues', []))} vague moments from the video ...")
    for i, cue in enumerate(recipe.get("vague_cues", [])):
        frame = f"output/frames/cue_{i + 1}_{int(cue['seconds'])}s.jpg"
        try:
            grab_frame(args.video, float(cue["seconds"]), frame)
            cue["frame"] = frame
            cue["decoded"] = decode_cue(frame, cue)
        except Exception as e:  # keep going even if one frame fails
            cue["decoded"] = {"estimate": "", "what_to_look_for": "",
                              "confidence": "unclear", "error": str(e)}
        if cue["decoded"].get("confidence") == "unclear":
            recipe.setdefault("ask_amma", []).append(
                f"At {fmt_time(cue['seconds'])} you said \"{cue['original_words']}\". "
                f"How much / how do you check it?"
            )
        print(f"  {fmt_time(cue['seconds'])}  {cue['original_words']!r} -> "
              f"{cue['decoded'].get('estimate')} [{cue['decoded'].get('confidence')}]")

    with open("output/recipe.json", "w", encoding="utf-8") as f:
        json.dump(recipe, f, ensure_ascii=False, indent=2)

    print(f"\n=== {recipe.get('title', 'Recipe')} ===")
    for step in recipe.get("steps", []):
        print(f"{step['number']}. [{fmt_time(step['start_seconds'])}] {step['instruction']}")
    print("\nAsk Amma:")
    for q in recipe.get("ask_amma", []):
        print(f"  - {q}")
    print("\nSaved -> output/recipe.json and output/frames/")


if __name__ == "__main__":
    main()
