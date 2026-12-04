"""Translate MinerU output to bounded, user-visible progress signals."""

from datetime import datetime, timezone
from pathlib import Path
import re


TAIL_BYTES = 32 * 1024
STAGES = (
    (re.compile(r"Processing pages:"), "processing_pages"),
    (re.compile(r"Layout Predict:"), "recognizing_layout"),
    (re.compile(r"Table[-\w ]*Predict:"), "recognizing_tables"),
    (re.compile(r"OCR[-\w ]*Predict:"), "recognizing_text"),
    (re.compile(r"M[FRD][ -].*Predict:|Formula.*Predict:", re.I), "recognizing_formulas"),
    (re.compile(r"Downloading:|^\S+\.(?:pt|pth|onnx|safetensors|bin):"), "downloading_models"),
    (re.compile(r"Batch \d+/\d+:|batch_image_analyze:|model init cost|DocAnalysis"), "preparing_models"),
    (re.compile(r"local output dir is"), "writing_output"),
)
PERCENT = re.compile(r":\s*(\d{1,3})%\|")
PAGES = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)\s*\[")
BATCH = re.compile(r"\bBatch\s+(\d+)/(\d+):")


def elapsed_seconds(value: datetime | None, now: datetime) -> int | None:
    if value is None:
        return None
    return max(0, int((now - value.replace(tzinfo=value.tzinfo or timezone.utc)).total_seconds()))


def read_mineru_progress(path: Path, now: datetime) -> dict:
    try:
        with path.open("rb") as stream:
            end = stream.seek(0, 2)
            stream.seek(max(0, end - TAIL_BYTES))
            content = stream.read(TAIL_BYTES).decode("utf-8", errors="replace")
        last_output = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) if content else None
    except OSError:
        content, last_output = "", None

    result = {"step": "starting_mineru", "last_output_seconds": elapsed_seconds(last_output, now)}
    batches = list(BATCH.finditer(content))
    if batches:
        result["batch"], result["batch_total"] = map(int, batches[-1].groups())
    for line in reversed(content.splitlines()):
        for pattern, stage in STAGES:
            if pattern.search(line):
                result["step"] = stage
                percent = PERCENT.search(line)
                if percent:
                    result["step_percent"] = min(100, int(percent[1]))
                pages = PAGES.search(line)
                if pages and stage == "processing_pages":
                    result["pages_processed"], result["pages_total"] = map(int, pages.groups())
                return result
    return result
