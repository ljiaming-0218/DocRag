"""MinerU 2.7.6 pipeline adapter and conservative block cleanup."""

import asyncio
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess

from config import MINERU_EXECUTABLE, MINERU_TIMEOUT_SECONDS


PARSER_VERSION = "mineru-2.7.6-pipeline"
CLEANING_VERSION = "1"
BLOCK_TYPES = ("heading", "paragraph", "table", "figure", "formula", "other")


def _lines(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [line for line in value if isinstance(line, str) and line]
    return []


def normalize_blocks(items: list[dict]) -> list[dict]:
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError("Invalid MinerU content list")
    blocks = []
    margin_groups = defaultdict(list)
    for index, item in enumerate(items):
        kind = item.get("type")
        page = item.get("page_idx")
        if type(page) is not int or page < 0:
            raise ValueError("Invalid MinerU page index")
        block_id = f"block-{index + 1}"
        bbox = item.get("bbox")
        if not (
            isinstance(bbox, list) and len(bbox) == 4
            and all(type(coordinate) in (int, float) and 0 <= coordinate <= 1000
                    for coordinate in bbox)
            and bbox[0] < bbox[2] and bbox[1] < bbox[3]
        ):
            bbox = None

        heading_level = item.get("text_level")
        is_heading = kind == "text" and type(heading_level) is int and heading_level > 0
        block_type = {
            "text": "heading" if is_heading else "paragraph",
            "table": "table",
            "image": "figure",
            "equation": "formula",
        }.get(kind, "other")
        text_parts = _lines(item.get("text"))
        for field in ("table_caption", "table_footnote", "image_caption", "image_footnote"):
            text_parts.extend(_lines(item.get(field)))
        original_text = "\n".join(text_parts).strip()
        text = original_text
        if block_type in ("paragraph", "heading"):
            # Keep explicit paragraph boundaries and leave hyphenation for review.
            text = re.sub(r"(?<=[A-Za-z0-9])\n(?=[A-Za-z0-9])", " ", text)
            text = re.sub(r"[ \t]+", " ", text)

        flags = []
        if text != original_text:
            flags.append("cleaned_whitespace")
        if block_type in ("table", "figure", "formula", "other"):
            flags.append("check_layout")
        if "\ufffd" in text:
            flags.append("check_text")
        block = {
            "block_id": block_id,
            "block_type": block_type,
            "text": text,
            "table_html": item.get("table_body") if isinstance(item.get("table_body"), str) else "",
            "heading_level": min(heading_level, 6) if is_heading else None,
            "excluded": False,
            "flags": flags,
            "source_anchors": [{"source_block_id": block_id, "page": page + 1, "bbox": bbox}],
        }
        blocks.append(block)
        if kind in ("discarded", "header", "footer", "page_number"):
            flags.append("check_margin")
        if kind == "discarded":
            block["excluded"] = True
        if block_type in ("paragraph", "other") and bbox and text and len(text) <= 120:
            margin = "top" if bbox[3] <= 80 else "bottom" if bbox[1] >= 920 else None
            if margin:
                margin_groups[(margin, text)].append(block)

    for group in margin_groups.values():
        if len({block["source_anchors"][0]["page"] for block in group}) >= 3:
            for block in group:
                block["excluded"] = True
                block["flags"].append("repeated_margin")
    if not blocks:
        raise ValueError("MinerU returned no reviewable content")
    return blocks


async def parse_pdf(source: Path, output: Path) -> list[dict]:
    # Keep diagnostics with the private parsing artifacts.
    with (output / "mineru.log").open("wb") as log:
        process = await asyncio.create_subprocess_exec(
            MINERU_EXECUTABLE, "-p", str(source.resolve()), "-o", str(output.resolve()),
            "-b", "pipeline", stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            exit_code = await asyncio.wait_for(process.wait(), timeout=MINERU_TIMEOUT_SECONDS)
        except (asyncio.CancelledError, TimeoutError):
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()
            raise
    if exit_code != 0:
        raise ValueError(f"MinerU failed with exit code {exit_code}")

    def read_output() -> list[dict]:
        matches = list(output.rglob(f"{source.stem}_content_list.json"))
        if len(matches) != 1:
            raise ValueError("Expected one MinerU content_list.json file")
        return json.loads(matches[0].read_text(encoding="utf-8"))

    return await asyncio.to_thread(read_output)
