from bisect import bisect_left
from functools import lru_cache
from html.parser import HTMLParser
from math import hypot
import re
from statistics import median
from uuid import NAMESPACE_URL, uuid5


BGE_M3_TOKENIZER_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
PARENT_TOKENS = 1000
CHILD_TOKENS = 300
CHILD_OVERLAP = 40
CHUNK_VERSION = "parent_child:v1"
SEMANTIC_VERSION = "semantic_child:v1"
SEMANTIC_UNIT_TOKENS = 72
SEMANTIC_MIN_TOKENS = 100
SEMANTIC_MAX_SIMILARITY = 0.78
SEMANTIC_MIN_DROP = 0.06
BOUNDARY = re.compile(r"\n+|[。！？；.!?;](?:\s+|(?=[^\x00-\x7f])|$)")


@lru_cache(maxsize=1)
def load_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    filename = hf_hub_download(
        "BAAI/bge-m3", "tokenizer.json", revision=BGE_M3_TOKENIZER_REVISION,
    )
    tokenizer = Tokenizer.from_file(filename)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


class TableRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("th", "td") and self.row is not None:
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self.row is not None and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if any(self.row):
                self.rows.append(" | ".join(self.row))
            self.row = self.cell = None


def token_windows(text, tokenizer, limit, overlap=0):
    """Yield character ranges with a token limit and preferred sentence boundaries."""
    starts = [start for start, _ in tokenizer.encode(text, add_special_tokens=False).offsets]
    boundaries = [match.end() for match in BOUNDARY.finditer(text)]
    token = 0
    while token < len(starts):
        left = starts[token] if token else 0
        capped = token + limit
        right = starts[capped] if capped < len(starts) else len(text)
        if right <= left:
            right = left + 1
        if right < len(text):
            boundary = bisect_left(boundaries, right + 1) - 1
            if boundary >= 0 and boundaries[boundary] > left + (right - left) * 0.75:
                right = boundaries[boundary]
        # A substring can tokenize differently from the corresponding portion
        # of the complete text, particularly at a Unicode or word boundary.
        while len(tokenizer.encode(text[left:right], add_special_tokens=False).ids) > limit:
            right -= 1
        if text[left:right].strip():
            yield left, right
        if right == len(text):
            break
        next_token = bisect_left(starts, right)
        token = max(token + 1, next_token - min(overlap, max(0, next_token - token - 1)))


def merge_anchors(groups):
    unique = {}
    for group in groups:
        for anchor in group:
            key = (anchor["source_block_id"], anchor["page"], tuple(anchor.get("bbox") or ()))
            unique.setdefault(key, anchor)
    return list(unique.values())


def build_parent_chunks(blocks, generation_id, tokenizer):
    parents, sections, pending = [], [], []

    def flush(*, table=False):
        if not pending:
            return
        parents_parts = []
        end = 0
        spans = []
        for text, anchors in pending:
            spans.append((end, end + len(text), anchors))
            parents_parts.append(text)
            end += len(text) + 1
        parent_text = "\n".join(parents_parts)
        sequence = len(parents)
        parent_id = uuid5(NAMESPACE_URL, f"docrag:{generation_id}:parent:{sequence}").hex
        parents.append(({
            "_id": parent_id, "text": parent_text, "position": sequence,
            "section_path": [title for _, title in sections],
            "source_anchors": merge_anchors(group for _, _, group in spans),
        }, spans, table))
        pending.clear()

    def append_piece(text, anchors, *, table=False):
        if not text.strip():
            return
        for start, end in token_windows(text, tokenizer, PARENT_TOKENS):
            part = text[start:end].strip()
            candidate = "\n".join([*(piece for piece, _ in pending), part])
            if pending and len(tokenizer.encode(candidate, add_special_tokens=False).ids) > PARENT_TOKENS:
                flush(table=table)
            pending.append((part, anchors))

    for block in blocks:
        if block["excluded"]:
            continue
        text = block["text"].strip()
        anchors = block["source_anchors"]
        kind = block["block_type"]
        if kind == "heading" and text:
            flush()
            level = block["heading_level"] or 1
            sections[:] = [(depth, title) for depth, title in sections if depth < level]
            sections.append((level, text[:240]))
        if kind != "table":
            append_piece(text, anchors)
            continue
        flush()
        table = TableRows()
        table.feed(block["table_html"])
        table.close()
        append_piece(text, anchors, table=True)
        if table.rows:
            # MinerU tables may use only td elements. Carry the first row
            # alongside each following row so narrow matches retain context.
            header, *data = table.rows
            append_piece(header, anchors, table=True)
            for row in data:
                append_piece(f"{header}\n{row}", anchors, table=True)
        flush(table=True)
    flush()
    return parents


def semantic_sample_ranges(parents, tokenizer):
    return {
        parent["_id"]: list(token_windows(parent["text"], tokenizer, SEMANTIC_UNIT_TOKENS))
        for parent, _, table in parents
        if not table and len(tokenizer.encode(parent["text"], add_special_tokens=False).ids) > CHILD_TOKENS
    }


def semantic_breaks(text, tokenizer, ranges, vectors):
    if len(vectors) != len(ranges):
        raise ValueError("Semantic vectors do not match text windows")
    if len(vectors) < 2:
        return []
    normalized = []
    for vector in vectors:
        norm = hypot(*vector)
        normalized.append([value / norm for value in vector])
    similarities = [
        sum(a * b for a, b in zip(left, right))
        for left, right in zip(normalized, normalized[1:])
    ]
    threshold = min(SEMANTIC_MAX_SIMILARITY, median(similarities) - SEMANTIC_MIN_DROP)
    breaks = []
    start = 0
    for index, similarity in enumerate(similarities, start=1):
        offset = ranges[index][0]
        if similarity <= threshold and all(
            len(tokenizer.encode(part, add_special_tokens=False).ids) >= SEMANTIC_MIN_TOKENS
            for part in (text[start:offset], text[offset:])
        ):
            breaks.append(offset)
            start = offset
    return breaks


def build_child_chunks(prepared, tokenizer, boundaries=None):
    parents, children = [], []
    for parent, spans, _ in prepared:
        parents.append(parent)
        text = parent["text"]
        parent_id = parent["_id"]
        ends = [0, *(boundaries or {}).get(parent_id, ()), len(text)]
        index = 0
        for start, end in zip(ends, ends[1:]):
            for left, right in token_windows(text[start:end], tokenizer, CHILD_TOKENS, CHILD_OVERLAP):
                left, right = start + left, start + right
                anchors = merge_anchors(group for a, b, group in spans if left < b and a < right)
                children.append({
                    "chunk_id": uuid5(NAMESPACE_URL, f"docrag:{parent_id}:child:{index}").hex,
                    "parent_id": parent_id, "text": text[left:right].strip(), "source_anchors": anchors,
                })
                index += 1
    return parents, children


def chunk_published_blocks(blocks, generation_id, tokenizer):
    return build_child_chunks(build_parent_chunks(blocks, generation_id, tokenizer), tokenizer)
