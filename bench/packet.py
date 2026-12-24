"""Zyphra prompt-packet loader.

Mirrors Zyphra's rebuild_packet.py (huggingface.co/datasets/Zyphra/prompt-packet) so the 32 GPQA rows are
filled exactly as measured, and checks the SHA-256 of the rebuilt packet against the one Zyphra's throughput
figures were measured on. The rebuilt packet must stay out of public places (GPQA terms), so it only ever lives
in a Modal volume / gitignored path.
"""

from __future__ import annotations

import csv
import hashlib
import json
import uuid
from pathlib import Path

PACKET_REPO = "Zyphra/prompt-packet"
GPQA_REPO = "Idavidrein/gpqa"
GPQA_REVISION = "83022cefff930aea54f654c0b282e74b9eeda5c6"
GPQA_FILE = "gpqa_diamond.csv"
FULL_PACKET_SHA256 = "eabb976e01974d43f1d8414c4c0515bde56a036b2e2296781cc1710fcab4c73b"
PROMPT = (
    "Answer the following multiple choice question. The last line of your response "
    "should be in the following format: 'Answer: A/B/C/D' (e.g. 'Answer: A').\n\n"
    "{question}\n\n{choices}"
)


def _fill(row: dict, records: dict[str, dict[str, str]]) -> dict:
    source = row["gpqa_source"]
    rec = records[source["record_id"]]
    if str(uuid.uuid5(uuid.NAMESPACE_URL, rec["Question"])) != row["id"].split("/")[1]:
        raise ValueError(f"{row['id']}: GPQA record has a different question")
    choices = "\n".join(f"{l}) {rec[c]}" for l, c in zip("ABCD", source["choice_order"]))
    full = {k: v for k, v in row.items() if k != "gpqa_source"}
    full["messages"] = [{"role": "user", "content": PROMPT.format(question=rec["Question"], choices=choices)}]
    return full


def build_full_packet(out: Path) -> str:
    """Download packet + GPQA Diamond (needs HF_TOKEN with GPQA terms accepted); write packet_full.jsonl."""
    from huggingface_hub import hf_hub_download

    packet = Path(hf_hub_download(PACKET_REPO, "packet.jsonl", repo_type="dataset"))
    gpqa = Path(hf_hub_download(GPQA_REPO, GPQA_FILE, repo_type="dataset", revision=GPQA_REVISION))
    with open(gpqa, newline="", encoding="utf-8") as f:
        records = {r["Record ID"]: r for r in csv.DictReader(f)}
    rows = _jsonl(packet)
    rows = [_fill(r, records) if "gpqa_source" in r else r for r in rows]
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    digest = hashlib.sha256(data).hexdigest()
    if digest != FULL_PACKET_SHA256:
        raise RuntimeError(f"packet SHA-256 {digest} != measured packet {FULL_PACKET_SHA256}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return digest


def _jsonl(path: Path) -> list[dict]:
    """one JSON object per "\n"-terminated line: str.splitlines() would also split at U+2028 / U+2029 / U+0085 and
    other separators, which GPQA questions contain inside their (unescaped) strings"""
    return [json.loads(line) for line in path.read_text("utf-8").split("\n") if line.strip()]


def load_rows(path: Path, first: int | None = None, allow_missing_gpqa: bool = False) -> list[dict]:
    """First N rows of the packet. With allow_missing_gpqa, unfilled GPQA rows inside the first N are dropped
    (preliminary runs only: the result is then NOT the published 48-prompt set and must be labeled as such)."""
    rows = _jsonl(path)
    rows = rows[:first] if first else rows
    if any(r.get("messages") is None for r in rows):
        if not allow_missing_gpqa:
            raise RuntimeError("packet has unfilled GPQA rows; use the rebuilt packet_full.jsonl")
        rows = [r for r in rows if r.get("messages") is not None]
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
