"""Découpage du corpus en passages.

Chaque document Markdown de data/corpus/ est coupé selon ses titres (##, ###),
puis les sections trop longues sont recoupées par paragraphes (~200 mots,
avec un léger chevauchement). Chaque passage garde le titre du document et
le chemin de titres de sa section, ce qui aide la recherche et les citations.

Usage : python -m src.chunking   ->  écrit data/chunks.jsonl
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
SOURCES = ROOT / "data" / "sources.csv"
CHUNKS = ROOT / "data" / "chunks.jsonl"
MAX_WORDS = 200
MIN_WORDS = 30
OVERLAP_PARAS = 1


def strip_footer(text: str) -> str:
    """Enlève la ligne de source ajoutée à la collecte (après '---')."""
    return text.split("\n---\n")[0]


def sections(md: str) -> list[tuple[list[str], str]]:
    """Renvoie [(chemin de titres, texte)] pour un document Markdown."""
    out, heads, buf = [], {}, []

    def path() -> list[str]:
        return [heads[k] for k in sorted(heads)]

    for line in md.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            if buf and "\n".join(buf).strip():
                out.append((path(), "\n".join(buf).strip()))
            buf = []
            level = len(m.group(1))
            heads = {k: v for k, v in heads.items() if k < level}
            if level >= 2:  # le titre 1 est déjà le titre du document
                heads[level] = m.group(2).strip()
        else:
            buf.append(line)
    if buf and "\n".join(buf).strip():
        out.append((path(), "\n".join(buf).strip()))
    return out


def split_long(text: str) -> list[str]:
    """Coupe un texte en morceaux d'environ MAX_WORDS mots, par paragraphes/listes."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces, cur = [], []
    for p in paras:
        if cur and sum(len(x.split()) for x in cur) + len(p.split()) > MAX_WORDS:
            pieces.append("\n\n".join(cur))
            cur = cur[-OVERLAP_PARAS:] if OVERLAP_PARAS else []
        cur.append(p)
    if cur:
        pieces.append("\n\n".join(cur))
    return pieces


def build_chunks() -> list[dict]:
    meta = {r["doc_id"]: r for r in csv.DictReader(SOURCES.open(encoding="utf-8"))}
    chunks = []
    for doc_id in sorted(meta):
        m = meta[doc_id]
        md = strip_footer((ROOT / m["fichier_texte"]).read_text(encoding="utf-8"))
        title = m["title"]
        pending = None  # petite section fusionnée avec la suivante
        n = 0
        for path, text in sections(md):
            if pending:
                path, text = pending[0], pending[1] + "\n\n" + text
                pending = None
            if len(text.split()) < MIN_WORDS:
                pending = (path, text)
                continue
            for piece in split_long(text):
                n += 1
                chunks.append({"chunk_id": f"{doc_id}#{n}", "doc_id": doc_id, "source": m["source"],
                               "title": title, "section": " > ".join(path), "url": m["url"],
                               "text": piece})
        if pending:
            if chunks and chunks[-1]["doc_id"] == doc_id:
                chunks[-1]["text"] += "\n\n" + pending[1]
            else:
                n += 1
                chunks.append({"chunk_id": f"{doc_id}#{n}", "doc_id": doc_id, "source": m["source"],
                               "title": title, "section": " > ".join(pending[0]), "url": m["url"],
                               "text": pending[1]})
    return chunks


def passage_text(c: dict) -> str:
    """Texte indexé : titre + section + contenu."""
    head = c["title"] + (" - " + c["section"] if c["section"] else "")
    return head + "\n" + c["text"]


def load_chunks() -> list[dict]:
    return [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]


if __name__ == "__main__":
    chunks = build_chunks()
    with CHUNKS.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    words = [len(c["text"].split()) for c in chunks]
    print(f"{len(chunks)} passages, {min(words)}-{max(words)} mots, moyenne {sum(words)/len(words):.0f}")
