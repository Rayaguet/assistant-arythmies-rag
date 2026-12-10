"""Conversion HTML -> texte Markdown simple (titres, paragraphes, listes)."""
import copy
import re

from bs4 import BeautifulSoup, Tag

BLOCKS = ["h1", "h2", "h3", "h4", "p", "li"]


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([.,;:!?)])", r"\1", text)


def html_to_markdown(html_or_tag, skip_h1: bool = False) -> str:
    root = html_or_tag if isinstance(html_or_tag, Tag) else BeautifulSoup(html_or_tag, "html.parser")
    out = []
    for el in root.find_all(BLOCKS):
        # un <p> dans un <li> est déjà pris par le <li>
        if el.name == "p" and el.find_parent("li"):
            continue
        node = el
        if el.name == "li":
            node = copy.copy(el)
            for sub in node.find_all(["ul", "ol"]):
                sub.decompose()
        txt = _clean(node.get_text(""))
        if not txt:
            continue
        if el.name == "h1":
            if not skip_h1:
                out.append(f"# {txt}\n")
        elif el.name in ("h2", "h3", "h4"):
            level = {"h2": "##", "h3": "###", "h4": "####"}[el.name]
            out.append(f"\n{level} {txt}\n")
        elif el.name == "li":
            depth = len(el.find_parents("li"))
            out.append("  " * depth + f"- {txt}")
        else:
            out.append(txt + "\n")
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
