"""Main-content extraction. Fixes PROBLEM 2 (noisy text).

Strategy (no extra dependencies):
1. Drop non-content tags (script, style, nav, footer, forms, svg, ...) and
   elements whose class/id says cookie banner, ad, sidebar, newsletter, etc.
2. Prefer <article> / <main> / [role=main]. Otherwise pick the block with the
   most paragraph text and the lowest link density (menus are mostly links).
3. Keep block-level text (headings, paragraphs, list items, quotes, code),
   normalise whitespace and drop duplicate lines (repeated banners).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

_DROP_TAGS = ["script", "style", "noscript", "svg", "iframe", "form", "button", "nav",
              "footer", "header", "aside", "template", "select", "input", "canvas"]
_NOISE = re.compile(
    r"cookie|consent|banner|advert|\bads?\b|ad-|promo|newsletter|subscribe|sidebar|"
    r"comment|share|social|related|popup|modal|breadcrumb|footer|menu|signup|"
    # Wikipedia / MediaWiki furniture: citation markers, reference lists, nav boxes
    r"\breference\b|reflist|references|navbox|mw-editsection|hatnote|metadata|catlinks|"
    r"\btoc\b|noprint|sistersitebox|authority-control|mw-jump",
    re.IGNORECASE)
# Sections after these headings are link lists / bibliography, not content.
_STOP_HEADINGS = re.compile(
    r"^(see also|references|external links|further reading|notes|bibliography|sources|"
    r"citations|footnotes|related (?:articles|posts|stories)|read more)\b", re.IGNORECASE)
# "[12]", "[ 53 ]", "[a]", "[citation needed]", "[note 3]"
_CITE = re.compile(r"\[\s*(?:\d+|[a-z]|citation needed|note \d+|edit)\s*\]", re.IGNORECASE)
_BLOCKS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre", "td", "figcaption"]


@dataclass
class Extracted:
    title: str
    text: str
    word_count: int
    method: str  # "article", "main", "density" or "body"


def _link_density(el: Tag) -> float:
    text_len = len(el.get_text(" ", strip=True)) or 1
    link_len = sum(len(a.get_text(" ", strip=True)) for a in el.find_all("a"))
    return link_len / text_len


def _best_block(soup: BeautifulSoup) -> tuple[Tag, str]:
    for selector, name in (("article", "article"), ("main", "main"), ("[role=main]", "main")):
        found = soup.select(selector)
        if found:
            best = max(found, key=lambda t: len(t.get_text(" ", strip=True)))
            if len(best.get_text(" ", strip=True).split()) > 50:
                return best, name
    best, best_score = None, 0.0
    for el in soup.find_all(["div", "section", "td"]):
        p_text = sum(len(p.get_text(" ", strip=True)) for p in el.find_all("p", recursive=False))
        score = p_text * (1 - _link_density(el))
        if score > best_score:
            best, best_score = el, score
    if best is not None:
        return best, "density"
    return soup.body or soup, "body"


def extract_main_text(html: str) -> Extracted:
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        title = og["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()

    for tag in soup(_DROP_TAGS):
        tag.decompose()
    for el in soup.find_all(True):
        if el.decomposed or el.attrs is None:
            continue
        ident = " ".join([el.get("id") or "", *(el.get("class") or [])])
        if ident.strip() and _NOISE.search(ident) and el.name not in ("html", "body", "main",
                                                                        "article"):
            el.decompose()

    block, method = _best_block(soup)
    lines: list[str] = []
    seen: set[str] = set()
    for el in block.find_all(_BLOCKS):
        if el.find(_BLOCKS):  # nested block (e.g. <li><p>..</p></li>): keep the inner one
            continue
        line = _CITE.sub("", el.get_text(" ", strip=True))
        line = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s+", " ", line)).strip()
        is_heading = bool(el.name and re.fullmatch(r"h[1-6]", el.name))
        if is_heading and _STOP_HEADINGS.match(line) and lines:
            break  # everything after "See also" / "References" is not article content
        if el.name in ("li", "td") and _link_density(el) > 0.6:
            continue  # lists of links (menus, "related articles")
        if len(line) < 3 or line in seen:
            continue
        seen.add(line)
        if is_heading:
            line = f"## {line}"
        lines.append(line)
    if not lines:  # pages without block tags: fall back to plain text
        lines = [ln.strip() for ln in block.get_text("\n").splitlines() if ln.strip()]
    text = "\n\n".join(lines)
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(" ", strip=True) if h1 else ""
    return Extracted(title=title, text=text, word_count=len(text.split()), method=method)
