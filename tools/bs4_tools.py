import json
import re
from logging import getLogger

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from langchain_core.tools import tool

from hephaestus.settings import settings

from tools.firefox import firefox_mcp

logger = getLogger(__name__)


_GET_PAGE_JS = (
    "() => ({"
    "  html: document.documentElement.outerHTML,"
    "  url: location.href,"
    "  title: document.title"
    "})"
)


# ---------------------------------------------------------------------------
# evaluate_script plumbing 🧪
# ---------------------------------------------------------------------------
def _extract_eval_result(raw: object) -> object:
    """Pull the JSON value out of an ``evaluate_script`` response.

    The MCP returns text like ``Script ran on page and returned:\\n```json\\n<v>\\n`````.
    """
    text = raw if isinstance(raw, str) else str(raw)
    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if not match:
        logger.warning("⚠️ evaluate_script returned no JSON block: %s", text[:200])
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        logger.warning("⚠️ Could not parse evaluate_script JSON (%s): %s", exc, text[:200])
        return None


# ---------------------------------------------------------------------------
# Deterministic purge 🧹
# ---------------------------------------------------------------------------
def purge_irrelevant_tags(soup: BeautifulSoup) -> BeautifulSoup:
    """Remove clearly-irrelevant tags from ``soup`` in place and return it.

    Deterministic: the same input always yields the same output. The tag types
    that get dropped are configured under ``dom.irrelevant_tags`` in
    ``settings.yaml`` (defaults: script/style/svg/meta/link/...). HTML comments
    are stripped too when ``dom.strip_comments`` is enabled.
    """
    removed_tags = 0
    for element in soup.find_all(lambda t: t.name and t.name.lower() in settings.dom.irrelevant_tags):
        element.decompose()
        removed_tags += 1

    removed_comments = 0
    if settings.dom.strip_comments:
        for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
            comment.extract()
            removed_comments += 1

    logger.info(f"🧹 Purged {removed_tags} irrelevant tag(s) and {removed_comments} comment(s) from the DOM")
    return soup


# ---------------------------------------------------------------------------
# In-memory DOM navigator 🧭
# ---------------------------------------------------------------------------
class DomNavigator:
    """Holds a parsed page and a movable 'focus' node the agent zooms around."""

    def __init__(self) -> None:
        self.soup: BeautifulSoup | None = None
        self.root: Tag | None = None
        self.focus: Tag | None = None
        self.url: str = ""
        self.title: str = ""
        self.ref_map: dict[int, Tag] = {}
        self._ref_of: dict[int, int] = {}

    # -- loading -----------------------------------------------------------
    def load(self, html: str, url: str = "", title: str = "", purge: bool = True) -> None:
        """Parse ``html``, optionally purge it, index refs, reset focus to root."""
        soup = BeautifulSoup(html, "lxml")
        if purge:
            purge_irrelevant_tags(soup)

        root = soup.find("html") or soup.find(True)
        if root is None:
            raise ValueError("No HTML elements found in the fetched page.")

        self.soup = soup
        self.root = root
        self.focus = root
        self.url = url
        self.title = title
        self._index(root)
        logger.info(f"🌳 Loaded DOM ({len(self.ref_map)} elements indexed) from {url or 'page'}")

    def _index(self, root: Tag) -> None:
        """Assign every element a stable integer ref in document order."""
        self.ref_map = {}
        self._ref_of = {}
        for ref, tag in enumerate([root, *root.find_all(True)]):
            self.ref_map[ref] = tag
            self._ref_of[id(tag)] = ref

    # -- helpers -----------------------------------------------------------
    def ref_of(self, tag: Tag) -> int:
        return self._ref_of.get(id(tag), -1)

    def depth_from_root(self, tag: Tag) -> int:
        depth = 0
        node = tag
        while node is not None and node is not self.root:
            node = node.parent
            depth += 1
        return depth

    def breadcrumb(self) -> str:
        """`html[ref=0] > body[ref=1] > div#app[ref=4]` from root to focus."""
        chain: list[Tag] = []
        node = self.focus
        while node is not None:
            chain.append(node)
            if node is self.root:
                break
            node = node.parent
        chain.reverse()
        return " > ".join(self._token(t) for t in chain)

    def _token(self, tag: Tag) -> str:
        token = tag.name
        if tag.get("id"):
            token += f"#{tag.get('id')}"
        elif tag.get("class"):
            token += "." + ".".join(tag.get("class")[:2])
        return f"{token}[ref={self.ref_of(tag)}]"


    def _direct_text(self, tag: Tag) -> str:
        parts: list[str] = []
        for child in tag.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                piece = str(child).strip()
                if piece:
                    parts.append(piece)
        text = re.sub(r"\s+", " ", " ".join(parts)).strip()
        return text

    def _open_tag(self, tag: Tag, self_close: bool = False) -> str:
        attrs = [f'data-ref="{self.ref_of(tag)}"']
        for key, value in tag.attrs.items():
            if isinstance(value, list):
                value = " ".join(value)
            attrs.append(f'{key}="{self._truncate(str(value), settings.dom.max_attr_length)}"')
        joined = " ".join(attrs)
        return f"<{tag.name} {joined}{' /' if self_close else ''}>"

    def _serialize(self, tag: Tag, ranks_left: int, indent: int) -> str:
        pad = "  " * indent
        children = [c for c in tag.children if isinstance(c, Tag)]
        text = self._direct_text(tag)

        if tag.name in settings.dom.void_tags and not children:
            return f"{pad}{self._open_tag(tag, self_close=True)}"

        close = f"</{tag.name}>"

        if not children:
            return f"{pad}{self._open_tag(tag)}{text}{close}"

        if ranks_left <= 1:
            descendants = len(tag.find_all(True))
            marker = (
                f"<!-- {len(children)} child element(s), {descendants} descendant(s) "
                f"hidden — zoom_in(ref={self.ref_of(tag)}) to expand -->"
            )
            return f"{pad}{self._open_tag(tag)}{marker}{close}"

        lines = [f"{pad}{self._open_tag(tag)}"]
        if text:
            lines.append(f"{pad}  {text}")
        for child in children[:settings.dom.max_children]:
            lines.append(self._serialize(child, ranks_left - 1, indent + 1))
        hidden = len(children) - settings.dom.max_children
        if hidden > 0:
            lines.append(f"{pad}  <!-- {hidden} more sibling element(s) hidden -->")
        lines.append(f"{pad}{close}")
        return "\n".join(lines)

    def render(self, ranks: int | None = None) -> str:
        """Render the focus subtree, capped to ``ranks`` nested levels."""
        if self.focus is None:
            return "❌ No DOM loaded. Call load_page_dom() first."
        effective = settings.dom.max_ranks if ranks is None else max(1, min(int(ranks), settings.dom.max_ranks))
        below = len(self.focus.find_all(True))
        header = (
            f"🔍 DOM view — focus: {self._token(self.focus)} | showing {effective} "
            f"rank(s) | {below} descendant(s) below focus\n"
            f"🧭 path: {self.breadcrumb()}\n"
        )
        body = self._serialize(self.focus, effective, 0)
        footer = (
            "\n💡 zoom_in(ref) to go deeper · zoom_out() for parent · "
            "find_elements('css') to search · dom_inventory() for tags/ids/classes"
        )
        return f"{header}\n{body}{footer}"

    def describe(self, tag: Tag) -> str:
        """One-line summary: `div#id.a.b [ref=12] "text preview"`."""
        token = tag.name
        if tag.get("id"):
            token += f"#{tag.get('id')}"
        if tag.get("class"):
            token += "." + ".".join(tag.get("class"))
        text = self._truncate(tag.get_text(" ", strip=True), settings.dom.max_text_length)
        snippet = f' "{text}"' if text else ""
        return f"{token} [ref={self.ref_of(tag)}]{snippet}"


_nav = DomNavigator()


# ---------------------------------------------------------------------------
# Tools 🛠️
# ---------------------------------------------------------------------------
@tool
async def load_page_dom(purge: bool = True) -> str:
    """Fetch the current page's raw HTML, clean it, and start a DOM session.

    Call this FIRST (and again after navigating/clicking changes the page).
    The full HTML is grabbed once, then explored in memory so later tools cost
    almost no browser time. By default clearly-irrelevant tags (script, style,
    svg, meta, ...) are purged deterministically per settings.yaml.

    Args:
        purge: When True (default) strip irrelevant tags/comments before parsing.

    Returns the top ranks of the page with each element tagged ``data-ref="N"``
    — feed those refs to zoom_in / zoom_out.
    """
    evaluate = firefox_mcp.tools_as_dict.get("evaluate_script")
    if evaluate is None:
        logger.error("🧨 evaluate_script unavailable — is --enableScript set in tools/firefox.py?")
        return "❌ Cannot read the DOM: the evaluate_script tool is unavailable."

    try:
        result = _extract_eval_result(
            await evaluate.ainvoke({"function": _GET_PAGE_JS, "timeout": 15000})
        )
    except Exception as exc:
        logger.exception("🧨 Failed to fetch page HTML via evaluate_script")
        return f"❌ Failed to fetch page HTML: {exc}"

    if not isinstance(result, dict) or not result.get("html"):
        logger.warning("⚠️ load_page_dom got no HTML back: %r", result)
        return "❌ Could not read any HTML from the page. Is a page loaded?"

    try:
        _nav.load(html=result["html"], url=result.get("url", ""), title=result.get("title", ""), purge=purge)
    except Exception as exc:
        logger.exception("🧨 Failed to parse page HTML")
        return f"❌ Failed to parse the page HTML: {exc}"

    banner = f"📄 Loaded '{_nav.title or 'page'}' ({_nav.url or 'unknown url'})\n"
    return banner + _nav.render()


@tool
def view_dom(ranks: int | None = None) -> str:
    """Re-render the current focus element's HTML, capped to ``ranks`` levels.

    Args:
        ranks: How many nested levels (ranks) to show. Defaults to the
               settings.yaml maximum and is clamped so it can never exceed it.
    """
    if _nav.focus is None:
        return "❌ No DOM loaded. Call load_page_dom() first."
    logger.info("🔍 Rendering DOM focus=%s ranks=%s", _nav.ref_of(_nav.focus), ranks)
    return _nav.render(ranks)


@tool
def zoom_in(ref: int) -> str:
    """Move the focus onto element ``ref`` and show its HTML (deeper detail).

    Use a ``data-ref`` value shown in the current view (or returned by
    find_elements). Anything that was collapsed under that element now expands
    up to the rank limit.

    Args:
        ref: The data-ref id of the element to zoom into.
    """
    if _nav.focus is None:
        return "❌ No DOM loaded. Call load_page_dom() first."
    target = _nav.ref_map.get(int(ref))
    if target is None:
        logger.warning("⚠️ zoom_in: ref %s not found", ref)
        return f"❌ No element with ref={ref}. Use a data-ref from the current view or find_elements()."
    _nav.focus = target
    logger.info("🔎 Zoomed into %s", _nav._token(target))
    return _nav.render()


@tool
def zoom_out() -> str:
    """Move the focus up to the parent element and re-render (broader view)."""
    if _nav.focus is None:
        return "❌ No DOM loaded. Call load_page_dom() first."
    if _nav.focus is _nav.root or not isinstance(_nav.focus.parent, Tag):
        logger.info("🔝 Already at the DOM root — cannot zoom out further")
        return "🔝 Already at the top of the DOM.\n\n" + _nav.render()
    _nav.focus = _nav.focus.parent
    logger.info("🔍 Zoomed out to %s", _nav._token(_nav.focus))
    return _nav.render()


@tool
def reset_zoom() -> str:
    """Jump the focus back to the document root and re-render."""
    if _nav.root is None:
        return "❌ No DOM loaded. Call load_page_dom() first."
    _nav.focus = _nav.root
    logger.info("↩️ Reset zoom to DOM root")
    return _nav.render()


@tool
def find_elements(query: str) -> str:
    """List elements inside the current focus that match a CSS selector.

    Searches only within the element you're zoomed into. Returns a compact line
    per match — tag, id, classes, a text preview, and the ``ref`` you can pass
    to zoom_in().

    Args:
        query: A CSS selector, e.g. 'div.card', 'form#login input', 'a[href]'.
    """
    if _nav.focus is None:
        return "❌ No DOM loaded. Call load_page_dom() first."
    try:
        matches = _nav.focus.select(query)
    except Exception as exc:
        logger.warning("⚠️ find_elements got an invalid selector %r (%s)", query, exc)
        return f"❌ Invalid CSS selector {query!r}: {exc}"

    if not matches:
        logger.info("🔎 find_elements: no matches for %r", query)
        return f"🔎 No elements match {query!r} within {_nav._token(_nav.focus)}."

    shown = matches[:settings.dom.max_matches]
    lines = [
        f"🔎 {len(matches)} match(es) for {query!r} inside {_nav._token(_nav.focus)}"
        + (f" (showing first {settings.dom.max_matches})" if len(matches) > settings.dom.max_matches else "")
        + ":"
    ]
    for element in shown:
        lines.append(f"  • {_nav.describe(element)}")
    return "\n".join(lines)


@tool
def dom_inventory() -> str:
    """Summarize every tag name, id, and class from the focus element on down.

    The sets cover the element you're currently zoomed into plus ALL of its
    descendants (the full subtree, regardless of the rank limit) — handy for
    crafting find_elements() selectors.
    """
    if _nav.focus is None:
        return "❌ No DOM loaded. Call load_page_dom() first."

    elements = [_nav.focus, *_nav.focus.find_all(True)]
    tag_counts: dict[str, int] = {}
    ids: set[str] = set()
    classes: set[str] = set()
    for element in elements:
        tag_counts[element.name] = tag_counts.get(element.name, 0) + 1
        if element.get("id"):
            ids.add(str(element.get("id")))
        for cls in element.get("class", []) or []:
            classes.add(cls)

    tags_line = ", ".join(
        f"{name} ({count})" for name, count in sorted(tag_counts.items())
    )
    logger.info(
        "📋 Inventory under %s: %d tags, %d ids, %d classes",
        _nav.ref_of(_nav.focus), len(tag_counts), len(ids), len(classes),
    )
    return (
        f"📋 Inventory under {_nav._token(_nav.focus)} ({len(elements)} elements):\n"
        f"🏷️ tags ({len(tag_counts)}): {tags_line or '—'}\n"
        f"🆔 ids ({len(ids)}): {', '.join(sorted(ids)) or '—'}\n"
        f"🎨 classes ({len(classes)}): {', '.join(sorted(classes)) or '—'}"
    )


bs4_tools = [
    load_page_dom,
    view_dom,
    zoom_in,
    zoom_out,
    reset_zoom,
    find_elements,
    dom_inventory,
]
