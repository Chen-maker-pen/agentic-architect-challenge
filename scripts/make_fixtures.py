"""Generate the HTML test pages in tests/fixtures (deterministic, no network)."""

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

TOPICS = [
    ("Why batteries matter", "Grid-scale batteries store solar energy produced at midday and "
     "release it in the evening peak. In 2025 the region installed 4,200 megawatts of storage."),
    ("Costs are falling", "Battery pack prices fell by 20 percent over two years, driven by "
     "cheaper lithium iron phosphate cells and larger factories."),
    ("Grid stability", "Batteries respond in milliseconds, which helps operators keep the grid "
     "frequency stable when a large power plant trips offline."),
    ("Recycling", "Only a small share of retired cells is recycled today, but new plants aim to "
     "recover 95 percent of the lithium, nickel and cobalt."),
    ("What comes next", "Analysts expect storage to double again by 2030 as long-duration "
     "technologies such as iron-air batteries reach commercial scale."),
]

FILLER = ("Engineers interviewed for this report described the change as gradual but steady. "
          "Local councils have started to include storage targets in planning documents, and "
          "utilities now publish quarterly updates on project pipelines. ")

NOISE_HEAD = """<!doctype html><html><head><meta charset="utf-8">
<title>The Quiet Rise of Grid Batteries | Example News</title>
<meta property="og:title" content="The Quiet Rise of Grid Batteries">
<style>body{font-family:sans-serif}.ad{color:red}</style>
<script>var analytics = function(){ return "tracking"; }; window.dataLayer=[];</script>
</head><body>
<div id="cookie-banner">We use cookies to improve your experience. Accept all cookies?</div>
<header><nav><a href="/">Home</a> <a href="/world">World</a> <a href="/tech">Tech</a>
<a href="/energy">Energy</a> <a href="/subscribe">Subscribe</a></nav></header>
<aside class="sidebar"><h3>Trending</h3><ul><li><a href="/x">Celebrity news</a></li>
<li><a href="/y">Ten recipes</a></li></ul></aside>
<div class="ad-slot ad">BUY NOW: 50% off smart watches!</div>
"""
# Large inline JSON state, as in many React/Next.js pages: pure noise for get_text().
STATE_JSON = ",".join('{"id":%d,"label":"recommended-item","price":19.99}' % k for k in range(600))  # noqa: UP031
NOISE_HEAD = NOISE_HEAD.replace(
    "</head>", f'<script id="__STATE__" type="application/json">{{"items":[{STATE_JSON}]}}</script>\n</head>')

NOISE_FOOT = """<div class="newsletter">Subscribe to our newsletter for daily updates.</div>
<footer><p>© 2026 Example News. All rights reserved.</p><a href="/privacy">Privacy</a></footer>
<script>analytics();</script></body></html>"""


def long_article(repeats: int = 12) -> str:
    parts = [NOISE_HEAD, "<main><article><h1>The Quiet Rise of Grid Batteries</h1>"]
    for i in range(repeats):
        for title, fact in TOPICS:
            extra = " ".join(
                f"Regional report {i * 3 + j} returned to {title.lower()} again. {FILLER}"
                for j in range(1, 4))
            parts.append(f"<h2>{title} (part {i + 1})</h2><p>{fact} {extra}</p>")
    parts.append("</article></main>")
    parts.append(NOISE_FOOT)
    return "\n".join(parts)


def short_article() -> str:
    body = "".join(f"<h2>{t}</h2><p>{f}</p>" for t, f in TOPICS)
    return f"{NOISE_HEAD}<div class='content'><h1>Grid Batteries</h1>{body}</div>{NOISE_FOOT}"


SPA_SHELL = """<!doctype html><html><head><title>App</title></head><body>
<noscript>You need to enable JavaScript to run this app.</noscript>
<div id="root"></div><script src="/static/js/main.4f3a.js"></script></body></html>"""

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "long_article.html").write_text(long_article(), encoding="utf-8")
    (OUT / "short_article.html").write_text(short_article(), encoding="utf-8")
    (OUT / "spa_shell.html").write_text(SPA_SHELL, encoding="utf-8")
    print("fixtures written to", OUT)
