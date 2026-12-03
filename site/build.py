"""writes the landing page and the widget pages of the book's website (look: skill book-websites).

The widget pages carry their code in an editable listing and their helpers.py for Pyodide; run.js runs
both in the browser. Run: python3 site/build.py"""

import html
from pathlib import Path

SITE = Path(__file__).parent
TITLE = "Deep Learning in Computational Mechanics"
SUBTITLE = "An Honest Reference"
REPO = "https://github.com/cmpmech/neuralmech"
MAIL = "neuralmech@pm.me"
ADDRESS = "Bauhaus-Universität Weimar, Chair of Data Engineering in Civil Engineering, Coudraystraße 13a, Room 007, 99423 Weimar, Germany"
LEGAL = '<a class="legal" href="legal.html">Legal notice and privacy</a>'
CHATS = "chats/"   # published there by .github/workflows/pages.yml
BOOK_URL = None    # the published book, once it is out; None grays the link out
BENCH_DATA = None  # the benchmark data on Zenodo, once it is out
BENCH_CODE = None  # https://github.com/cmpmech/neuralmech-bench, once it is public


def href(url):
    return f' href="{url}"' if url else ' aria-disabled="true"'

ABOUT = (
    "When and where is deep learning useful in numerical simulation? An honest reference, from regression "
    "and multilayer perceptrons to neural operators, generative models and large language models, each method "
    "tried on problems of mechanics. Every result in the book is reproducible with the accompanying code."
)
CHAPTER = ("3", "Artificial Neural Networks")
RUN = "Change the settings and press Run (or Ctrl+Enter)."
# the widgets in book order: driver (folder in widgets/ and book driver in projects/3_mlp/), section, title, lede
WIDGETS = [
    ("mlp_expressivity", "3.4", "Expressivity of a Multilayer Perceptron",
     "A randomly initialized multilayer perceptron maps the coordinates of each pixel to three numbers, its "
     "red, green and blue."),
    ("universal_approx_relu", "3.4.1", "Universal Approximation with ReLU",
     "Each hidden ReLU neuron adds one kink. With the weights picked by hand, the kinks are placed evenly and "
     "the output follows the sine from kink to kink."),
]
THEME = '<button id="themebtn" class="icon" type="button" aria-label="Switch between light and dark">&#9680;</button>'


# --------------------------------------- pages ---------------------------------------
def head(title):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<script>
// the light or dark mode chosen with the toggle, before the page is drawn
try {{ const theme = localStorage.getItem("theme"); if (theme) document.documentElement.dataset.theme = theme; }} catch (e) {{}}
</script>
<link rel="stylesheet" href="style.css">
</head>
"""


def step(widget, rel):
    name, number, title, _ = widget
    return (f'<a class="{rel}" rel="{rel}" href="{name}.html"><span class="n">{number}</span> '
            f'<span class="t">{title}</span></a>')


def widget_page(k):
    name, number, title, lede = WIDGETS[k]
    code = (SITE / "widgets" / name / f"{name}.py").read_text()
    helpers = (SITE / "widgets" / name / "helpers.py").read_text()
    pager = (step(WIDGETS[k - 1], "prev") if k > 0 else "") + (step(WIDGETS[k + 1], "next") if k + 1 < len(WIDGETS) else "")
    outline = f'<div class="ch"><span>Chapter {CHAPTER[0]}</span>{CHAPTER[1]}</div>' + "".join(
        f'<a class="ex{" on" if w[0] == name else ""}" href="{w[0]}.html"><span class="n">{w[1]}</span>{w[2]}</a>'
        for w in WIDGETS
    ) + LEGAL
    return f"""{head(f"{number} {title} - {TITLE}")}<body>
<header class="top">
  <button id="navbtn" class="icon" type="button" aria-label="Show or hide the contents" aria-controls="outline">&#9776;</button>
  <a class="brand" href="index.html">{TITLE}<span>{SUBTITLE}</span></a>
  <span class="grow"></span>
  <nav class="pager">{pager}</nav>
  <a class="gh" href="{REPO}">GitHub</a>
  {THEME}
</header>
<div class="frame"><nav id="outline" aria-label="Widgets">{outline}</nav><main id="main">
<div class="xp">
  <h1><span class="n">{number}</span>{title}</h1>
  <p class="lede">{lede} {RUN}</p>
  <div class="xp-grid">
    <figure class="listing">
      <figcaption><span class="file"><a href="{REPO}/blob/main/projects/3_mlp/{name}.py">{name}.py</a></span><button class="go" type="button">Run</button><button class="reset" type="button">Reset</button></figcaption>
      <div class="source"><textarea spellcheck="false" wrap="off" rows="{code.count(chr(10)) + 1}" aria-label="Code">{html.escape(code)}</textarea></div>
    </figure>
    <figure class="out"><canvas width="256" height="256" role="img" aria-label="Result of the code"></canvas>
      <p class="state">starting</p><pre class="log"></pre></figure>
  </div>
</div>
<script type="text/plain" id="helpers">{helpers}</script>
</main></div>
<script src="layout.js"></script>
<script src="pyodide/pyodide.js"></script>
<script src="run.js"></script>
</body>
</html>
"""


def landing():
    return f"""{head(TITLE)}<body>
<div class="corner"><a class="gh" href="{REPO}">GitHub</a>{THEME}</div>
<main id="main" class="solo"><div class="home">
  <section class="intro">
    <img class="cover" src="cover.webp" width="700" height="1001" alt="Cover of the book">
    <div class="about">
      <p class="kicker">Leon Herrmann &amp; Stefan Kollmannsberger</p>
      <h1>{TITLE}<span class="sub">{SUBTITLE}</span></h1>
      <p class="lede">{ABOUT}</p>
      <p class="links"><a class="button"{href(BOOK_URL)}>The book</a><a class="button" href="{REPO}">GitHub</a><a class="button" href="mailto:{MAIL}">E-mail</a></p>
    </div>
  </section>
  <section class="resources">
    <h2>Supplementary material</h2>
    <ol>
      <li><a href="{CHATS}"><span class="t">LLM chats</span><span class="d">The full conversations with language models and the training data</span></a></li>
      <li><a href="{WIDGETS[0][0]}.html"><span class="t">Inside neural networks</span><span class="d">Understanding the internals of neural networks through simple widgets</span></a></li>
      <li><a{href(BENCH_DATA)}><span class="t">Benchmark data</span><span class="d">The datasets of the benchmarks</span></a></li>
      <li><a{href(BENCH_CODE)}><span class="t">Benchmark generation</span><span class="d">The code that generates the benchmark data</span></a></li>
    </ol>
  </section>
  <footer>{LEGAL}</footer>
</div></main>
<script src="layout.js"></script>
</body>
</html>
"""


def legal():
    return f"""{head(f"Legal notice and privacy - {TITLE}")}<body>
<div class="corner"><a class="gh" href="index.html">{TITLE}</a>{THEME}</div>
<main id="main" class="solo"><div class="home text">
  <h1>Legal notice</h1>
  <p>Leon Herrmann, {ADDRESS}<br>E-mail: <a href="mailto:{MAIL}">{MAIL}</a></p>
  <h1>Privacy</h1>
  <p>Controller: Leon Herrmann, as above. The website is hosted by GitHub Pages (GitHub, Inc., USA, certified
  under the EU-US Data Privacy Framework), which processes your IP address and the request to deliver the pages
  and may keep them in server logs (Art. 6(1)(f) GDPR; <a href="https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement">GitHub's privacy statement</a>).
  Everything else, fonts and the Python of the widgets included, comes from this website; no cookies, no tracking.
  The widgets run in your browser and send nothing. Your choice of light or dark mode is kept in your browser's
  local storage only. E-mails are used only to answer them. You have the right to access, rectification,
  erasure, restriction, data portability and objection, and to complain to a data protection authority.</p>
</div></main>
<script src="layout.js"></script>
</body>
</html>
"""


# --------------------------------------- write ---------------------------------------
(SITE / "index.html").write_text(landing())
(SITE / "legal.html").write_text(legal())
for k, widget in enumerate(WIDGETS):
    (SITE / f"{widget[0]}.html").write_text(widget_page(k))
print(f"index.html, {', '.join(w[0] + '.html' for w in WIDGETS)} -> {SITE}")
