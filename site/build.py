"""Assemble the website in _site/ from the pages here and the current package.

    uv run python site/build.py && uv run python -m http.server -d _site     # then open localhost:8000
    uv run python site/build.py --outputs                      # re-record the tutorials' outputs

Nothing on the site is a copy that can go stale: the browser runs the package files as they
are, the reference is made from the docstrings, and tests/test_site.py re-runs the tutorials.
"""
import ast
import html
import inspect
import json
import os
import pathlib
import re
import shutil
import sys

import markdown

SITE = pathlib.Path(__file__).resolve().parent
ROOT = SITE.parent
OUT = ROOT / "_site"
sys.path[:0] = [str(ROOT), str(SITE)]
import interplay as ip  # noqa: E402

REPO = "https://github.com/yamaceay/interplay"
CELL = re.compile(r"```python\n(.*?)```\n(?:\n```output\n(.*?)```\n)?", re.S)
MODULES = {                  # reference order and headings
    "game": "Games", "spec": "Game files", "dominance": "Dominance", "equilibria": "Equilibria",
    "tradeoff": "Pareto trade-offs", "bargaining": "Bargaining", "traits": "Traits", "bayesian": "Unknown traits",
    "repeated": "Repeated games", "reply": "Best reply", "sensitivity": "Uncertain payoffs",
    "tree": "Game trees", "guide": "Which tree solver?", "proof": "What a proof says", "sequence": "Zero-sum trees", "ranges": "Uncertain payoffs in trees", "mistakes": "Play after mistakes", "mediator": "Advice from a mediator", "counterfactual": "Learning big trees", "dynamics": "Learning dynamics", "analyze": "Full report"}


def lessons():
    return sorted((SITE / "tutorials").glob("*.md"))


def md(text):
    return markdown.markdown(text, extensions=["fenced_code", "tables", "toc"])


def doc_html(doc):
    """Docstrings use ``code``, indented blocks and ' * ' lists: close enough to Markdown."""
    text = inspect.cleandoc(doc or "").replace("``", "`").replace("::\n", ":\n")
    text = re.sub(r"(?m)^  \* ", "* ", text)
    return md(re.sub(r"(?m)([^\n*].*)\n(\* )", r"\1\n\n\2", text, count=1))


def cell_html(code, output):
    code, output = code.rstrip("\n"), (output or "").rstrip("\n")
    return (f'<div class="cell"><textarea class="code" spellcheck="false" aria-label="Python code" '
            f'rows="{code.count(chr(10)) + 1}">{html.escape(code)}</textarea>'
            f'<div class="row"><button class="button small run">Run</button>'
            f'<button class="button small reset" hidden>Reset</button><span class="hint state"></span></div>'
            f'<pre class="output"{"" if output else " hidden"}>{html.escape(output)}</pre></div>')


def lesson_html(text):
    cells = []

    def hold(m):
        cells.append(cell_html(m[1], m[2]))
        return f"\n\nCELL{len(cells) - 1}CELL\n\n"
    body = md(CELL.sub(hold, text))
    return re.sub(r"<p>CELL(\d+)CELL</p>", lambda m: cells[int(m[1])], body)


def record_outputs():
    import bridge
    bridge.trusted = True
    for path in lessons():
        fresh = [True]

        def rerun(m):
            r = json.loads(bridge.run(m[1], fresh[0]))
            fresh[0] = False
            if r["failed"]:
                sys.exit(f"{path.name}: {r['output']}")
            return f"```python\n{m[1]}```\n" + (f"\n```output\n{r['output']}\n```\n" if r["output"] else "")
        path.write_text(CELL.sub(rerun, path.read_text()))


def reference():
    toc, body = [], []
    names = [n for n in ip.__all__ if getattr(getattr(ip, n), "__module__", "").startswith("interplay.")]
    unlisted = {getattr(ip, n).__module__.split(".")[1] for n in names} - set(MODULES)
    if unlisted:
        sys.exit(f"add {sorted(unlisted)} to MODULES in site/build.py")
    for mod, title in MODULES.items():
        module = sys.modules[f"interplay.{mod}"]
        toc.append(f'<a href="#about-{mod}">{title}</a>')
        body.append(f'<h2 id="about-{mod}">{title}</h2>{doc_html(module.__doc__)}')
        for n in names:
            obj = getattr(ip, n)
            if obj.__module__ != module.__name__:
                continue
            toc.append(f'<a class="sub" href="#{n}">{n}</a>')
            sig = "" if isinstance(obj, type) and issubclass(obj, Exception) else re.sub(
                r"interplay\.\w+\.|<factory>", lambda m: "..." if m[0] == "<factory>" else "",
                str(inspect.signature(obj))).replace("'", "").removesuffix(" -> None")
            doc = inspect.getdoc(obj) or ""
            if doc.startswith(n + "("):       # a dataclass without a docstring of its own
                doc = ""
            body.append(f'<h3 id="{n}"><code>{n}</code></h3><pre>{html.escape(n + sig)}</pre>{doc_html(doc)}')
    toc.append('<a href="#library">Built-in games</a>')
    rows = "".join(f"<tr><td><code>{n}</code></td><td>{html.escape(inspect.cleandoc(f.__doc__ or '').splitlines()[0])}</td></tr>"
                   for n, f in [*ip.library.ALL.items(), *((f.__name__, f) for f in ip.library.TREES.values())])
    body.append(f'<h2 id="library">Built-in games</h2><p>In <code>interplay.library</code>.</p><table><tr><th>Name</th><th>What it shows</th></tr>{rows}</table>')

    def source(name):
        return ast.parse((ROOT / "interplay" / name).read_text())
    toc.append('<a href="#cli">Command line</a>')
    body.append(f'<h2 id="cli">Command line</h2><pre>{html.escape(inspect.cleandoc(ast.get_docstring(source("__main__.py"))))}</pre>')
    toc.append('<a href="#mcp">MCP tools</a>')
    body.append('<h2 id="mcp">MCP tools</h2><p>For AI assistants. Setup: '
                '<a href="tutorials/06-your-own-game.html">the last lesson</a>.</p>')
    for f in source("mcp_server.py").body:
        for d in getattr(f, "decorator_list", []):
            if isinstance(d, ast.Call) and ast.unparse(d.func) == "mcp.tool":
                name = next((k.value.value for k in d.keywords if k.arg == "name"), f.name)
                body.append(f'<h3 id="tool-{name}"><code>{name}</code></h3>{doc_html(ast.get_docstring(f))}')
    return (f'<div class="docs"><aside>{"".join(toc)}</aside><article><h1>Reference</h1>'
            f'<p class="section-lead">Made from the source code at every update.</p>{"".join(body)}</article></div>')


def write(path, title, about, body, here, scripts=()):
    depth = "../" * (path.count("/"))
    sha = os.environ.get("GITHUB_SHA", "")
    built = f'version {ip.__version__}' + (f' · built from <a href="{REPO}/commit/{sha}">{sha[:7]}</a>' if sha else "")
    page = (SITE / "layout.html").read_text()
    for key, value in {
            "title": html.escape(title), "about": html.escape(about, quote=True), "built": built, "body": body,
            "scripts": "".join(f'<script src="{depth}app/{s}.js"></script>\n' for s in scripts)}.items():
        page = page.replace("{{" + key + "}}", value)
    page = page.replace(f'data-nav="{here}"', 'class="here" aria-current="page"')
    page = re.sub(r' data-nav="\w+"', "", page).replace("{{root}}", depth)
    target = OUT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page)


def build():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for name in ("style.css", "favicon.svg", "bridge.py"):
        shutil.copy(SITE / name, OUT / name)
    shutil.copytree(SITE / "app", OUT / "app")
    files = sorted(p for p in (ROOT / "interplay").iterdir()
                   if p.suffix in (".py", ".json") and p.name not in ("mcp_server.py", "__main__.py"))
    (OUT / "interplay").mkdir()
    for p in files:
        shutil.copy(p, OUT / "interplay" / p.name)
    (OUT / "interplay" / "files.json").write_text(json.dumps([p.name for p in files]))

    page = lambda name: (SITE / "pages" / name).read_text()
    write("index.html", "interplay: game theory you can check", "Solve games, see why, and find the point where "
          "behavior changes. Runs in your browser.", page("index.html"), "home")
    write("experiments.html", "Experiments · interplay", "Move a slider and watch cooperation appear or collapse.",
          page("experiments.html"), "experiments", ["runtime", "panels", "tree", "experiments"])
    write("playground.html", "Playground · interplay", "Type in your own game and solve it in the browser.",
          page("playground.html"), "playground", ["runtime", "panels", "playground"])
    write("reference.html", "Reference · interplay", "Every function, command and MCP tool.", reference(), "reference")

    info = []
    for p in lessons():
        text = p.read_text()
        title, about = re.match(r"# (.+)\n\n(.+)\n", text).groups()
        info.append((p.stem, title, about, text))
    for k, (stem, title, about, text) in enumerate(info):
        links = [f'<a class="button" href="{info[k - 1][0]}.html">← {html.escape(info[k - 1][1])}</a>' if k else "<span></span>",
                 f'<a class="button primary" href="{info[k + 1][0]}.html">{html.escape(info[k + 1][1])} →</a>'
                 if k + 1 < len(info) else '<a class="button primary" href="../experiments.html">Experiments →</a>']
        write(f"tutorials/{stem}.html", f"{title} · interplay", about,
              f'<main class="page narrow lesson"><p class="hint">Lesson {k + 1} of {len(info)}</p>{lesson_html(text)}'
              f'<div class="pager">{"".join(links)}</div></main>', "tutorials", ["runtime", "cells"])
    cards = "".join(f'<a class="card" href="tutorials/{s}.html"><span class="tag">Lesson {k}</span>'
                    f'<h3>{html.escape(t)}</h3><p>{html.escape(a)}</p></a>' for k, (s, t, a, _) in enumerate(info, 1))
    write("tutorials.html", "Tutorials · interplay", "Short lessons with code you can change and run on the page.",
          f'<main class="page"><h1 class="page-title">Tutorials</h1><p class="section-lead">Short lessons with code you can '
          f'change and run right on the page. Nothing to install.</p><div class="grid">{cards}</div></main>', "tutorials")
    (OUT / ".nojekyll").touch()


if __name__ == "__main__":
    if "--outputs" in sys.argv:
        record_outputs()
    build()
    print(f"built {OUT}")
