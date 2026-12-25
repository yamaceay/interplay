"""The website: its Python bridge, its tutorials and its links. site/check.py tests it in a browser."""
import html
import json
import pathlib
import re
import sys
from html.parser import HTMLParser

import pytest

pytest.importorskip("markdown", reason="the website is built with the dev dependencies")

import interplay as ip  # noqa: E402

SITE = pathlib.Path(__file__).resolve().parent.parent / "site"
sys.path.insert(0, str(SITE))
import bridge  # noqa: E402
import build  # noqa: E402


@pytest.fixture(autouse=True)
def our_own_code(monkeypatch):
    monkeypatch.setattr(bridge, "trusted", True)

CAFES = {"players": ["Ada", "Ben"], "strategies": [["Premium", "Discount"]] * 2,
         "payoffs": [[[6, 6], [2, 7]], [[7, 2], [3, 3]]]}
PD = {"players": ["You", "Them"], "strategies": [["Cooperate", "Defect"]] * 2,
      "payoffs": [[[3, 3], [0, 5]], [[5, 0], [1, 1]]]}
C, D = [0, 0], [1, 1]


def call(name, *args):
    r = json.loads(getattr(bridge, name)(*map(json.dumps, args)))
    assert "error" not in r, r
    return r["ok"]


def test_solve():
    r = call("solve", CAFES)
    assert r["pure"] == [["Discount", "Discount"]]
    assert {(c["player"], c["strategy"]) for c in r["eliminated"]} == {("Ada", "Premium"), ("Ben", "Premium")}
    assert r["maxmin"] == pytest.approx([3, 3])


def test_kindness_threshold():
    # Ada prefers Premium when 6 + 6t > 7 + 2t and 2 + 7t > 3 + 3t: both flip at t = 1/4
    first, second = call("traits", CAFES, -1, 1.5)["segments"]
    assert first["to"] == pytest.approx(0.25)
    assert second["pure_nash"] == [["Premium", "Premium"]]
    assert call("traits_at", CAFES, 0.5)["adjusted"]["payoffs"][0][0] == pytest.approx([9, 9])


def test_trust_threshold():
    # generous (0.8, but not towards a defector): q(3 + 2.4) + 0 > q(5) + (1 - q), so q > 5/7
    assert call("trust", PD, 0.8, 1)["thresholds"] == pytest.approx([5 / 7])
    assert call("trust", PD, 0.8, None)["thresholds"] == []


def test_patience():
    r = call("patience", PD, "tit_for_tat", C, D, None)
    assert r["critical"]["necessary"] == pytest.approx(0.5)
    assert [s["nash"] for s in r["sweep"]["segments"]] == [False, True]
    at = call("patience_at", PD, "grim_trigger", C, D, None, 0.6)
    assert at["nash"] and at["subgame_perfect"]


@pytest.mark.parametrize("name, after_defection, later", [
    ("tit_for_tat", 1, 0), ("grim_trigger", 1, 1), ("always_target", 0, 0), ("always_punishment", 1, 1),
    ("win_stay_lose_shift", 1, 1)])
def test_hidden_opponent(name, after_defection, later):
    history, mine = [], [0, 1, 0, 0]
    for a in mine:
        history.append([a, call("opponent_move", PD, name, C, D, history)])
    assert [b for _, b in history][2:] == [after_defection, later]
    beliefs = call("advise", PD, C, D, history, 0.9)["beliefs"]
    assert sum(beliefs.values()) == pytest.approx(1)
    assert beliefs[name] == pytest.approx(max(beliefs.values()))


def test_trees():
    at = call("tree_at", "ultimatum", "envy", 0)
    assert at["ends"][0]["path"] == ["Greedy", "Accept"] and "Refuse" in [d["says"] for d in at["doubts"]]
    assert call("tree_at", "ultimatum", "envy", 0.5)["ends"][0]["path"] == ["Fair", "Accept"]
    for name in ("ultimatum", "entry", "centipede", "poker"):             # the ones the page offers
        at = call("tree_at", name, "guilt", 0.3)
        assert sum(x["reach"] for x in at["nodes"]) == pytest.approx(1)
        for k, x in enumerate(at["nodes"]):
            if not x["payoffs"]:
                assert sum(y["prob"] for y in at["nodes"] if y["parent"] == k) == pytest.approx(1)
    assert call("tree_moves", "centipede", "theta", -1, 1)["thresholds"] == pytest.approx([0.5])


def test_bargain():
    r = call("bargain", CAFES, "nash", "hull", 0.5)
    assert r["payoffs"] == pytest.approx({"Ada": 6, "Ben": 6}, abs=1e-5)
    assert len(r["outcomes"]) == 4 and len(r["hull"]) == 4


def test_library_games_all_work():
    games = call("library")
    assert "prisoners_dilemma" in games
    for g in games.values():
        call("solve", g["game"])
        call("traits", g["game"], -1, 1.5)


def test_mistakes_become_messages():
    big = {"players": ["a", "b"], "strategies": [[str(i) for i in range(7)]] * 2, "payoffs": [[[0, 0]] * 7] * 7}
    assert "36" in json.loads(bridge.solve(json.dumps(big)))["error"]
    r = json.loads(bridge.run("1/0", True))
    assert r["failed"] and "ZeroDivisionError" in r["output"]


@pytest.mark.parametrize("path", build.lessons(), ids=lambda p: p.stem)
def test_tutorial_outputs(path):
    """If this fails after a deliberate change: python site/build.py --outputs, then read the diff."""
    cells = build.CELL.findall(path.read_text())
    assert cells
    for k, (code, recorded) in enumerate(cells):
        r = json.loads(bridge.run(code, k == 0))
        assert not r["failed"], r["output"]
        assert r["output"].rstrip("\n") == recorded.rstrip("\n")


class Links(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids, self.links = [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        self.links += [attrs[k] for k in ("href", "src") if attrs.get(k)]


def test_build(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "OUT", tmp_path / "out")
    monkeypatch.setenv("GITHUB_SHA", "abcdef1234567890")
    build.build()
    pages = {p.resolve(): Links(p.read_text()) for p in build.OUT.rglob("*.html")}
    assert len(pages) == 5 + len(build.lessons())
    for path, page in pages.items():
        text = path.read_text()
        assert "{{" not in text and "abcdef1</a>" in text
        assert len(page.ids) == len(set(page.ids)), path.name
        for link in page.links:
            if re.match(r"https?:", link):
                continue
            file, _, anchor = link.partition("#")
            target = (path.parent / file).resolve() if file else path
            assert target.exists(), f"{path.name} -> {link}"
            if anchor:
                assert html.unescape(anchor) in pages[target].ids, f"{path.name} -> {link}"
    ref = (build.OUT / "reference.html").read_text()
    for name in ip.__all__:
        if getattr(getattr(ip, name), "__module__", "").startswith("interplay."):
            assert f'id="{name}"' in ref
    for name in json.loads((build.OUT / "interplay" / "files.json").read_text()):
        assert (build.OUT / "interplay" / name).read_bytes() == (SITE.parent / "interplay" / name).read_bytes()


def test_code_only_runs_where_it_is_safe(monkeypatch):
    monkeypatch.setattr(bridge, "trusted", False)
    with pytest.raises(RuntimeError, match="only works in the browser"):
        bridge.run("print('hello')", True)
