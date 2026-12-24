"""The website's bridge to interplay. Runs in the browser under Pyodide and, for the
tests, in ordinary Python. The page sends JSON arguments and gets JSON back: either
{"ok": result} or {"error": message}. A game is {"players", "strategies", "payoffs"}.
"""
import ast
import contextlib
import io
import json
import pprint
import sys
import traceback

import numpy as np

import interplay as ip
from interplay.output import plain
from interplay.repeated import machine
from interplay.traits import _felt
from interplay.tree import _report

MAX_CELLS = 36
trusted = False              # set by build.py and the tests, which only run our own lessons
_session = {}


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, np.generic):
        return o.item()
    return o


def _reply(fn):
    def wrapper(*args):
        try:
            return json.dumps({"ok": _plain(plain(fn(*[json.loads(a) for a in args])))})
        except (ValueError, TypeError, KeyError, RuntimeError) as error:
            return json.dumps({"error": str(error)})
    wrapper.__name__ = fn.__name__
    return wrapper


def _game(d):
    g, _ = ip.load_game(d)
    if g.n != 2:
        raise ValueError("the website handles 2-player games; use the Python package for more")
    if int(np.prod(g.shape)) > MAX_CELLS:
        raise ValueError(f"at most {MAX_CELLS} cells on the website; use the Python package for bigger games")
    return g


def _pack(g):
    return {"players": g.players, "strategies": g.strategies, "payoffs": g.U.tolist()}


@_reply
def library():
    """The built-in 2-player games small enough for the page."""
    out = {}
    for name, make in ip.library.ALL.items():
        g = make()
        if g.n == 2 and int(np.prod(g.shape)) <= MAX_CELLS:
            out[name] = {"about": (make.__doc__ or "").strip(), "game": _pack(g)}
    return out


@_reply
def solve(game):
    g = _game(game)
    strict = ip.iterated_elimination(g, "strict", "mixed")
    mu, v = ip.correlated_equilibrium(g, "CE", "welfare")
    mixed = ip.equilibria.nash_2p(g, 12)
    return {
        "pure": [g.profile_label(p) for p in ip.pure_nash(g)],
        "mixed": None if mixed is None else [
            {"plays": [{g.label(i, s): float(x[s]) for s in np.flatnonzero(x > 1e-9)} for i, x in enumerate(sigma)],
             "payoffs": g.expected_payoffs(sigma)}
            for sigma in mixed if max((x > 1e-9).sum() for x in sigma) > 1],
        "eliminated": [{"round": k, "player": c.player_name, "strategy": c.dominated, "by": c.mixture,
                        "margin": c.margin} for k, r in enumerate(strict.rounds, 1) for c in r],
        "survivors": strict.survivors, "solved": strict.solved,
        "pareto": [g.profile_label(p) for p in ip.pareto_pure(g)],
        "maxmin": [ip.maxmin(g, i)[1] for i in range(2)],
        "correlated": {"plays": [[*g.profile_label(p), float(mu[p])] for p in zip(*np.nonzero(mu > 1e-9))],
                       "payoffs": v}}


def _outline(points):
    """Convex hull of 2-D points, and the part of it nobody can improve on for free."""
    P = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in points})

    def chain(ps):
        out = []
        for p in ps:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) >= 0:
                out.pop()
            out.append(p)
        return out
    upper, lower = chain(P), chain(P[::-1])
    top = max(y for _, y in upper)
    start = max(i for i, (_, y) in enumerate(upper) if y == top)
    return upper[:-1] + lower[:-1] if len(P) > 1 else P, upper[start:]


@_reply
def bargain(game, rule, over, alpha):
    g = _game(game)
    r = ip.bargaining_solution(g, rule, alpha, over=over)
    hull, frontier = _outline(g.U.reshape(-1, 2))
    if over != "hull":
        frontier = [list(p["payoffs"].values()) for p in ip.pareto_frontier(g, over=over)]
    r.update(hull=hull, frontier=frontier,
             outcomes=[{"profile": g.profile_label(p), "payoffs": g.U[p]} for p in np.ndindex(*g.shape)])
    return r


@_reply
def traits(game, low, high):
    return ip.trait_sweep(_game(game), low, high)


@_reply
def traits_at(game, theta):
    g = _game(game)
    return {**ip.trait_equilibria(g, theta, max_support_size=10), "adjusted": _pack(ip.with_traits(g, theta))}


@_reply
def fairness(game, what, other):
    """Move envy or guilt; the other one stays fixed."""
    return ip.trait_sweep(_game(game), 0, 1.5, what=what, **{"guilt" if what == "envy" else "envy": other})


@_reply
def fairness_at(game, envy, guilt):
    g = _game(game)
    return {**ip.trait_equilibria(g, max_support_size=10, envy=envy, guilt=guilt),
            "adjusted": _pack(_felt(g, 0, None, envy, guilt))}


def _tree(name):
    return ip.library.TREES[name]()


@_reply
def tree_moves(name, what, low, high):
    return ip.tree_sweep(_tree(name), what, low, high)


@_reply
def tree_at(name, what, level):
    """One built-in tree at one trait level, as a flat list of nodes to draw."""
    tree = _tree(name).with_traits(**{what: level})
    r = _report(tree)
    eq = r["equilibria"][0]
    nodes, ends = [], {tuple(o["path"]): o["prob"] for o in eq["outcomes"]}
    for k, x in enumerate(tree.nodes):
        prob = 1.0
        if k:
            up = tree.nodes[x.parent]
            if up.player >= 0:
                said = eq["plan"][tree.players[up.player]].get(tree.infos[up.info].name, {})
                prob = said.get(x.path[-1], 0.0) if isinstance(said, dict) else float(said == x.path[-1])
            else:
                prob = up.probs[up.children.index(k)]
        nodes.append({"parent": x.parent, "player": x.player, "action": x.path[-1] if x.path else None, "prob": prob,
                      "depth": len(x.path), "reach": ends.get(x.path, 0.0), "payoffs": None if x.children else tree.material[k]})
    doubts = []
    for t in r["empty_threats"] or []:
        if "weak_point" in t and t["weak_point"] not in doubts:
            doubts.append(t["weak_point"])
    return {"players": tree.players, "nodes": nodes, "ends": eq["outcomes"], "payoffs": eq["payoffs"], "doubts": doubts,
            "count": len(r["equilibria"]), "together": [i.nodes for i in tree.infos if len(i.nodes) > 1], "odd": tree.note}


def _types(g, theta, grudge, q):
    """Generous (unless the other plays strategy number ``grudge``) or selfish."""
    out = []
    for i in range(2):
        rules = [{"when": {1 - i: grudge}, "theta": 0}] if grudge is not None and grudge < g.shape[1 - i] else []
        out.append([{"name": "generous", "theta": theta, "prob": q, "rules": rules},
                    {"name": "selfish", "theta": 0, "prob": 1 - q}])
    return out


@_reply
def trust(game, theta, grudge):
    g = _game(game)
    return ip.belief_sweep(ip.unknown_traits(g, _types(g, theta, grudge, 0.5)), "generous")


@_reply
def patience(game, strategy, target, punishment, rounds):
    g = _game(game)
    return {"sweep": ip.patience_sweep(g, strategy, target, punishment, rounds),
            "critical": ip.critical_discount(g, target)[0]}


@_reply
def patience_at(game, strategy, target, punishment, rounds, delta):
    return ip.repeated_strategies(_game(game), strategy, target, delta, punishment, rounds)


@_reply
def opponent_move(game, strategy, target, punishment, history):
    """What player 2 plays next if they follow ``strategy`` (all profiles as indices)."""
    g = _game(game)
    m, q = machine(g, 1, strategy, tuple(target), tuple(punishment)), 0
    for a, b in history:
        q = int(m.step[q, a * g.shape[1] + b])
    return int(m.play[q])


@_reply
def advise(game, target, punishment, history, delta):
    return ip.best_reply(_game(game), 1, history, target, delta, punishment=punishment)


# ------------------------------------------------------------------ code cells
def run(code, fresh=False):
    """Run a tutorial cell in the shared session, notebook style: printed text, then the
    value of a final expression. Returns {"output", "failed"} as JSON.

    This executes arbitrary code. In the browser it can only touch the visitor's own page;
    on a server it would hand over the machine, so it refuses to run anywhere else."""
    if sys.platform != "emscripten" and not trusted:
        raise RuntimeError("bridge.run executes arbitrary code and only works in the browser")
    if fresh or not _session:
        _session.clear()
        _session.update(__name__="__main__")
    out, failed = io.StringIO(), False
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            tree = ast.parse(code, "<cell>")
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, "<cell>", "exec"), _session)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), _session)
                if value is not None:
                    pprint.pp(_plain(value), width=88)
        except BaseException as error:             # the reader's code: show anything it raises
            failed = True
            frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == "<cell>"]
            line = f" (line {frames[-1].lineno})" if frames else ""
            print(f"{type(error).__name__}{line}: {error}")
    return json.dumps({"output": out.getvalue().rstrip(), "failed": failed})
