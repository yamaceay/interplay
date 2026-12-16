"""CLI:  python -m gamelab analyze GAME.json [--json]
        python -m gamelab demo NAME            (NAME from gamelab.library, or 'list')
        python -m gamelab random 3 3 [--seed 1]
"""
import argparse
import json
import sys

import numpy as np

from . import library
from .analyze import analyze, to_markdown
from .game import Game


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def main(argv=None):
    p = argparse.ArgumentParser(prog="gamelab")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze"); a.add_argument("path"); a.add_argument("--json", action="store_true")
    d = sub.add_parser("demo"); d.add_argument("name"); d.add_argument("--json", action="store_true")
    r = sub.add_parser("random"); r.add_argument("shape", type=int, nargs="+")
    r.add_argument("--seed", type=int); r.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "demo" and args.name == "list":
        print("\n".join(f"{k}: {(v.__doc__ or '').strip()}" for k, v in library.ALL.items()))
        return
    game = (Game.load(args.path) if args.cmd == "analyze"
            else library.ALL[args.name]() if args.cmd == "demo"
            else Game.random(args.shape, seed=args.seed))
    rep = analyze(game)
    if args.json:
        json.dump(rep, sys.stdout, indent=2, default=_default)
    else:
        print(str(game) + "\n")
        print(to_markdown(rep))


if __name__ == "__main__":
    main()
