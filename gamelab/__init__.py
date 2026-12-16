"""gamelab -- a small, certificate-producing toolkit for finite games.

The organising idea ("deviation ansatz"): every concept is a quantified linear
statement about deviation gains D_i[a->b](s_-i) = u_i(b, s_-i) - u_i(a, s_-i).
See deviation.py for the table.
"""
from .game import Game
from .dominance import (check_dominated, dominated_strategies, dominance_margin,
                        best_response_witness, iterated_elimination, elimination_graph,
                        strategy_report)
from .equilibria import (pure_nash, support_enumeration, correlated_equilibrium, maxmin,
                         nash_gap, joint_gaps, pareto_pure, stackelberg)
from .dynamics import regret_matching, fictitious_play, replicator, logit_qre, qre_path
from .elicit import elicitation_targets, questions, robust_vs_nominal
from .analyze import analyze, to_markdown
from . import library

__all__ = [n for n in dir() if not n.startswith("_")]
