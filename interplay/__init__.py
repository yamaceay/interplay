"""interplay -- a certificate-producing game theory toolkit for finite games.

The organising idea ("deviation ansatz"): every concept is a quantified linear
statement about deviation gains D_i[a->b](s_-i) = u_i(b, s_-i) - u_i(a, s_-i).
See deviation.py for the table.
"""
from .game import Game
from .dominance import (check_dominated, dominated_strategies, dominance_margin,
                        best_response_witness, iterated_elimination, elimination_graph,
                        strategy_report)
from .equilibria import (pure_nash, support_enumeration, correlated_equilibrium, maxmin,
                         nash_gap, joint_gaps, pareto_pure, stackelberg, ce_polytope)
from .dynamics import regret_matching, fictitious_play, replicator, logit_qre, qre_path
from .sensitivity import elicitation_targets, questions, robust_vs_nominal
from .tradeoff import pareto_tradeoff, pareto_frontier
from .bargaining import bargaining_solution
from .traits import with_traits, trait_equilibria, trait_sweep
from .bayesian import BayesianGame, unknown_traits, bayes_nash, belief_sweep, normal_form
from .repeated import (critical_discount, folk_theorem, patience_sweep, repeated_strategies,
                       learn_strategy, strategy_network)
from .reply import best_reply
from .spec import load_game, spec_to_game, game_to_spec, SpecError
from .ranges import possible_play
from .tree import GameTree, empty_threats, load_tree, subgame_perfect, tree_sweep
from .sequence import solve_zero_sum
from .counterfactual import cfr
from .mediator import learn_mediator, mediator
from .mistakes import trembling_hand
from .analyze import analyze, to_markdown
from . import library

__version__ = "0.11.0"

__all__ = [n for n in dir() if not n.startswith("_")]
