"""
Reinforcement Learning module for the F1-SIS Decision Engine.
"""

from .reward import StrategyRewardCalculator, F1_POINTS_MAP
from .dqn import (
    CandidateConditionedQNetwork,
    DuelingCandidateConditionedQNetwork,
    RLDecisionPolicy,
)
from .replay_buffer import (
    VariableCandidateReplayBuffer,
    PrioritizedVariableCandidateReplayBuffer,
    SumTree,
)
from .opponent_policy import ReactiveOpponentPolicy, create_random_opponent_policies
from .curriculum import CurriculumScheduler

_LAZY_IMPORTS = {
    "F1StrategyEnv": (".environment", "F1StrategyEnv"),
    "DQNTrainer": (".trainer", "DQNTrainer"),
}


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        import importlib
        mod_path, attr = _LAZY_IMPORTS[name]
        mod = importlib.import_module(mod_path, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "StrategyRewardCalculator",
    "F1_POINTS_MAP",
    "CandidateConditionedQNetwork",
    "DuelingCandidateConditionedQNetwork",
    "RLDecisionPolicy",
    "VariableCandidateReplayBuffer",
    "PrioritizedVariableCandidateReplayBuffer",
    "SumTree",
    "F1StrategyEnv",
    "DQNTrainer",
    "ReactiveOpponentPolicy",
    "create_random_opponent_policies",
    "CurriculumScheduler",
]
