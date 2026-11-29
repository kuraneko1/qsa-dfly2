"""GQA-native DFly2 speculative decoding drafter for Qwen3.8-27B QSA."""

from .model import DFly2Config, DFly2Drafter, lk_dpace_loss

__all__ = ["DFly2Config", "DFly2Drafter", "lk_dpace_loss"]
