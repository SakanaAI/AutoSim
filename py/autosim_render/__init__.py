"""AutoSim post-hoc visualization data plane (FIXED framework code).

Unlike the generic eval runner, this module's rollout / error / animation logic
is a fixed part of the framework (not KB-evolved). It loads a dataset's real
data via the dataset's access code, rolls a model's ``rollout`` forward
autoregressively, computes per-step RMSE, and (optionally) renders a comparison
animation.
"""
