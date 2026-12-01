### What the run found

The best version is **s002**, with a validation RMSE of 0.4; the first version **s001** had 0.9. Both versions advance the state by multiplying it with a decay factor per step. **s002** differs from its parent **s001** in one point: its factor is set by the fit step from the training split (0.85) instead of being fixed at 1.

Changes that moved the score:

- **s002** fitted the decay factor: 0.9 to 0.4.

Tried without improvement: one attempt from **s001** was rejected because its rollout was not finite.

Limits: all scores are validation scores that the search saw during selection; no test score is stated here. The run does not record the units of the state.
