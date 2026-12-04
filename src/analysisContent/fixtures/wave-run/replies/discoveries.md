### What the run found

The best version is **V2**, with a validation RMSE of 0.4; the first version **V1** had 0.9. Both versions advance the state by multiplying it with a decay factor per step. **V2** differs from its parent **V1** in one point: its factor is set by the fit step from the training split (0.85) instead of being fixed at 1.

Changes that moved the score:

- **V2** fitted the decay factor: 0.9 to 0.4.

Tried without improvement: one attempt from **V1** was rejected because its rollout was not finite.

Limits: all scores are validation scores that the search saw during selection; no test score is stated here. The run does not record the units of the state.

### PLAIN SUMMARY OF THE SEARCH

The search looks for a short program that predicts how a fading pattern on a grid changes from one moment to the next. The first program shrank the pattern by a fixed amount at every step. The best program keeps the same rule but learns the amount of shrinking from the recorded past, and it follows the recordings much more closely. One other attempt was dropped because its prediction grew without limit.
