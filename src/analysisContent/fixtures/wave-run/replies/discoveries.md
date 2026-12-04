The best version is V2, which multiplies the state by a decay factor that the fit step sets from the training split instead of fixing it.

- V1: **fixed decay factor** multiplies the state at every step.
- V2 (from V1): **fitted decay factor**, 0.85 per step from the training split; it improved on its parent.
- Dead end: an **explicit growth term** tried from V1 was rejected because its rollout was not finite.

### PLAIN SUMMARY OF THE SEARCH

The search looks for a short program that predicts how a fading pattern on a grid changes from one moment to the next. The best program learns how fast the pattern fades from the recorded past and follows the recordings much more closely than a fixed rate.
