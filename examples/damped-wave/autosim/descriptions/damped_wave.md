# damped_wave: damped travelling wave (template dataset)

Synthetic data for the application template. Each trajectory is one field `displacement` on a
periodic grid of 4 rows by 16 columns (domain length 1 in x), sampled every 0.1 time units. A wave
pattern moves along x and its amplitude decays over time.

Two scalars are given per trajectory, `damping` and `speed`, in this order. The input window holds
4 frames; the forecast horizon is 8 frames.
