# The persistence control: every step repeats the last input frame. `autosim evaluate --program`
# scores it to check the installation and the data; a program the search writes has to do better.
import numpy as np


def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    last = np.asarray(initial_window, dtype=np.float64)[-1]
    return np.stack([last] * int(n_steps), axis=0)
