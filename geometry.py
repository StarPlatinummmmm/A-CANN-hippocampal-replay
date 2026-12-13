"""Periodic navigation cues and torus displacements for the replay protocols."""

import numpy as np
from canns.task.tracking import CustomTracking1D
from canns_lib.spatial import Environment


def minimum_image(displacements, period=2 * np.pi):
    """Map displacement vectors to [-period/2, period/2) on each periodic axis.

    Input shape is (..., dimension), dimension 1 or 2. Shift the displacement
    origin to the centre of an environment with bounds [0, period), wrap it
    using canns-lib and undo the translation. The native API accepts one point
    per call. This function preserves the input shape, including empty batches.
    """
    values = np.asarray(displacements, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] not in (1, 2):
        raise ValueError("Expected 1D or 2D displacement vectors on the final axis.")
    if not np.isfinite(values).all() or not np.isfinite(period) or period <= 0:
        raise ValueError(
            "A positive finite period and finite displacements are required."
        )
    dim = values.shape[-1]
    environment = Environment(
        dimensionality=f"{dim}D", boundary_conditions="periodic", scale=period
    )
    shifted = values.reshape(-1, dim) + period / 2
    wrapped = np.empty_like(shifted)
    for i, point in enumerate(shifted):
        wrapped[i] = environment.apply_boundary_conditions(point)
    return (wrapped - period / 2).reshape(values.shape)


def linear_cue(initial, speed, dt, count):
    """Sample a constant-speed periodic track at t=0 and subsequent ticks."""
    from canns_lib.spatial import Agent

    track = Environment(
        dimensionality="1D", scale=2 * np.pi, boundary_conditions="periodic"
    )
    # The protocol uses rad/ms, while the agent clock runs in seconds.
    velocity = speed * 1000
    animal = Agent(
        track,
        init_pos=[initial + np.pi],
        init_vel=[velocity],
        rng_seed=0,
        params={
            "dt": dt / 1000,
            "speed_mean": velocity,
            "speed_std": 0.0,
            "save_history": False,
        },
    )
    path = np.empty(count)
    path[0] = animal.pos[0] - np.pi
    for i in range(1, count):
        animal.update()
        path[i] = animal.pos[0] - np.pi
    return path


class RingTracking(CustomTracking1D):
    """Build a periodic track and its population stimulus once per protocol."""

    def __init__(self, ring, initial, speed, dt, count):
        self.speed = speed
        super().__init__(config={
            "cann_instance": ring,
            "Iext": [initial],
            "duration": [count * dt],
            "time_step": dt,
        })
        # Integer samples include t=0 and exclude the endpoint.
        self.total_steps = count
        self.run_steps = np.arange(count) * dt
        self.Iext_sequence = self._make_Iext_sequence()

    @property
    def positions(self):
        return self.Iext_sequence[:, 0]

    def _make_Iext_sequence(self):
        return linear_cue(self.Iext[0], self.speed, self.time_step, self.total_steps)[:, None]

    def get_data(self, progress_bar=False):
        # ReplayRing accepts all positions at once, avoiding a call per tick.
        self.data = np.asarray(self.get_stimulus_by_pos(self.Iext_sequence))


def field_blocks(trace):
    """Average the first 49 ten-millisecond windows on a continuous torus path."""
    continuous = np.unwrap(trace[:4900], axis=0)
    return continuous.reshape(49, 100, 2).mean(axis=1)
