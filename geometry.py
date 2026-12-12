"""Minimum-image displacements in square tori using canns-lib's Rust spatial backend."""

import numpy as np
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


def field_blocks(trace):
    """Average the first 49 ten-millisecond windows on a continuous torus path."""
    continuous = np.unwrap(trace[:4900], axis=0)
    return continuous.reshape(49, 100, 2).mean(axis=1)
