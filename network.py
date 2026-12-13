"""Periodic CANNs with the stochastic inputs used by Ji, Chu, Dong et al."""

import brainpy.math as bm
import jax.numpy as jnp
import numpy as np
from canns.models.basic import CANN1D_SFA, CANN2D_SFA
from canns.models.basic.accel import CirculantFFTIrec2D

DT = 0.1
N = 128
WIDTH = 0.4
TAU_V = 48.0


class ReplayRing(CANN1D_SFA):
    def make_conn(self):
        # One site per angle on the periodic lattice, with no duplicate seam.
        self.x = bm.linspace(-bm.pi, bm.pi, N, endpoint=False)
        return super().make_conn()

    def __init__(self, tau=1.0):
        # k and J0 in cann.py were calibrated for 512 sites.
        super().__init__(
            num=N,
            tau=tau,
            tau_v=tau * TAU_V,
            a=WIDTH,
            A=1.0,
            k=5 * 512 / N,
            J0=512 / N,
            m=0.0,
            accl_mode="fft",
        )
        self.phase = bm.exp(1j * self.x)
        self.integrate = bm.jit(self.integrate)

    def advance(self, drive, gain, adaptation_noise):
        # CANNs handles divisive normalization, recurrence and the membrane update.
        # With m=0 the base step supplies V decay. The published ring drives
        # V from incoming U, then rectifies the updated membrane potential.
        incoming = self.u.value
        super().update(drive)
        # TAU_V is the fixed ratio τᵥ/τ = 48. self.tau_v is the decay time in ms.
        m = gain / TAU_V
        self.v.value += (m * DT / self.tau_v + adaptation_noise) * incoming
        self.u.value = bm.maximum(self.u.value, 0.0)
        power = self.u.value**2
        self.r.value = power / (1.0 + self.k * bm.sum(power))

    def simulate(self, position, strength, gain, rng, **noise):
        """Generate a cue from arbitrary positions and run one trial."""
        profile = np.asarray(self.get_stimulus_by_pos(bm.asarray(position[:, None])))
        return self.simulate_profile(profile, strength, gain, rng, **noise)

    def simulate_profile(
        self, profile, strength, gain, rng, *,
        sigma_u=0.0, sigma_m=0.0, cue_noise=0.0, modulation=0.0,
    ):
        """Reuse the spatial profile and draw independent noise for each trial."""
        shape = (len(strength), N)

        def noise():
            return rng.standard_normal(shape, dtype=np.float32)

        cue = profile * np.asarray(strength, np.float32)[:, None]
        cue += np.asarray(cue_noise, dtype=np.float32).reshape(-1, 1) * noise()
        cue += np.asarray(modulation, dtype=np.float32).reshape(-1, 1)
        # A current injected before Euler integration is multiplied by dt/tau.
        drive = cue + np.float32(sigma_u * np.sqrt(self.tau / DT)) * noise()
        multiplicative = np.float32(sigma_m * np.sqrt(DT / self.tau_v)) * noise()
        return tuple(
            np.asarray(x) for x in self.integrate(drive, multiplicative, gain, cue)
        )

    def drift_centers(self, drive, gains):
        """Fig. 2 uses the same noisy cue for every gain and no adaptation noise."""
        @bm.jit
        def scan(currents, gain):
            self.u[:] = 0.0
            self.v[:] = 0.0

            def step(current):
                self.advance(current, gain, 0.0)
                return bm.angle(bm.sum(self.r.value * self.phase))

            return bm.for_loop(step, currents)

        currents = bm.asarray(drive)
        for gain in gains:
            yield np.asarray(scan(currents, float(gain)))

    def integrate(self, drive, multiplicative, gain, cue):
        self.u[:] = 0.0
        self.v[:] = 0.0

        def step(current, noise):
            self.advance(current, gain, noise)
            return self.r.value, bm.angle(bm.sum(self.r.value * self.phase))

        rates, center = bm.for_loop(step, (drive, multiplicative))
        return rates, center, bm.angle(cue @ self.phase)


class ReplayField(CANN2D_SFA):
    """100 × 100 torus. The 2D implementation uses the new U to update V."""

    def make_conn(self):
        self.x = bm.linspace(-bm.pi, bm.pi, self.length, endpoint=False)
        # A single translated column specifies the full block-circulant operator.
        d = bm.arange(self.length) * self.dx
        d = bm.minimum(d, self.z_range - d)
        return (
            self.J0
            * bm.exp(-0.5 * (d[:, None] ** 2 + d[None, :] ** 2) / self.a**2)
            / (bm.sqrt(2 * bm.pi) * self.a)
        )

    def __init__(self, mu, gamma, *, tau_v=20.0, sigma_u=2.0):
        super().__init__(
            length=100,
            tau=1.0,
            tau_v=tau_v,
            k=0.1,
            a=0.2,
            A=10.0,
            J0=4.0,
            m=(1 - mu) / tau_v,
        )
        self.irec_backend = CirculantFFTIrec2D(jnp.fft.fft2(self.conn_mat), self.length)
        self.sigma_m = 2 * np.sqrt(np.pi) * self.m * self.a * gamma
        self.sigma_u = sigma_u
        self.cue = self.get_stimulus_by_pos([0.0, 0.0])
        self.phase = bm.exp(1j * self.x)
        self.integrate = bm.jit(self.integrate)

    def step(self, i):
        drive = (i < 20) * self.cue + self.sigma_u / np.sqrt(DT) * bm.random.randn(
            *self.r.shape
        )
        super().update(drive)
        self.v.value += (
            self.sigma_m
            * np.sqrt(DT / self.tau_v)
            * self.u.value
            * bm.random.randn(*self.r.shape)
        )
        # TwoD_fun.py decodes the rates entering the update.
        return bm.stack(
            [bm.angle(bm.sum(self.r.value, axis=k) @ self.phase) for k in (0, 1)]
        )

    def integrate(self, clock):
        self.u[:] = 0.0
        self.v[:] = 0.0
        return bm.for_loop(self.step, clock)

    def trace(self, seed, steps=5020):
        bm.random.seed(seed)
        return np.asarray(self.integrate(bm.arange(steps)))
