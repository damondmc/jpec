"""Reference signals the test suite runs against."""

import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from jpec.constant import ARC_PAD_BINS, DAY
from jpec.detector.doppler import doppler_corrected_power, solar_roemer_delay
from jpec.engine.transform import (
    data_harmonics,
    modulation_grid,
    modulation_spectrum,
)
from jpec.params import Parameters
from jpec.stat.matched_filter import statistic_over_phase
from jpec.waveform.harmonics import (
    harmonic_count,
    template_harmonics,
    theta_sample_count,
)
from jpec.waveform.plane import arc_bin_offsets
from jpec.waveform.track import frequency_offset
from jpec.waveform.window import Window


@dataclass(frozen=True)
class Case:
    """A point together with the SFT length it is meant to be observed at."""

    name: str
    parameters: Parameters
    tsft: float
    window: Window = Window()  # the window the SFTs are taken to have been made with

    @property
    def modulation_depth_bins(self) -> float:
        """Half-width of the arc [bins]."""
        return float(self.parameters.modulation_depth_bins(self.tsft))

    @property
    def smearing(self) -> float:
        """Frequency drift within one SFT [bins]."""
        return float(
            self.parameters.modulation_depth * self.parameters.omega * self.tsft**2
        )

    @property
    def smearing_limit(self) -> float:
        """Largest modulation_depth_bins an SFT of this length can resolve [bins]."""
        return math.sqrt(float(self.parameters.f0) * float(self.parameters.ap))


CASES = [
    Case(
        "shallow",
        Parameters(
            f0=100.0, ap=5.0, period=15.0 * DAY, phi_b=0.0, alpha=0.0, delta=0.0
        ),
        tsft=1800.0,
    ),
    Case(
        "nominal",
        Parameters(
            f0=150.0, ap=6.6, period=9.0 * DAY, phi_b=2.3248, alpha=0.0, delta=0.0
        ),
        tsft=1800.0,
    ),
    Case(
        "deep",
        Parameters(
            f0=350.0, ap=15.0, period=7.0 * DAY, phi_b=6.1, alpha=0.0, delta=0.0
        ),
        tsft=1024.0,
    ),
]


def orbit_offset(point, times):
    """The point's frequency offset from f0 at each time, the orbit alone [Hz]."""
    return frequency_offset(
        times,
        modulation_depth=point.modulation_depth,
        omega=point.omega,
        phi_b=point.phi_b,
    )


def search_template_harmonics(modulation_depth_bins, window, *, bin_offsets=None):
    """`tau[j, k]` on the phase grid and harmonic count a modulation depth needs."""
    j_max = harmonic_count(modulation_depth_bins)
    if bin_offsets is None:
        bin_offsets = arc_bin_offsets(modulation_depth_bins, pad_bins=ARC_PAD_BINS)
    return template_harmonics(
        bin_offsets,
        modulation_depth_bins=modulation_depth_bins,
        n_theta=theta_sample_count(j_max),
        j_max=j_max,
        window=window,
    )


def harmonic_transform(plane):
    """Reference harmonics of a plane on uniform phases: its mean-normalized rfft."""
    return jnp.fft.rfft(plane, axis=0) / plane.shape[0]


def harmonic_overlap(data_harmonics, template_harmonics):
    """One template's `c[j] = sum_k conj(tau[j, k]) F[j, k] / ||tau||`."""
    norm = jnp.sqrt(jnp.sum(jnp.abs(template_harmonics) ** 2))
    overlap = jnp.einsum("jk,jk->j", jnp.conj(template_harmonics), data_harmonics)
    return overlap / norm


def max_over_phase(data_harmonics, template_harmonics, *, n_phi):
    """One template's statistic maximized over orbital phase, and the phase index."""
    coefficients = harmonic_overlap(data_harmonics, template_harmonics)
    statistic = statistic_over_phase(coefficients, n_phi=n_phi)
    phase_idx = jnp.argmax(statistic)
    return statistic[phase_idx], phase_idx


def direct_data_harmonics(power, barycenter_times, omega, j_max):
    """Reference `F[j, k]` of each period, the direct sum over the SFTs in float64."""
    harmonics = np.arange(1, j_max + 1)
    phase = np.mod(
        np.asarray(omega)[:, None] * np.asarray(barycenter_times)[None, :], 2.0 * np.pi
    )
    basis = np.exp(-1j * harmonics[None, :, None] * phase[:, None, :])
    power = np.asarray(power, dtype=np.float64)
    exact = basis @ power / power.shape[0]
    return exact


def data_harmonics_at(power, times, *, omega, delays, j_max):
    """`F[j, k]` at one period, through the modulation spectrum as the search does."""
    delays = np.asarray(delays, dtype=np.float64)
    grid = modulation_grid(
        times=np.asarray(times),
        omega=np.array([[float(omega)]]),
        j_max=j_max,
    )
    # one sky point at one Doppler reference
    spectrum = modulation_spectrum(
        weighted_excess_power=jnp.asarray(power)[None, None],
        solar_roemer_delays=jnp.asarray(delays)[None],
        grid_idxs=grid.grid_idxs,
        grid_fractions=grid.grid_fractions,
        grid_correction=grid.grid_correction,
        time_step=grid.time_step,
        n_fft=grid.n_fft,
        n_nu=grid.n_nu,
    )
    harmonics = data_harmonics(
        spectrum=spectrum,
        nu_idxs=grid.nu_idxs,
        nu_weights=grid.nu_weights,
        factors=grid.factors,
        omega2_class=0,
        period_start_idx=0,
        period_batch_size=1,
        j_max=j_max,
    )[0, 0, 0]
    return harmonics


def search_data_harmonics(
    sft, point, *, floor, velocity, times, half_width_bins, j_max
):
    """Data `F[j, k]` at a point via the search loop, and its bin offsets from f0."""
    f0 = float(point.f0)
    sft_power = doppler_corrected_power(
        [jnp.fft.ifft(jnp.asarray(sft.sft_data), axis=-1)],
        floor=[floor],
        velocity_per_detector=[jnp.asarray(velocity)],
        tsft=sft.tsft,
        alpha=float(point.alpha),
        delta=float(point.delta),
        doppler_reference=f0,
    )
    frequencies = sft.freq_low + np.arange(sft.sft_data.shape[1]) / sft.tsft
    bin_offsets = (frequencies - f0) * sft.tsft  # differenced in Hz, so f0 lands on 0
    centre_idx = int(np.argmin(np.abs(bin_offsets)))
    assert half_width_bins <= centre_idx < bin_offsets.size - half_width_bins
    kept_bin_idxs = slice(
        centre_idx - half_width_bins, centre_idx + half_width_bins + 1
    )
    delay = solar_roemer_delay(
        jnp.asarray(sft.position),
        alpha=jnp.array([float(point.alpha)]),
        delta=jnp.array([float(point.delta)]),
    )[0]
    window_data_harmonics = data_harmonics_at(
        sft_power[:, kept_bin_idxs],
        times,
        omega=point.omega,
        delays=delay,
        j_max=j_max,
    )
    return window_data_harmonics, bin_offsets[kept_bin_idxs]
