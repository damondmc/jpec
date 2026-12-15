"""The transform: each trial period's data harmonics, read from one modulation spectrum.

    X[k](nu) = sum_n P[n, k] exp(-2 pi i nu tau_n),
    F[j, k] = X[k](j omega / (2 pi)) / n_sft,

with `P[n, k]` the power of SFT `n` in bin `k`, `tau_n` its midpoint in barycenter time
and `nu` the modulation frequency.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float, Int

from jpec.constant import R_MAX

# cells of the time grid each SFT is spread over, and FFT frequencies each modulation
# frequency is read from
KERNEL_WIDTH = 6
# grid points per Nyquist interval, in time and in frequency
OVERSAMPLING = 2.0
# the kernel is exp(beta (sqrt(1 - x^2) - 1)) with
# beta = KERNEL_SHAPE pi KERNEL_WIDTH (1 - 1 / (2 OVERSAMPLING))
KERNEL_SHAPE = 0.975
# Gauss-Legendre nodes the kernel's spectrum is integrated with
N_QUADRATURE_NODES = 64


class ModulationGrid(NamedTuple):
    """Where the SFTs sit on the time grid and where each (period, harmonic) reads.

    Attributes:
        time_step: Cell length of the time grid [s].
        n_fft: Number of cells of the time grid.
        n_nu: Number of FFT frequencies kept, from zero.
        grid_idxs: Whole part of each SFT midpoint in cells from the grid's centre.
        grid_fractions: The rest of each SFT midpoint [cells].
        grid_correction: Factor on each cell of the grid before the FFT.
        nu_idxs: First FFT frequency each (period, harmonic) reads, per omega^2 class.
        nu_weights: Kernel weight on each of the frequencies it reads.
        nu_correction: Factor on each (period, harmonic) after the reading.
    """

    time_step: float
    n_fft: int
    n_nu: int
    grid_idxs: Int[Array, " n_sft"]
    grid_fractions: Float[Array, " n_sft"]
    grid_correction: Float[Array, " n_fft"]
    nu_idxs: Int[Array, "n_class n_period n_harmonic"]
    nu_weights: Float[Array, "n_class n_period n_harmonic kernel_width"]
    nu_correction: Complex[Array, "n_class n_period n_harmonic"]


def kernel(offsets: Float[Array, "..."]) -> Float[Array, "..."]:
    """The spreading kernel at distances from its centre, zero outside its support.

    Args:
        offsets: Distance from the kernel's centre [cells].

    Returns:
        `exp(beta (sqrt(1 - x^2) - 1))` at `x = 2 offsets / KERNEL_WIDTH`.
    """
    beta = KERNEL_SHAPE * np.pi * KERNEL_WIDTH * (1.0 - 0.5 / OVERSAMPLING)
    x = 2.0 * offsets / KERNEL_WIDTH
    inside = jnp.abs(x) < 1.0
    root = jnp.sqrt(jnp.where(inside, 1.0 - x**2, 0.0))
    values = jnp.where(inside, jnp.exp(beta * (root - 1.0)), 0.0)
    return values


def kernel_spectrum(wavenumbers: Float[np.ndarray, "..."]) -> Float[np.ndarray, "..."]:
    """Fourier transform of the spreading kernel.

    Args:
        wavenumbers: Angular wavenumber [rad per cell].

    Returns:
        The integral of `kernel(u) cos(wavenumber u)` over the kernel's support.
    """
    nodes, node_weights = np.polynomial.legendre.leggauss(N_QUADRATURE_NODES)
    offsets = 0.5 * KERNEL_WIDTH * nodes
    node_values = np.asarray(kernel(jnp.asarray(offsets)))
    values = node_values * 0.5 * KERNEL_WIDTH * node_weights
    flat = np.cos(np.outer(np.ravel(wavenumbers), offsets)) @ values
    transform = flat.reshape(np.shape(wavenumbers))
    return transform


def modulation_grid(
    times: Float[np.ndarray, " n_sft"],
    omega: Float[np.ndarray, "n_class n_period"],
    *,
    j_max: int,
) -> ModulationGrid:
    """Lay out the time grid and the reading of every (period, harmonic).

    Args:
        times: SFT midpoints from the epoch `phi_b` is quoted at [s].
        omega: Orbital angular frequency of each trial period, per omega^2 class
            [rad/s].
        j_max: Highest harmonic read.

    Returns:
        The grid.
    """
    times = np.asarray(times, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    harmonics = np.arange(1, j_max + 1)
    nu = harmonics * omega[..., None] / (2.0 * np.pi)

    # a cell short enough for the highest modulation frequency read
    time_step = 1.0 / (2.0 * OVERSAMPLING * nu.max())
    time_centre = 0.5 * (times.min() + times.max())
    # the grid covers every SFT midpoint moved by any sky position's Roemer delay
    half_span = 0.5 * (times.max() - times.min()) + R_MAX
    n_half_cells = int(np.ceil(half_span / time_step + 0.5 * KERNEL_WIDTH)) + 1
    # the lowest modulation frequency sits half a kernel above zero frequency
    n_lowest_nu_cells = 0.5 * KERNEL_WIDTH / (nu.min() * time_step)
    n_cells = max(2.0 * OVERSAMPLING * n_half_cells, n_lowest_nu_cells)
    n_fft = int(2 ** np.ceil(np.log2(n_cells)))

    positions = (times - time_centre) / time_step
    grid_idxs = np.floor(positions).astype(np.int32)
    grid_fractions = (positions - grid_idxs).astype(np.float32)

    # the reading kernel's transform is divided out on the time grid; cell l sits at
    # index l mod n_fft
    cells = np.fft.fftfreq(n_fft, d=1.0 / n_fft)
    in_grid = np.abs(cells) <= n_half_cells
    grid_correction = np.zeros(n_fft, dtype=np.float32)
    grid_correction[in_grid] = 1.0 / kernel_spectrum(
        2.0 * np.pi * cells[in_grid] / n_fft
    )

    # FFT frequency q is q / (n_fft time_step)
    nu_positions = nu * n_fft * time_step
    nu_idxs = np.ceil(nu_positions - 0.5 * KERNEL_WIDTH).astype(np.int32)
    n_nu = int(nu_idxs.max()) + KERNEL_WIDTH
    kernel_cells = np.arange(KERNEL_WIDTH)
    read_offsets = nu_positions[..., None] - nu_idxs[..., None] - kernel_cells
    nu_weights = kernel(jnp.asarray(read_offsets, dtype=jnp.float32))
    # the spreading kernel's transform divided out, the grid's centre moved back to
    # the epoch, and the mean over the SFTs
    spread_spectrum = kernel_spectrum(2.0 * np.pi * nu * time_step)
    centre_phase = np.exp(-2j * np.pi * np.mod(nu * time_centre, 1.0))
    nu_correction = centre_phase / spread_spectrum / times.size

    grid = ModulationGrid(
        time_step=float(time_step),
        n_fft=n_fft,
        n_nu=n_nu,
        grid_idxs=jnp.asarray(grid_idxs),
        grid_fractions=jnp.asarray(grid_fractions),
        grid_correction=jnp.asarray(grid_correction),
        nu_idxs=jnp.asarray(nu_idxs),
        nu_weights=nu_weights,
        nu_correction=jnp.asarray(nu_correction, dtype=jnp.complex64),
    )
    return grid


@partial(jax.jit, static_argnames=("n_fft", "n_nu"))
def modulation_spectrum(
    weighted_excess_power: Float[Array, "n_sky n_ref n_sft n_freq"],
    solar_roemer_delays: Float[Array, "n_sky n_sft"],
    grid_idxs: Int[Array, " n_sft"],
    grid_fractions: Float[Array, " n_sft"],
    grid_correction: Float[Array, " n_fft"],
    *,
    time_step: float,
    n_fft: int,
    n_nu: int,
) -> Complex[Array, "n_sky n_ref n_nu n_freq"]:
    """The modulation spectrum of a sky batch, per Doppler reference.

    Args:
        weighted_excess_power: Power `P[n, k]` at each SFT and frequency bin, of each
            sky point, per Doppler reference.
        solar_roemer_delays: Solar System Roemer delay `R_n` at each sky point and
            SFT [s].
        grid_idxs: Whole part of each SFT midpoint in cells from the grid's centre.
        grid_fractions: The rest of each SFT midpoint [cells].
        grid_correction: Factor on each cell of the grid before the FFT.
        time_step: Cell length of the time grid [s].
        n_fft: Number of cells of the time grid.
        n_nu: Number of FFT frequencies kept, from zero.

    Returns:
        The spectrum at each sky point and Doppler reference.
    """

    def at_sky_point(
        sky_power: Float[Array, "n_ref n_sft n_freq"],
        roemer_delays: Float[Array, " n_sft"],
    ) -> Complex[Array, "n_ref n_nu n_freq"]:
        def at_reference(
            power: Float[Array, "n_sft n_freq"],
        ) -> Complex[Array, "n_nu n_freq"]:
            # the SFT's place past its whole cell, the sky position's delay included
            fractions = grid_fractions + roemer_delays / time_step
            first_offsets = jnp.ceil(fractions - 0.5 * KERNEL_WIDTH)
            first_cells = grid_idxs + first_offsets.astype(jnp.int32)
            grid = jnp.zeros((n_fft, power.shape[1]), dtype=power.dtype)
            for cell_offset in range(KERNEL_WIDTH):
                weights = kernel(fractions - (first_offsets + cell_offset))
                weights = weights.astype(power.dtype)
                cells = jnp.mod(first_cells + cell_offset, n_fft)
                grid = grid.at[cells].add(weights[:, None] * power)
            corrected_grid = grid * grid_correction[:, None]
            reference_spectrum = jnp.fft.rfft(corrected_grid, axis=0)[:n_nu]
            return reference_spectrum

        # one reference's time grids in memory at a time, one per sky point
        sky_spectrum = jax.lax.map(at_reference, sky_power)
        return sky_spectrum

    per_sky_point = jax.vmap(at_sky_point)
    spectrum = per_sky_point(weighted_excess_power, solar_roemer_delays)
    return spectrum


@partial(jax.jit, static_argnames=("period_batch_size", "j_max"))
def data_harmonics(
    spectrum: Complex[Array, "n_sky n_ref n_nu n_freq"],
    nu_idxs: Int[Array, "n_class n_period n_harmonic"],
    nu_weights: Float[Array, "n_class n_period n_harmonic kernel_width"],
    nu_correction: Complex[Array, "n_class n_period n_harmonic"],
    omega2_class: Int[Array, ""],
    period_start_idx: Int[Array, ""],
    *,
    period_batch_size: int,
    j_max: int,
) -> Complex[Array, "n_sky n_ref n_batch_period n_harmonic n_freq"]:
    """`F[j, k]` of a sky batch at a run of trial periods, read from its spectrum.

    Args:
        spectrum: The modulation spectrum of each sky point, per Doppler reference.
        nu_idxs: First FFT frequency each (period, harmonic) reads, per omega^2
            class.
        nu_weights: Kernel weight on each of the frequencies it reads.
        nu_correction: Factor on each (period, harmonic) after the reading.
        omega2_class: Omega^2 class of the sky batch.
        period_start_idx: First trial period of the run.
        period_batch_size: Number of trial periods in the run.
        j_max: Highest harmonic to keep.

    Returns:
        `F[j, k]` at each sky point, Doppler reference and trial period of the run.
    """
    run_idxs = jax.lax.dynamic_slice(
        nu_idxs,
        (omega2_class, period_start_idx, 0),
        (1, period_batch_size, j_max),
    )[0]
    run_weights = jax.lax.dynamic_slice(
        nu_weights,
        (omega2_class, period_start_idx, 0, 0),
        (1, period_batch_size, j_max, KERNEL_WIDTH),
    )[0]
    run_correction = jax.lax.dynamic_slice(
        nu_correction,
        (omega2_class, period_start_idx, 0),
        (1, period_batch_size, j_max),
    )[0]

    def at_reference(
        reference_spectrum: Complex[Array, "n_nu n_freq"],
    ) -> Complex[Array, "n_batch_period n_harmonic n_freq"]:
        harmonics = jnp.zeros(
            (*run_idxs.shape, reference_spectrum.shape[1]), reference_spectrum.dtype
        )
        for nu_offset in range(KERNEL_WIDTH):
            rows = reference_spectrum[run_idxs + nu_offset]
            harmonics = harmonics + run_weights[:, :, nu_offset, None] * rows
        harmonics = run_correction[:, :, None] * harmonics
        return harmonics

    per_sky_point_and_reference = jax.vmap(jax.vmap(at_reference))
    run_data_harmonics = per_sky_point_and_reference(spectrum)
    return run_data_harmonics
