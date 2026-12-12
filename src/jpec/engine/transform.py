"""The transform: a sky batch's Doppler-corrected band and its data harmonics."""

from functools import partial

import jax
from jaxtyping import Array, Complex, Float, Int

from jpec.detector.doppler import doppler_corrected_mean_power, doppler_corrected_power
from jpec.stat.data_harmonics import (
    KERNEL_WIDTH,
    data_harmonics,
    modulation_spectrum,
)


@partial(jax.jit, static_argnames="n_transformed_bins")
def weighted_excess_power_per_reference(
    sft_time_series: list[Complex[Array, "n_sft n_band"]],
    floor: list[Float[Array, "n_sft n_band"]],
    velocity_per_detector: list[Float[Array, "n_sft 3"]],
    doppler_references: Float[Array, " n_ref"],
    transformed_start_idxs: Int[Array, " n_ref"],
    *,
    n_transformed_bins: int,
    tsft: float,
    alpha: float,
    delta: float,
    sft_weights: Float[Array, " n_sft"],
    mean_power: list[Float[Array, " n_band"]],
) -> Float[Array, "n_ref n_sft n_transformed_bin"]:
    """The weighted excess power `P[n, k]` of one sky position, per Doppler reference.

        P[n, k] = w[n] (power[n, k] - mean power[n, k])

    with `w[n]` the SFT's weight, and the power and its detector's time-averaged
    spectrum both Doppler-corrected.

    Args:
        sft_time_series: Inverse transform of the band, per detector.
        floor: Mean noise power in each SFT and bin, per detector.
        velocity_per_detector: Detector velocity `v/c` at each SFT, per detector.
        doppler_references: Frequencies the Doppler shift is taken at [Hz].
        transformed_start_idxs: First band bin each reference keeps.
        n_transformed_bins: Number of bins each reference keeps from its first.
        tsft: SFT length [s].
        alpha: Right ascension [rad].
        delta: Declination [rad].
        sft_weights: Weight of each SFT toward the sky position, the detectors
            concatenated.
        mean_power: Normalized power averaged over the SFTs, per detector, in the
            detector frame.

    Returns:
        The weighted excess power at each Doppler reference, over the bins it keeps.
    """

    def at_reference(
        reference_and_start_idx: tuple[Float[Array, ""], Int[Array, ""]],
    ) -> Float[Array, "n_sft n_transformed_bin"]:
        doppler_reference, transformed_start_idx = reference_and_start_idx
        corrected_power = doppler_corrected_power(
            sft_time_series,
            floor=floor,
            velocity_per_detector=velocity_per_detector,
            tsft=tsft,
            alpha=alpha,
            delta=delta,
            doppler_reference=doppler_reference,
        )
        corrected_power = jax.lax.dynamic_slice_in_dim(
            corrected_power, transformed_start_idx, n_transformed_bins, axis=-1
        )
        expected_power = doppler_corrected_mean_power(
            mean_power,
            velocity_per_detector=velocity_per_detector,
            tsft=tsft,
            alpha=alpha,
            delta=delta,
            doppler_reference=doppler_reference,
            start_idx=transformed_start_idx,
            n_bins=n_transformed_bins,
        )
        # the expected power is subtracted so the weights do not spread the floor and
        # steady lines from j = 0 into the harmonics matched
        return sft_weights[:, None] * (corrected_power - expected_power)

    # one reference's transforms in memory at a time
    return jax.lax.map(at_reference, (doppler_references, transformed_start_idxs))


@partial(jax.jit, static_argnames=("n_fft", "n_nu"))
def modulation_spectrum_per_sky_point(
    weighted_excess_power: Float[
        Array, "n_sky n_ref n_sft n_transformed_bin"
    ],
    solar_roemer_delays: Float[Array, "n_sky n_sft"],
    grid_idxs: Int[Array, " n_sft"],
    grid_fractions: Float[Array, " n_sft"],
    grid_correction: Float[Array, " n_fft"],
    *,
    time_step: float,
    n_fft: int,
    n_nu: int,
) -> Complex[Array, "n_sky n_ref n_nu n_transformed_bin"]:
    """The modulation spectrum of a sky batch, per Doppler reference.

    Args:
        weighted_excess_power: The Doppler-corrected band `P[n, k]` of each sky
            point, per Doppler reference.
        solar_roemer_delays: Solar System Roemer delay `R_n` at each sky point
            and SFT [s].
        grid_idxs: Whole part of each SFT midpoint in cells from the time grid's
            centre.
        grid_fractions: The rest of each SFT midpoint [cells].
        grid_correction: Factor on each cell of the time grid before the FFT.
        time_step: Cell length of the time grid [s].
        n_fft: Number of cells of the time grid.
        n_nu: Number of FFT frequencies kept, from zero.

    Returns:
        The spectrum at each sky point and Doppler reference.
    """

    def at_sky_point(
        sky_power: Float[Array, "n_ref n_sft n_transformed_bin"],
        roemer_delays: Float[Array, " n_sft"],
    ) -> Complex[Array, "n_ref n_nu n_transformed_bin"]:
        at_reference = partial(
            modulation_spectrum,
            roemer_delays=roemer_delays,
            grid_idxs=grid_idxs,
            grid_fractions=grid_fractions,
            grid_correction=grid_correction,
            time_step=time_step,
            n_fft=n_fft,
            n_nu=n_nu,
        )
        # one reference's time grid in memory at a time
        return jax.lax.map(at_reference, sky_power)

    per_sky_point = jax.vmap(at_sky_point)
    spectrum = per_sky_point(weighted_excess_power, solar_roemer_delays)
    return spectrum


@partial(jax.jit, static_argnames=("period_batch_size", "j_max"))
def data_harmonics_per_sky_point(
    spectrum: Complex[Array, "n_sky n_ref n_nu n_transformed_bin"],
    nu_idxs: Int[Array, "n_class n_period n_harmonic"],
    nu_weights: Float[Array, "n_class n_period n_harmonic kernel_width"],
    factors: Complex[Array, "n_class n_period n_harmonic"],
    omega2_class: Int[Array, ""],
    period_start_idx: Int[Array, ""],
    *,
    period_batch_size: int,
    j_max: int,
) -> Complex[
    Array, "n_sky n_ref n_batch_period n_harmonic n_transformed_bin"
]:
    """`F[j, k]` of a sky batch at a run of trial periods.

        x_n = omega t_n + omega R_n,   F[j, k] = <exp(-i j x_n) P[n, k]>_n

    Args:
        spectrum: The modulation spectrum of each sky point, per Doppler reference.
        nu_idxs: First FFT frequency each (period, harmonic) reads, per omega^2
            class.
        nu_weights: Kernel weight on each of the frequencies it reads.
        factors: Factor on each (period, harmonic) after the reading.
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
    run_factors = jax.lax.dynamic_slice(
        factors,
        (omega2_class, period_start_idx, 0),
        (1, period_batch_size, j_max),
    )[0]
    read = partial(
        data_harmonics,
        nu_idxs=run_idxs,
        nu_weights=run_weights,
        factors=run_factors,
    )
    per_sky_point_and_reference = jax.vmap(jax.vmap(read))
    run_data_harmonics = per_sky_point_and_reference(spectrum)
    return run_data_harmonics
