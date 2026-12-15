"""The Doppler stage: a sky position's weighted excess power per Doppler reference."""

from functools import partial

import jax
from jaxtyping import Array, Complex, Float, Int

from jpec.detector.doppler import doppler_corrected_mean_power, doppler_corrected_power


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
        reference: Float[Array, ""], start_idx: Int[Array, ""]
    ) -> Float[Array, "n_sft n_transformed_bin"]:
        power = doppler_corrected_power(
            sft_time_series,
            floor=floor,
            velocity_per_detector=velocity_per_detector,
            tsft=tsft,
            alpha=alpha,
            delta=delta,
            doppler_reference=reference,
        )
        power = jax.lax.dynamic_slice_in_dim(
            power, start_idx, n_transformed_bins, axis=-1
        )
        expected_power = doppler_corrected_mean_power(
            mean_power,
            velocity_per_detector=velocity_per_detector,
            tsft=tsft,
            alpha=alpha,
            delta=delta,
            doppler_reference=reference,
            start_idx=start_idx,
            n_bins=n_transformed_bins,
        )
        # the expected power is subtracted so the weights do not spread the floor and
        # steady lines from j = 0 into the harmonics matched
        weighted_excess_power = sft_weights[:, None] * (power - expected_power)
        return weighted_excess_power

    # one reference's transforms in memory at a time
    power_per_reference = jax.lax.map(
        lambda args: at_reference(*args),
        (doppler_references, transformed_start_idxs),
    )
    return power_per_reference
