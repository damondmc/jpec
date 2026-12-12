"""Matched filter: the overlap of data and template harmonics, over orbital phase."""

import jax.numpy as jnp
from jaxtyping import Array, Complex, Float, Int


def harmonic_overlap(
    data_harmonics: Complex[Array, "n_harmonic n_freq"],
    template_harmonics: Complex[Array, "n_harmonic n_freq"],
) -> Complex[Array, " n_harmonic"]:
    """Overlap of data and template at each harmonic, summed over frequency.

    Args:
        data_harmonics: `F[j, k]`, starting with 1st harmonic.
        template_harmonics: `tau[j, k]` on the same `[j, k]` grid.

    Returns:
        `c[j] = sum_k conj(tau[j, k]) * F[j, k] / ||tau||`.
    """
    if data_harmonics.shape != template_harmonics.shape:
        raise ValueError(
            f"shape mismatch: data_harmonics {data_harmonics.shape}, "
            f"template_harmonics {template_harmonics.shape}"
        )
    norm = jnp.sqrt(jnp.sum(jnp.abs(template_harmonics) ** 2))
    # einsum, so a vmap over templates or periods lowers to one matmul
    return jnp.einsum("jk,jk->j", jnp.conj(template_harmonics), data_harmonics) / norm


def statistic_over_phase(
    coefficients: Complex[Array, " n_harmonic"], *, n_phi: int
) -> Float[Array, " n_phi"]:
    """The statistic at every orbital phase, from one real inverse FFT.

        S(phi_b) = Re{ sum_j c[j] exp(+i j phi_b) },   phi_b = 2 pi m / n_phi

    Args:
        coefficients: `c[j]` starting with 1st harmonic.
        n_phi: Number of orbital phases to evaluate, more than `2*len(coefficients)`.

    Returns:
        Statistic at `phi_b = 2 pi m / n_phi`, `m = 0..n_phi-1`.
    """
    # a zero for the dropped j=0 slot, so harmonic j lands on index j
    padded = jnp.concatenate([jnp.zeros((1,), coefficients.dtype), coefficients])
    # with x[0] = 0 and no x[j] from j = n_phi / 2 up,
    # irfft(x)[m] = (2 / n_phi) Re{ sum_j x[j] exp(+2 pi i j m / n_phi) },
    # so n_phi / 2 times it is S at phi_b = 2 pi m / n_phi
    return jnp.fft.irfft(padded, n=n_phi) * (n_phi / 2)


def max_over_phase(
    data_harmonics: Complex[Array, "n_harmonic n_freq"],
    template_harmonics: Complex[Array, "n_harmonic n_freq"],
    *,
    n_phi: int,
) -> tuple[Float[Array, ""], Int[Array, ""]]:
    """One template's statistic maximized over the orbital phase, and the phase index.

    Args:
        data_harmonics: `F[j, k]`, starting with 1st harmonic.
        template_harmonics: `tau[j, k]` on the same grid.
        n_phi: Number of orbital phases to evaluate, more than twice the harmonics kept.

    Returns:
        The maximum of `S(phi_b)` and the index `m` of `phi_b = 2 pi m / n_phi` it
        sits at.
    """
    coefficients = harmonic_overlap(
        data_harmonics=data_harmonics, template_harmonics=template_harmonics
    )
    statistic = statistic_over_phase(coefficients, n_phi=n_phi)
    phase_idx = jnp.argmax(statistic)
    return statistic[phase_idx], phase_idx
