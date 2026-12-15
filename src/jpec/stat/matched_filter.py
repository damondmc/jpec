"""Matched filter: the statistic over orbital phase, from the harmonic overlaps."""

import jax.numpy as jnp
from jaxtyping import Array, Complex, Float


def statistic_over_phase(
    coefficients: Complex[Array, " n_harmonic"], *, n_phi: int
) -> Float[Array, " n_phi"]:
    """The statistic at every orbital phase, from one real inverse FFT.

        S(phi_b) = Re{ sum_j c[j] exp(+i j phi_b) },   phi_b = 2 pi m / n_phi

    with `c[j] = sum_k conj(tau[j, k]) F[j, k] / ||tau||` the overlap of the data
    harmonics `F[j, k]` and the template harmonics `tau[j, k]`.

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
