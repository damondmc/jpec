import jax
import jax.numpy as jnp
import numpy as np
import pytest
from signals import (
    CASES,
    DAY,
    Case,
    data_harmonics_at,
    direct_data_harmonics,
    harmonic_overlap,
    harmonic_transform,
    orbit_offset,
    search_data_harmonics,
    search_template_harmonics,
)

from jpec.constant import ARC_PAD_BINS
from jpec.detector.sft import SFTData
from jpec.detector.site import Detector
from jpec.engine.transform import (
    data_harmonics,
    modulation_grid,
    modulation_spectrum,
)
from jpec.noise.floor import noise_floor
from jpec.noise.gaussian import gaussian_noise_sft
from jpec.stat.matched_filter import statistic_over_phase
from jpec.waveform.harmonics import harmonic_count, theta_sample_count
from jpec.waveform.plane import arc_bin_offsets, plane_from_arc, template_plane
from jpec.waveform.track import observed_frequency
from jpec.waveform.window import Window, tukey_window

T0 = 1238166018.0
ALPHA, DELTA = 1.1, 0.3
N_SAMPLES = 1024  # per SFT: frequency bins of width 1/tsft, f0 at the middle one
TUKEY_BETA = 0.001
NOISE_SIGMA = (
    256.0  # per quadrature, against a signal of ~N_SAMPLES in its frequency bin
)


def plane_harmonics(plane, theta, j_max):
    """Data harmonics of a plane at these orbital phases."""
    # at omega = 1 rad/s the phase is the time
    harmonics = data_harmonics_at(
        plane, theta, omega=1.0, delays=np.zeros(np.shape(theta)), j_max=j_max
    )
    return harmonics


def test_data_harmonics_match_the_fft_on_a_uniform_grid(case: Case, theta):
    plane = template_plane(
        arc_bin_offsets(case.modulation_depth_bins, pad_bins=ARC_PAD_BINS),
        theta=theta,
        modulation_depth_bins=case.modulation_depth_bins,
        window=case.window,
    )
    j_max = harmonic_count(case.modulation_depth_bins)
    transformed = plane_harmonics(plane, theta, j_max)
    fast = harmonic_transform(plane)[1 : j_max + 1]
    rms = np.sqrt(np.mean(np.abs(fast) ** 2))
    np.testing.assert_allclose(transformed, fast, atol=2e-4 * rms)


@pytest.mark.parametrize(
    ("span_days", "period_days"),
    [(3.0, 7.0), (20.0, 7.0), (237.0, 7.0), (237.0, 150.0)],
)
def test_data_harmonics_match_the_direct_sum(span_days, period_days):
    """Gaps and Roemer delays: the transform keeps to the direct sum over the SFTs."""
    rng = np.random.default_rng(2)
    times = np.arange(0.0, span_days * DAY, 1024.0)
    # a third of the SFTs missing, and the epoch off the data's centre
    times = times[rng.random(times.size) > 0.3] - 0.4 * span_days * DAY
    delays = rng.uniform(-500.0, 500.0, times.size)
    power = rng.normal(size=(times.size, 4))
    omega = 2.0 * np.pi / (period_days * DAY)
    j_max = 50
    transformed = data_harmonics_at(
        power, times, omega=omega, delays=delays, j_max=j_max
    )
    exact = direct_data_harmonics(power, times + delays, np.array([omega]), j_max)[0]
    rms = np.sqrt(np.mean(np.abs(exact) ** 2))
    np.testing.assert_allclose(transformed, exact, atol=2e-4 * rms)


def test_gappy_harmonics_converge_with_more_sfts(case: Case):
    parameters = case.parameters
    j_max = harmonic_count(case.modulation_depth_bins)
    offsets = arc_bin_offsets(case.modulation_depth_bins, pad_bins=ARC_PAD_BINS)
    n = theta_sample_count(j_max)

    grid = jnp.arange(n) * (parameters.period / n)
    clean = plane_harmonics(
        plane_from_arc(
            orbit_offset(parameters, grid) * case.tsft, offsets, window=case.window
        ),
        parameters.omega * grid,
        j_max,
    )

    def gappy(density: int) -> float:
        rng = np.random.default_rng(0)
        kept = np.sort(rng.choice(6 * n * density, size=4 * n * density, replace=False))
        t = jnp.asarray(kept * (parameters.period / (n * density)))
        ragged = plane_harmonics(
            plane_from_arc(
                orbit_offset(parameters, t) * case.tsft, offsets, window=case.window
            ),
            parameters.omega * t,
            j_max,
        )
        return float(jnp.max(jnp.abs(ragged - clean)) / jnp.max(jnp.abs(clean)))

    # sixteen times the SFTs should buy a factor of four, as 1/sqrt(N) predicts;
    # two leaves margin for the random subset
    sparse, dense = gappy(1), gappy(16)
    assert sparse > 2.0 * dense


def noisy_sfts(case: Case) -> SFTData:
    """Twenty days of complex SFTs of the signal in Gaussian noise.

    The signal is Doppler-shifted by H1's motion.

    Each SFT is the FFT of a Tukey-windowed complex sinusoid at the frequency
    the detector sees at that SFT's midpoint, so the amplitudes carry the
    window's leakage and the phase a real SFT would, plus noise for the floor
    to measure.
    """
    parameters = case.parameters
    starts = T0 + np.arange(0.0, 20.0 * DAY, case.tsft)
    midpoints = starts + case.tsft / 2.0
    velocity = Detector("H1").velocity(midpoints)
    direction = np.asarray(
        [np.cos(DELTA) * np.cos(ALPHA), np.cos(DELTA) * np.sin(ALPHA), np.sin(DELTA)]
    )
    doppler = velocity @ direction
    # the orbit in barycenter time
    delay = Detector("H1").position(midpoints) @ direction
    observed = np.asarray(
        observed_frequency(
            jnp.asarray(midpoints - T0 + delay),
            f0=parameters.f0,
            ap=parameters.ap,
            omega=parameters.omega,
            phi_b=parameters.phi_b,
            doppler=jnp.asarray(doppler),
        )
    )

    freq_low = float(parameters.f0) - (N_SAMPLES // 2) / case.tsft
    sample = np.arange(N_SAMPLES) / N_SAMPLES
    window = np.asarray(tukey_window(N_SAMPLES, TUKEY_BETA))
    signal_samples = np.exp(
        2j * np.pi * (observed - freq_low)[:, None] * case.tsft * sample[None, :]
    )
    noise = gaussian_noise_sft(
        starts,
        Detector("H1"),
        key=jax.random.key(0),
        freq_low=freq_low,
        n_band=N_SAMPLES,
        tsft=case.tsft,
        sqrt_sn=NOISE_SIGMA / np.sqrt(case.tsft / 4.0),
        window=Window(kind="tukey", beta=TUKEY_BETA),
    )
    signal = np.fft.fft(window[None, :] * signal_samples, axis=1)
    sft_data = (signal + noise.sft_data).astype(np.complex64)
    return SFTData(
        detector=noise.detector,
        sft_data=sft_data,
        timestamps=starts,
        freq_low=freq_low,
        tsft=case.tsft,
        window=noise.window,
    )


def statistic_from_sft(sft: SFTData, case: Case, *, floor, velocity: np.ndarray):
    """correct, square, slice, transform, match: one template's search path."""
    modulation_depth_bins = case.modulation_depth_bins
    j_max = harmonic_count(modulation_depth_bins)
    half_width = int(np.ceil(modulation_depth_bins)) + 8
    window_data_harmonics, offsets = search_data_harmonics(
        sft,
        case.parameters._replace(alpha=ALPHA, delta=DELTA),
        floor=floor,
        velocity=velocity,
        times=jnp.asarray(sft.timestamps_midpoints - T0),
        half_width_bins=half_width,
        j_max=j_max,
    )
    assert window_data_harmonics.shape == (j_max, 2 * half_width + 1)
    assert offsets[half_width] == pytest.approx(0.0)
    template_harmonics = search_template_harmonics(
        modulation_depth_bins, sft.window, bin_offsets=jnp.asarray(offsets)
    )
    coefficients = harmonic_overlap(
        data_harmonics=window_data_harmonics[: template_harmonics.shape[0]],
        template_harmonics=template_harmonics,
    )
    statistic = statistic_over_phase(coefficients, n_phi=theta_sample_count(j_max))
    return statistic


@pytest.fixture(scope="module", params=CASES, ids=[c.name for c in CASES])
def search_path(request):
    """Each case's SFTs, their floor and the Doppler-corrected statistic."""
    case = request.param
    sfts = noisy_sfts(case)
    floor = noise_floor(jnp.asarray(sfts.sft_power), width=101, batch_size=512)
    corrected = statistic_from_sft(sfts, case, floor=floor, velocity=sfts.velocity)
    return {"case": case, "sfts": sfts, "floor": floor, "corrected": corrected}


def test_search_path_recovers_the_orbital_phase(search_path):
    statistic = search_path["corrected"]
    phi_b = search_path["case"].parameters.phi_b
    n_phi = statistic.shape[0]
    peak = 2.0 * np.pi * int(jnp.argmax(statistic)) / n_phi
    error = (peak - phi_b + np.pi) % (2.0 * np.pi) - np.pi
    assert abs(error) <= 2.0 * np.pi / n_phi
    assert float(jnp.max(statistic) / jnp.sqrt(jnp.mean(statistic**2))) > 3.0


def test_leaving_the_earth_in_loses_the_signal(search_path):
    """Without the correction the harmonics smear and the peak collapses."""
    sfts = search_path["sfts"]
    uncorrected = statistic_from_sft(
        sfts,
        search_path["case"],
        floor=search_path["floor"],
        velocity=np.zeros_like(sfts.velocity),
    )
    assert float(jnp.max(uncorrected)) < 0.2 * float(jnp.max(search_path["corrected"]))


N_SKY, N_REF, N_BINS = 2, 2, 3
PERIOD_BATCH_SIZE = 4
MAX_DELAY = 500.0


@pytest.fixture(scope="module")
def sky_batch():
    """Gappy SFTs over 40 days, three omega^2 classes, and a sky batch's spectrum."""
    rng = np.random.default_rng(4)
    times = np.arange(0.0, 40.0 * DAY, 4096.0)
    times = times[rng.random(times.size) > 0.3] - 0.3 * 40.0 * DAY
    periods = np.linspace(7.0, 8.0, 8) * DAY
    # each class's periods padded by one batch less one, as the layout pads them
    omega = np.stack(
        [
            np.pad(
                2.0 * np.pi / periods * factor,
                (0, PERIOD_BATCH_SIZE - 1),
                mode="edge",
            )
            for factor in (1.0, 1.0003, 1.0007)
        ]
    )
    delays = rng.uniform(-MAX_DELAY, MAX_DELAY, (N_SKY, times.size))
    power = rng.normal(size=(N_SKY, N_REF, times.size, N_BINS))
    grid = modulation_grid(times=times, omega=omega, j_max=40)
    spectrum = modulation_spectrum(
        weighted_excess_power=jnp.asarray(power),
        solar_roemer_delays=jnp.asarray(delays),
        grid_idxs=grid.grid_idxs,
        grid_fractions=grid.grid_fractions,
        grid_correction=grid.grid_correction,
        time_step=grid.time_step,
        n_fft=grid.n_fft,
        n_nu=grid.n_nu,
    )
    return {
        "times": times,
        "omega": omega,
        "delays": delays,
        "power": power,
        "grid": grid,
        "spectrum": spectrum,
    }


@pytest.mark.parametrize(
    ("omega2_class", "period_start_idx", "j_max"), [(0, 0, 40), (1, 4, 25), (2, 7, 40)]
)
def test_a_template_batch_reads_its_class_periods_and_harmonics(
    sky_batch, omega2_class, period_start_idx, j_max
):
    """Each batch's `F[j, k]` is the direct sum at its own class and periods."""
    grid = sky_batch["grid"]
    read = np.asarray(
        data_harmonics(
            spectrum=sky_batch["spectrum"],
            nu_idxs=grid.nu_idxs,
            nu_weights=grid.nu_weights,
            nu_correction=grid.nu_correction,
            omega2_class=omega2_class,
            period_start_idx=period_start_idx,
            period_batch_size=PERIOD_BATCH_SIZE,
            j_max=j_max,
        )
    )
    assert read.shape == (N_SKY, N_REF, PERIOD_BATCH_SIZE, j_max, N_BINS)
    batch_omega = sky_batch["omega"][
        omega2_class, period_start_idx : period_start_idx + PERIOD_BATCH_SIZE
    ]
    for sky_idx in range(N_SKY):
        barycenter_times = sky_batch["times"] + sky_batch["delays"][sky_idx]
        for ref_idx in range(N_REF):
            reference_power = sky_batch["power"][sky_idx, ref_idx]
            exact = direct_data_harmonics(
                reference_power, barycenter_times, batch_omega, j_max
            )
            rms = np.sqrt(np.mean(np.abs(exact) ** 2))
            np.testing.assert_allclose(read[sky_idx, ref_idx], exact, atol=2e-4 * rms)
