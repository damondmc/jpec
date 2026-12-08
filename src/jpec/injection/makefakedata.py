"""A source's SFT amplitudes from lalpulsar's time-domain generator."""

import glob
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import lal as _lal
import lalpulsar as _lalpulsar
import numpy as np
from jaxtyping import Complex

from jpec.detector.sft import SFTData, read_sft_band
from jpec.injection.signal import Injection

lal: Any = _lal
lalpulsar: Any = _lalpulsar


def makefakedata_sft_data(
    sft: SFTData,
    injection: Injection,
    *,
    t_ref: float,
    eccentricity: float = 0.0,
    argument_of_periapsis: float = 0.0,
) -> Complex[np.ndarray, "n_sft n_freq"]:
    """The SFT data a Keplerian source leaves, from XLALCWMakeFakeMultiData().

    `phi_b` is the mean longitude at `t_ref`, the orbital phase being
    `omega * (t - t_ref) - phi_b` as in `Parameters`.

    Args:
        sft: The SFTs whose bins, times, detector and window the signal is made on.
        injection: The source, its `phi_b` quoted at `t_ref`.
        t_ref: Epoch `phi_b` is quoted at, absolute GPS [s].
        eccentricity: Orbital eccentricity, in `[0, 1)`.
        argument_of_periapsis: Argument of periapsis [rad].

    Returns:
        The source's SFT data in strain x s, for `h0 = 1`.
    """
    parameters, orientation = injection
    sources = lalpulsar.CreatePulsarParamsVector(1)
    source = sources.data[0]
    cos_iota = float(orientation.cos_iota)
    source.Amp.aPlus = 0.5 * (1.0 + cos_iota**2)
    source.Amp.aCross = cos_iota
    source.Amp.psi = float(orientation.psi)
    source.Amp.phi0 = 0.0
    source.Doppler.refTime = lal.LIGOTimeGPS(t_ref)
    source.Doppler.Alpha = float(parameters.alpha)
    source.Doppler.Delta = float(parameters.delta)
    fkdot = source.Doppler.fkdot
    fkdot[0] = float(parameters.f0)
    source.Doppler.fkdot = fkdot
    source.Doppler.asini = float(parameters.ap)
    source.Doppler.period = float(parameters.period)
    source.Doppler.ecc = eccentricity
    source.Doppler.argp = argument_of_periapsis
    # the mean anomaly omega * (t - tp) is zero at periapsis, where the mean
    # longitude omega * (t - t_ref) - phi_b equals the argument of periapsis
    omega = 2.0 * np.pi / float(parameters.period)
    periapsis_time = t_ref + (float(parameters.phi_b) + argument_of_periapsis) / omega
    source.Doppler.tp = lal.LIGOTimeGPS(periapsis_time)

    timestamps = lalpulsar.CreateTimestampVector(sft.n_sfts)
    timestamps.deltaT = sft.tsft
    for time_idx, time in enumerate(sft.timestamps):
        timestamps.data[time_idx] = lal.LIGOTimeGPS(float(time))
    multi_timestamps = lalpulsar.CreateMultiLIGOTimeGPSVector(1)
    multi_timestamps.data[0] = timestamps

    data_params = lalpulsar.CWMFDataParams()
    data_params.fMin = sft.freq_low
    data_params.Band = sft.sft_data.shape[1] / sft.tsft
    detectors = lalpulsar.MultiLALDetector()
    lalpulsar.ParseMultiLALDetector(detectors, [sft.detector.name])
    data_params.multiIFO = detectors
    data_params.multiTimestamps = multi_timestamps
    noise_floor = lalpulsar.MultiNoiseFloor()
    noise_floor.length = 1
    data_params.multiNoiseFloor = noise_floor

    _, multi_series = lalpulsar.CWMakeFakeMultiData(
        0, 0, sources, data_params, sft.detector.ephemeris
    )
    # lal takes a beta for the Tukey window only
    window_beta = sft.window.beta if sft.window.kind == "tukey" else 0.0
    made = lalpulsar.MakeSFTsFromREAL8TimeSeries(
        multi_series.data[0], timestamps, sft.window.kind, window_beta
    ).data
    first_bin = round((sft.freq_low - float(made[0].f0)) * sft.tsft)
    bins = slice(first_bin, first_bin + sft.sft_data.shape[1])
    sft_data = np.array([made_sft.data.data[bins] for made_sft in made])
    return sft_data


def makefakedata_command_sft_data(
    sft: SFTData,
    injection: Injection,
    *,
    t_ref: float,
    eccentricity: float = 0.0,
    argument_of_periapsis: float = 0.0,
) -> Complex[np.ndarray, "n_sft n_freq"]:
    """The SFT data a Keplerian source leaves, from lalpulsar_Makefakedata_v5.

    `phi_b` is the mean longitude at `t_ref`, the orbital phase being
    `omega * (t - t_ref) - phi_b` as in `Parameters`.

    Args:
        sft: The SFTs whose bins, times, detector and window the signal is made on.
        injection: The source, its `phi_b` quoted at `t_ref`.
        t_ref: Epoch `phi_b` is quoted at, absolute GPS [s].
        eccentricity: Orbital eccentricity, in `[0, 1)`.
        argument_of_periapsis: Argument of periapsis [rad].

    Returns:
        The source's SFT data in strain x s, for `h0 = 1`.
    """
    parameters, orientation = injection
    # the mean anomaly omega * (t - tp) is zero at periapsis, where the mean
    # longitude omega * (t - t_ref) - phi_b equals the argument of periapsis
    omega = 2.0 * np.pi / float(parameters.period)
    periapsis_time = t_ref + (float(parameters.phi_b) + argument_of_periapsis) / omega
    source = (
        f"{{Alpha={float(parameters.alpha)!r}; Delta={float(parameters.delta)!r}; "
        f"Freq={float(parameters.f0)!r}; refTime={t_ref!r}; h0=1; "
        f"cosi={float(orientation.cos_iota)!r}; psi={float(orientation.psi)!r}; "
        f"phi0=0; orbitasini={float(parameters.ap)!r}; "
        f"orbitPeriod={float(parameters.period)!r}; orbitTp={periapsis_time!r}; "
        f"orbitEcc={eccentricity!r}; orbitArgp={argument_of_periapsis!r}}}"
    )
    n_bins = sft.sft_data.shape[1]
    band = n_bins / sft.tsft
    # lal takes a beta for the Tukey window only
    window_beta = sft.window.beta if sft.window.kind == "tukey" else 0.0
    with tempfile.TemporaryDirectory() as out_dir:
        timestamps_path = Path(out_dir) / "timestamps.txt"
        np.savetxt(timestamps_path, sft.timestamps, fmt="%.9f")
        command = [
            "lalpulsar_Makefakedata_v5",
            f"--IFOs={sft.detector.name}",
            f"--timestampsFiles={timestamps_path}",
            f"--fmin={sft.freq_low!r}",
            f"--Band={band!r}",
            f"--Tsft={sft.tsft!r}",
            f"--SFTWindowType={sft.window.kind}",
            f"--SFTWindowParam={window_beta!r}",
            f"--injectionSources={source}",
            f"--outSFTdir={out_dir}",
        ]
        subprocess.run(command, check=True, capture_output=True)
        sft_paths = glob.glob(f"{out_dir}/*.sft")
        made = read_sft_band(sft_paths, sft.freq_low, sft.freq_low + band)
    made_sft = made[sft.detector.name]
    first_bin = round((sft.freq_low - made_sft.freq_low) * sft.tsft)
    sft_data = np.asarray(made_sft.sft_data[:, first_bin : first_bin + n_bins])
    return sft_data
