"""The band one job searches: its width, its SFTs on the device, and its epoch."""

from dataclasses import replace
from functools import cached_property

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float

from jpec.config import DataSetup
from jpec.detector.sft import SFTData, load_sft_data
from jpec.injection.signal import sft_with_simulated_signal
from jpec.noise.floor import noise_floor


class SearchData:
    """What one job searches on: the band on the device and its templates' epoch.

    Attributes:
        sfts: The SFTs of each detector, by detector name.
        floor: Mean noise power in each SFT and bin, by detector name.
        t_ref: Epoch `phi_b` is quoted at, absolute GPS [s].
        tsft: SFT length [s].
        freq_low: Frequency of the band's first bin [Hz].
        n_band: Number of frequency bins loaded.
        strain_unit: Strain x s per unit of the SFT amplitudes.
        window: The window the SFTs were made with.
        velocity: Detector velocity `v/c` at each SFT, the detectors concatenated
            in the order of `sfts`.
        times: SFT midpoints from `t_ref` [s], concatenated the same way.
        position: Detector position `r/c` at each SFT [s], concatenated the same
            way.
    """

    def __init__(
        self,
        sfts: dict[str, SFTData],
        *,
        floor: dict[str, Float[Array, "n_sft n_band"]],
        t_ref: float,
    ) -> None:
        """Hold the band's SFTs and floor, with the SFTs' times and geometry.

        Args:
            sfts: The SFTs of each detector, by detector name, scaled.
            floor: Mean noise power in each SFT and bin, by detector name.
            t_ref: Epoch `phi_b` is quoted at, absolute GPS [s].
        """
        self.sfts = sfts
        self.floor = floor
        self.t_ref = t_ref
        detector_sfts = list(sfts.values())
        band_formats = {
            name: (sft.tsft, sft.freq_low, sft.sft_data.shape[1], sft.window)
            for name, sft in sfts.items()
        }
        if len(set(band_formats.values())) > 1:
            raise ValueError(
                "the detectors differ in SFT length, first frequency, number of "
                f"bins or window: {band_formats}"
            )
        # the same for every detector
        self.tsft = detector_sfts[0].tsft
        self.freq_low = detector_sfts[0].freq_low
        self.n_band = detector_sfts[0].sft_data.shape[1]
        self.strain_unit = detector_sfts[0].strain_unit
        self.window = detector_sfts[0].window
        self.velocity = np.concatenate([sft.velocity for sft in detector_sfts])
        midpoints = np.concatenate([sft.timestamps_midpoints for sft in detector_sfts])
        self.times = midpoints - t_ref
        self.position = jnp.asarray(
            np.concatenate([sft.position for sft in detector_sfts])
        )

    @classmethod
    def load(
        cls,
        data_setup: DataSetup,
        files: list[str],
        freq_low: float,
        freq_high: float,
        *,
        floor_width: int,
        floor_batch_size: int,
    ) -> "SearchData":
        """A band read from SFT files, its noise floor taken per detector.

        Args:
            data_setup: The SFTs' detectors, count, length, window and epoch.
            files: The files holding the band, at least one per detector.
            freq_low: Low edge of the band [Hz].
            freq_high: High edge of the band [Hz].
            floor_width: Number of bins in the running median the floor is taken over.
            floor_batch_size: Number of SFTs whose floor is taken at once.

        Returns:
            The band, ready to search.
        """
        loaded_sfts = load_sft_data(
            files,
            freq_low,
            freq_high,
            window=data_setup.window,
            tsft=data_setup.tsft,
            detectors=data_setup.detectors,
            n_sfts=data_setup.n_sfts,
        )
        sfts, floor = {}, {}
        for sft in loaded_sfts:
            sfts[sft.detector.name] = sft
            floor[sft.detector.name] = noise_floor(
                jnp.asarray(sft.sft_power),
                width=floor_width,
                batch_size=floor_batch_size,
            )
        search_data = cls(sfts, floor=floor, t_ref=data_setup.t_ref)
        return search_data

    def subband(self, freq_low: float, freq_high: float) -> "SearchData":
        """A narrower band of this one, its SFTs and floor cut together.

        Args:
            freq_low: Low edge of the narrower band [Hz].
            freq_high: High edge [Hz].

        Returns:
            The bins nearest the edges and those between, at the same epoch.
        """
        start_idx = int(round((freq_low - self.freq_low) * self.tsft))
        stop_idx = int(round((freq_high - self.freq_low) * self.tsft))
        if start_idx < 0 or stop_idx > self.n_band:
            raise ValueError(
                f"[{freq_low:.5f}, {freq_high:.5f}] Hz is not in the data "
                f"[{self.freq_low:.5f}, "
                f"{self.freq_low + self.n_band / self.tsft:.5f}] Hz"
            )
        bin_idxs = slice(start_idx, stop_idx)
        sfts, floor = {}, {}
        for name, sft in self.sfts.items():
            sfts[name] = sft.subband(bin_idxs)
            floor[name] = self.floor[name][:, bin_idxs]
        search_data = SearchData(sfts, floor=floor, t_ref=self.t_ref)
        return search_data

    def to_jax_device(self) -> "SearchData":
        """This band with its SFT amplitudes held on the device."""
        sfts = {}
        for name, sft in self.sfts.items():
            sfts[name] = replace(sft, sft_data=jnp.asarray(sft.sft_data))
        search_data = SearchData(sfts, floor=self.floor, t_ref=self.t_ref)
        return search_data

    def with_injection(
        self,
        unit_injection_sfts: dict[str, Complex[Array, "n_sft n_band"]],
        *,
        h0: float,
    ) -> "SearchData":
        """This band with a simulated signal added to its SFTs.

        Args:
            unit_injection_sfts: The signal at unit amplitude on this band's bins
                and SFT times, by detector name, in strain x s.
            h0: Strain amplitude.

        Returns:
            The injected SFTs with this band's floor and epoch.
        """
        injected_sfts = {}
        for name, sft in self.sfts.items():
            injected_sfts[name] = sft_with_simulated_signal(
                sft, unit_injection_sfts[name], h0=h0
            )
        search_data = SearchData(injected_sfts, floor=self.floor, t_ref=self.t_ref)
        return search_data

    @cached_property
    def sft_time_series(self) -> dict[str, Complex[Array, "n_sft n_band"]]:
        """Inverse FFT of each SFT's band, by detector name."""
        time_series = {}
        for name, sft in self.sfts.items():
            time_series[name] = jnp.fft.ifft(jnp.asarray(sft.sft_data), axis=-1)
        return time_series

    @cached_property
    def mean_power(self) -> dict[str, Float[Array, " n_band"]]:
        """Floor-normalized power averaged over the SFTs, by detector name."""
        mean_power = {}
        for name, sft in self.sfts.items():
            normalized_power = jnp.asarray(sft.sft_power) / self.floor[name]
            mean_power[name] = jnp.mean(normalized_power, axis=0)
        return mean_power

    @cached_property
    def sft_noise_level(self) -> dict[str, Float[np.ndarray, " n_sft"]]:
        """Each SFT's floor averaged over the frequency band, by detector name."""
        noise_level = {}
        for name, floor in self.floor.items():
            noise_level[name] = np.asarray(jnp.mean(floor, axis=1))
        return noise_level

    def sft_weights(
        self, alpha: float, delta: float
    ) -> dict[str, Float[Array, " n_sft"]]:
        """The weight each SFT takes toward a sky position, of unit mean square.

            w[n] proportional to (F_plus[n]^2 + F_cross[n]^2) / noise_level[n],
            scaled to <w^2>_n = 1 over the SFTs of every detector

        Args:
            alpha: Right ascension [rad].
            delta: Declination [rad].

        Returns:
            The weight per SFT, by detector name, in the floor's dtype.
        """
        weights = {}
        for name, sft in self.sfts.items():
            antenna_power = sft.detector.antenna_power(
                sft.timestamps_midpoints, alpha=alpha, delta=delta
            )
            weights[name] = antenna_power / self.sft_noise_level[name]
        mean_square = np.mean(np.concatenate(list(weights.values())) ** 2)
        sft_weights = {}
        for name, detector_weights in weights.items():
            sft_weights[name] = jnp.asarray(
                detector_weights / np.sqrt(mean_square), dtype=self.floor[name].dtype
            )
        return sft_weights

    @property
    def n_sfts(self) -> int:
        """Number of SFTs over every detector."""
        return int(sum(sft.n_sfts for sft in self.sfts.values()))

    @property
    def sqrt_sn(self) -> float:
        """Noise amplitude spectral density over the band and the run [1/sqrt(Hz)].

            P_n = <floor[n, k]>_k,  P = 1 / <1 / P_n>_n,
            sqrt_sn = sqrt(P / tsft) * strain_unit

        n runs over every SFT of every detector and k over the band; floor estimates
        2|X|^2 = Sn tsft, so P / tsft is Sn in units of strain_unit^2.
        """
        per_sft = jnp.concatenate(
            [jnp.mean(floor, axis=1) for floor in self.floor.values()]
        )
        mean_power = float(1.0 / jnp.mean(1.0 / per_sft))
        return float(np.sqrt(mean_power / self.tsft)) * self.strain_unit
