"""The search loop: a template bank searched on one band, sky batch by sky batch."""

from collections.abc import Iterator
from functools import partial

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Complex, Float, Int

from jpec.bank.template_bank import TemplateBank, TemplateMask
from jpec.config import SearchLoopConfig
from jpec.detector.doppler import solar_roemer_delay
from jpec.engine.candidates import TopTemplates
from jpec.engine.data import SearchData
from jpec.engine.doppler_correction import weighted_excess_power_per_reference
from jpec.engine.layout import SkyShifts, TemplateBatch, bank_layout
from jpec.engine.match import (
    f0_idxs_per_toplist,
    matched_filter_grid,
    search_templates,
    top_k_templates,
)
from jpec.engine.transform import (
    data_harmonics,
    modulation_grid,
    modulation_spectrum,
)


class BandSearch:
    """A template bank laid out on one band, to search data loaded on that band.

    Attributes:
        config: How the search loop batches its work.
        n_top: Number of templates each match keeps per toplist.
        freq_low: Frequency of the band's first bin [Hz].
        n_band: Number of frequency bins in the band.
        n_sfts: Number of SFTs over every detector.
        layout: Where the bank's templates read from the band, and their batches.
        toplist_f0_idxs: The base f0 points of each toplist, padded with `n_f0`.
        placed_template_harmonics: Each template's harmonics `tau[j, k]` at every
            bin fraction and whole-bin placement in a window `n_pad` bins wider,
            zero outside it, on the device.
        modulation_grid: Where the SFTs sit on the modulation spectrum's time grid
            and where each trial period's harmonics read it, per omega^2 class.
        f0_doppler_references: Frequency each base f0 point is Doppler-corrected at
            [Hz].
    """

    def __init__(
        self,
        bank: TemplateBank,
        config: SearchLoopConfig,
        *,
        freq_low: float,
        n_band: int,
        times: Float[np.ndarray, " n_sft"],
        n_top: int,
        toplist_f0_edges: Float[np.ndarray, " n_toplist_edge"],
    ) -> None:
        """Lay a bank out on a band; build its template harmonics and modulation grid.

        Args:
            bank: The template bank searched.
            config: How the search loop batches its work.
            freq_low: Frequency of the band's first bin [Hz].
            n_band: Number of frequency bins in the band.
            times: SFT midpoints from the epoch `phi_b` is quoted at [s].
            n_top: Number of templates each match keeps per toplist.
            toplist_f0_edges: Edges of the toplists' f0 intervals [Hz], low to high.
        """
        self.config = config
        self.n_top = n_top
        self.freq_low = freq_low
        self.n_band = n_band
        self.n_sfts = times.size
        self.layout = bank_layout(
            bank,
            freq_low=freq_low,
            n_band=n_band,
            n_f0_bin_fractions=config.n_f0_bin_fractions,
            period_batch_size=config.period_batch_size,
            harmonic_fraction=config.harmonic_fraction,
            phase_mismatch=config.phase_mismatch,
            doppler_mismatch=config.doppler_mismatch,
        )
        layout = self.layout
        self.toplist_f0_idxs = jnp.asarray(
            f0_idxs_per_toplist(bank.f0, toplist_f0_edges)
        )
        # every depth of every depth class, in bins, one row per class
        depth_classes = np.arange(bank.depth_shift_fractions.size)
        depth_bins = bank.modulation_depth_at(depth_classes) * bank.tsft
        self.placed_template_harmonics = search_templates(
            bin_offsets=layout.bin_offsets,
            f0_bin_fractions=layout.f0_bin_fractions,
            modulation_depth_bins=depth_bins,
            harmonic_fraction=config.harmonic_fraction,
            n_theta=layout.n_theta,
            j_max=layout.j_max,
            window=bank.window,
            n_pad=layout.n_pad,
            batch_size=config.modulation_depth_batch_size,
        )
        self.modulation_grid = modulation_grid(
            times=times,
            omega=layout.omega,
            j_max=layout.max_batch_j_max,
        )
        self.f0_doppler_references = np.asarray(layout.doppler_references)[
            np.asarray(layout.doppler_reference_idxs)
        ]

    def doppler_correct(
        self, search_data: SearchData, sky_idx: int
    ) -> Float[Array, "n_ref n_sft n_transformed_bin"]:
        """Correct the band toward one sky point at every Doppler reference.

        Args:
            search_data: The data searched, loaded on the band the bank is laid
                out on.
            sky_idx: Index of the sky point in the bank.

        Returns:
            The weighted excess power at each Doppler reference, over the bins the
                transform reads.
        """
        data_band = (search_data.freq_low, search_data.n_band, search_data.n_sfts)
        if data_band != (self.freq_low, self.n_band, self.n_sfts):
            raise ValueError(
                f"the data holds {search_data.n_band} bins from "
                f"{search_data.freq_low:.5f} Hz in {search_data.n_sfts} SFTs; the "
                f"bank is laid out on {self.n_band} bins from {self.freq_low:.5f} Hz "
                f"in {self.n_sfts} SFTs"
            )
        layout = self.layout
        alpha = float(layout.bank.alpha[sky_idx])
        delta = float(layout.bank.delta[sky_idx])
        sft_weights = search_data.sft_weights(alpha, delta)
        detector_powers = []
        for name, sft in search_data.sfts.items():
            detector_power = weighted_excess_power_per_reference(
                sft_time_series=search_data.sft_time_series[name],
                floor=search_data.floor[name],
                velocity=sft.velocity,
                doppler_references=layout.doppler_references,
                transformed_start_idxs=layout.transformed_start_idxs,
                n_transformed_bins=layout.n_transformed_bins,
                tsft=search_data.tsft,
                alpha=alpha,
                delta=delta,
                sft_weights=sft_weights[name],
                mean_power=search_data.mean_power[name],
            )
            detector_powers.append(detector_power)
        # the detectors joined along the SFT axis, in the order of the SFT times
        weighted_excess_power = jnp.concatenate(detector_powers, axis=1)
        return weighted_excess_power

    def modulation_spectrum(
        self,
        weighted_excess_power: Float[Array, "n_sky n_ref n_sft n_transformed_bin"],
        sky_idxs: Int[np.ndarray, " n_sky"],
        *,
        position: Float[Array, "n_sft 3"],
    ) -> Complex[Array, "n_sky n_ref n_nu n_transformed_bin"]:
        """Transform a sky batch along time, for every trial period at once.

        Args:
            weighted_excess_power: The Doppler-corrected band of each sky point.
            sky_idxs: Indices of the sky points in the bank.
            position: Detector position `r/c` at each SFT [s].

        Returns:
            The modulation spectrum at each sky point and Doppler reference.
        """
        bank = self.layout.bank
        grid = self.modulation_grid
        solar_roemer_delays = solar_roemer_delay(
            position,
            alpha=jnp.asarray(bank.alpha[sky_idxs]),
            delta=jnp.asarray(bank.delta[sky_idxs]),
        )
        spectrum = modulation_spectrum(
            weighted_excess_power=weighted_excess_power,
            solar_roemer_delays=solar_roemer_delays,
            grid_idxs=grid.grid_idxs,
            grid_fractions=grid.grid_fractions,
            grid_correction=grid.grid_correction,
            time_step=grid.time_step,
            n_fft=grid.n_fft,
            n_nu=grid.n_nu,
        )
        return spectrum

    def data_harmonics(
        self,
        spectrum: Complex[Array, "n_sky n_ref n_nu n_transformed_bin"],
        omega2_class: int,
        template_batch: TemplateBatch,
    ) -> Complex[Array, "n_sky n_ref n_batch_period n_harmonic n_transformed_bin"]:
        """One template batch's data harmonics, from a sky batch's spectrum.

        Args:
            spectrum: The modulation spectrum of each sky point.
            omega2_class: Omega^2 class of the sky batch's points.
            template_batch: The template batch whose periods are read.

        Returns:
            `F[j, k]` at each sky point, Doppler reference and trial period.
        """
        grid = self.modulation_grid
        batch_data_harmonics = data_harmonics(
            spectrum=spectrum,
            nu_idxs=grid.nu_idxs,
            nu_weights=grid.nu_weights,
            factors=grid.factors,
            omega2_class=omega2_class,
            period_start_idx=template_batch.period_start_idx,
            period_batch_size=self.layout.period_batch_size,
            j_max=template_batch.j_max,
        )
        return batch_data_harmonics

    def match(
        self,
        data_harmonics: Complex[
            Array, "n_ref n_batch_period n_harmonic n_transformed_bin"
        ],
        sky_shifts: SkyShifts,
        batch_idx: int,
        period_depth_mask: Bool[Array, "n_batch_period n_batch_depth"],
        f0_mask: Bool[Array, " n_f0"],
    ) -> tuple[
        Float[Array, "n_toplist n_kept"],
        Int[Array, "n_toplist n_kept"],
        Int[Array, "n_toplist n_kept"],
    ]:
        """Match one template batch at one sky point and keep each toplist's top.

        Args:
            data_harmonics: `F[j, k]` of the batch's periods at the sky point, per
                Doppler reference.
            sky_shifts: How the sky point moves the base grids.
            batch_idx: Index of the template batch.
            period_depth_mask: Whether each batch's (period, depth) is searched.
            f0_mask: Whether each f0 point is searched.

        Returns:
            Per toplist, the top statistics, their flat index into the batch's
                templates, and their orbital phase index.
        """
        layout = self.layout
        max_statistic, phase_idxs = matched_filter_grid(
            data_harmonics=data_harmonics,
            placed_harmonics=self.placed_template_harmonics,
            window_start_idxs=layout.window_start_idxs,
            group_f0_idxs=layout.group_f0_idxs,
            group_doppler_reference_idxs=layout.group_doppler_reference_idxs,
            group_f0_bin_fraction_idxs=layout.group_f0_bin_fraction_idxs,
            modulation_depth_start_idx=layout.template_batches[
                batch_idx
            ].modulation_depth_start_idx,
            whole_bin_shifts=sky_shifts.whole_bin_shifts[batch_idx],
            f0_bin_fraction_shifts=sky_shifts.f0_bin_fraction_shifts[batch_idx],
            depth_classes=sky_shifts.depth_classes[batch_idx],
            n_f0_bin_fractions=layout.f0_bin_fractions.size,
            n_batch_depths=layout.n_batch_depths,
            n_phi=layout.n_phi,
            f0_batch_size=self.config.f0_batch_size,
        )
        return top_k_templates(
            max_statistic=max_statistic,
            phase_idxs=phase_idxs,
            ap_in_range=sky_shifts.ap_in_range[batch_idx] & period_depth_mask,
            f0_mask=f0_mask,
            toplist_f0_idxs=self.toplist_f0_idxs,
            n_top=self.n_top,
        )

    def _unpack_top_k(
        self,
        top_k: tuple[
            Float[Array, "n_toplist n_kept"],
            Int[Array, "n_toplist n_kept"],
            Int[Array, "n_toplist n_kept"],
        ],
        batch_idx: int,
        sky_idx: int,
    ) -> Iterator[TopTemplates]:
        """Yield one match's top templates, one TopTemplates per toplist.

        Args:
            top_k: Per toplist, the top statistics, their flat index into the
                batch's templates, and their orbital phase index.
            batch_idx: Index of the template batch matched.
            sky_idx: Index of the sky point in the bank.

        Yields:
            The toplist's top templates, as indices on the bank's base grids.
        """
        layout = self.layout
        template_batch = layout.template_batches[batch_idx]
        n_f0 = layout.bank.f0.size
        max_statistic, flat_idxs, phase_idxs = (np.asarray(array) for array in top_k)
        # top_k ranks NaN above every number, so any NaN among the searched
        # templates is in the kept top
        if np.isnan(max_statistic).any():
            raise ValueError(
                f"NaN statistic at sky point {sky_idx}, template batch {batch_idx}"
            )
        f0_idxs, period_offsets, modulation_depth_offsets = np.unravel_index(
            flat_idxs,
            (n_f0, layout.period_batch_size, layout.n_batch_depths),
        )
        for toplist_idx in range(max_statistic.shape[0]):
            period_idxs = template_batch.period_start_idx + period_offsets[toplist_idx]
            modulation_depth_idxs = (
                template_batch.modulation_depth_start_idx
                + modulation_depth_offsets[toplist_idx]
            )
            doppler_references = self.f0_doppler_references[f0_idxs[toplist_idx]]
            yield TopTemplates(
                sky_idx=sky_idx,
                toplist_idx=toplist_idx,
                max_statistic=max_statistic[toplist_idx],
                f0_idxs=f0_idxs[toplist_idx],
                period_idxs=period_idxs,
                modulation_depth_idxs=modulation_depth_idxs,
                phase_idxs=phase_idxs[toplist_idx],
                doppler_references=doppler_references,
                n_phi=layout.n_phi,
            )

    def search_sky_batch(
        self,
        search_data: SearchData,
        sky_idxs: Int[np.ndarray, " n_sky"],
        *,
        template_mask: TemplateMask,
    ) -> Iterator[TopTemplates]:
        """Search a batch of sky points and yield each match's top templates.

        Args:
            search_data: The data searched, loaded on the band the bank is laid
                out on.
            sky_idxs: Indices of the sky points in the bank, all of one omega^2 class.
            template_mask: Which of the bank's templates are searched.

        Yields:
            One TopTemplates per (searched template batch, sky point, toplist).
        """
        bank = self.layout.bank
        period_depth_mask = (
            template_mask.period_mask[:, None]
            & template_mask.modulation_depth_mask[None, :]
        )
        batch_period_depth_masks = self.layout.batch_windows(
            period_depth_mask, fill_value=False
        )
        f0_mask = jnp.asarray(template_mask.f0_mask)
        omega2_class = int(bank.omega2_class[sky_idxs[0]])
        weighted_excess_power = jnp.stack(
            [self.doppler_correct(search_data, int(sky_idx)) for sky_idx in sky_idxs]
        )
        spectrum = self.modulation_spectrum(
            weighted_excess_power=weighted_excess_power,
            sky_idxs=sky_idxs,
            position=search_data.position,
        )
        sky_shifts = [self.layout.sky_shifts(int(sky_idx)) for sky_idx in sky_idxs]
        previous_unpack = None
        for batch_idx, template_batch in enumerate(self.layout.template_batches):
            if not batch_period_depth_masks[batch_idx].any():
                continue
            batch_period_depth_mask = jnp.asarray(batch_period_depth_masks[batch_idx])
            batch_data_harmonics = self.data_harmonics(
                spectrum=spectrum,
                omega2_class=omega2_class,
                template_batch=template_batch,
            )
            for batch_sky_idx, sky_idx in enumerate(sky_idxs):
                top_k = self.match(
                    data_harmonics=batch_data_harmonics[batch_sky_idx],
                    sky_shifts=sky_shifts[batch_sky_idx],
                    batch_idx=batch_idx,
                    period_depth_mask=batch_period_depth_mask,
                    f0_mask=f0_mask,
                )
                for array in top_k:
                    array.copy_to_host_async()
                if previous_unpack is not None:
                    # work on the host while the device runs this match
                    yield from previous_unpack()
                previous_unpack = partial(
                    self._unpack_top_k,
                    top_k=top_k,
                    batch_idx=batch_idx,
                    sky_idx=int(sky_idx),
                )
        # the last match
        if previous_unpack is not None:
            yield from previous_unpack()
