"""The search loop: a template bank searched on one band, sky batch by sky batch."""

from collections.abc import Iterator
from functools import partial
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Complex, Float, Int, Shaped

from jpec.bank.template_bank import TemplateBank, TemplateMask
from jpec.config import SearchLoopConfig
from jpec.detector.doppler import solar_roemer_delay
from jpec.engine.candidates import TopTemplates
from jpec.engine.data import SearchData
from jpec.engine.layout import TemplateBatch, bank_layout, f0_idxs_per_toplist
from jpec.engine.match import (
    matched_filter_grid,
    placed_template_harmonics,
    template_harmonics_at_depths,
    template_norms_squared,
    top_k_templates,
)
from jpec.engine.transform import (
    data_harmonics_per_sky_point,
    modulation_spectrum_per_sky_point,
    weighted_excess_power_per_reference,
)
from jpec.stat.data_harmonics import data_harmonics_plan


def padded_windows(
    values: Shaped[np.ndarray, "n_row n_col"],
    *,
    start_idxs: Int[np.ndarray, " n_window"],
    window_size: int,
    fill_value: int,
) -> Shaped[np.ndarray, "n_window window_size n_col"]:
    """Windows of `window_size` rows, one per start, padded past the last row.

    Args:
        values: The array, windowed along its rows.
        start_idxs: First row of each window.
        window_size: Number of rows in each window.
        fill_value: What the rows past the array's last row read.

    Returns:
        The windows, stacked.
    """
    n_rows, n_cols = values.shape
    padded = np.full(
        (n_rows + window_size - 1, n_cols), fill_value, dtype=values.dtype
    )
    padded[:n_rows] = values
    windows = []
    for start_idx in start_idxs:
        windows.append(padded[start_idx : start_idx + window_size])
    return np.stack(windows)


def window_columns(
    values: Shaped[np.ndarray, "n_window n_row n_col"],
    *,
    start_idxs: Int[np.ndarray, " n_window"],
    window_size: int,
) -> Shaped[np.ndarray, "n_window n_row window_size"]:
    """Each window's own `window_size` columns, from its own start.

    Args:
        values: One array per window.
        start_idxs: First column of each window.
        window_size: Number of columns in each window.

    Returns:
        The windows, stacked.
    """
    windows = []
    for window_idx, start_idx in enumerate(start_idxs):
        windows.append(values[window_idx, :, start_idx : start_idx + window_size])
    return np.stack(windows)


class SkyShifts(NamedTuple):
    """One sky point's grid shifts, depth classes and ap mask, per template batch.

    Attributes:
        whole_bin_shifts: Whole bins each (period, modulation depth) moves its f0
            grid by.
        f0_bin_fraction_shifts: Bin fractions each (period, modulation depth) moves
            its f0 grid by, past the whole bins.
        depth_classes: Depth class of each period.
        ap_in_range: Whether each (period, modulation depth) has ap in its ap block.
    """

    whole_bin_shifts: Int[
        Array, "n_batch n_batch_period n_batch_depth"
    ]
    f0_bin_fraction_shifts: Int[Array, "n_batch n_batch_period n_batch_depth"]
    depth_classes: Int[Array, "n_batch n_batch_period"]
    ap_in_range: Bool[Array, "n_batch n_batch_period n_batch_depth"]


class BandSearch:
    """A template bank searched on one loaded band.

    Attributes:
        search_data: The loaded band searched.
        config: How the search loop batches its work.
        n_top: Number of templates each match keeps per toplist.
        layout: Where the bank's templates read from the band, and their batches.
        toplist_f0_idxs: The base f0 points of each toplist, padded with `n_f0`.
        placed_template_harmonics: Each template's harmonics `tau[j, k]` at every
            bin fraction and whole-bin placement in a window `n_pad` bins wider,
            zero outside it, on the device.
        template_norms_squared: Each template's squared norm over its first
            harmonics, harmonic by harmonic, on the device.
        harmonics_plan: Where the SFTs sit on the modulation spectrum's time grid
            and where each trial period's harmonics read it, per omega^2 class.
        f0_doppler_references: Frequency each base f0 point is Doppler-corrected at
            [Hz].
        ap_in_range_per_classes: Each template batch's ap mask, per combination of a
            sky point's classes, filled as sky points need them.
    """

    def __init__(
        self,
        bank: TemplateBank,
        search_data: SearchData,
        config: SearchLoopConfig,
        *,
        n_top: int,
        toplist_f0_edges: Float[np.ndarray, " n_toplist_edge"],
    ) -> None:
        """Lay a bank out on a band and build its template harmonics and phases.

        Args:
            bank: The template bank searched.
            search_data: The loaded band searched.
            config: How the search loop batches its work.
            n_top: Number of templates each match keeps per toplist.
            toplist_f0_edges: Edges of the toplists' f0 intervals [Hz], low to high.
        """
        self.search_data = search_data
        self.config = config
        self.n_top = n_top
        self.layout = bank_layout(
            bank,
            freq_low=search_data.freq_low,
            n_band_bins=search_data.n_band_bins,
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
        # tau[j, k] per (bin fraction, depth class, modulation depth)
        templates_per_fraction = []
        for f0_bin_fraction in layout.f0_bin_fractions:
            fraction_templates = template_harmonics_at_depths(
                bin_offsets=jnp.asarray(layout.bin_offsets - f0_bin_fraction),
                modulation_depth_bins=jnp.asarray(depth_bins.ravel()),
                n_theta=layout.n_theta,
                j_max=layout.j_max,
                window=bank.window,
                batch_size=config.modulation_depth_batch_size,
            )
            templates_per_fraction.append(
                fraction_templates.reshape(*depth_bins.shape, layout.j_max, -1)
            )
        templates = jnp.stack(templates_per_fraction)
        self.placed_template_harmonics = placed_template_harmonics(
            templates, n_pad=layout.n_pad
        )
        self.template_norms_squared = template_norms_squared(templates)
        # no sky position's Roemer delay exceeds the detector's distance from the
        # barycenter [light-s]
        detector_distances = np.linalg.norm(np.asarray(search_data.position), axis=1)
        max_delay = float(detector_distances.max())
        batch_j_max = [batch.j_max for batch in layout.template_batches]
        self.harmonics_plan = data_harmonics_plan(
            times=search_data.times,
            omega=layout.omega,
            j_max=max(batch_j_max),
            max_delay=max_delay,
        )
        self.f0_doppler_references = np.asarray(layout.doppler_references)[
            np.asarray(layout.doppler_reference_idxs)
        ]
        self.ap_in_range_per_classes: dict[
            tuple[int, ...],
            Bool[Array, "n_batch n_batch_period n_batch_depth"],
        ] = {}

    def sky_shifts(self, sky_idx: int) -> SkyShifts:
        """How one sky point moves the base grids.

        Args:
            sky_idx: Index of the sky point in the bank.

        Returns:
            The shifts, over every template batch.
        """
        layout = self.layout
        bank = layout.bank
        n_f0_bin_fractions = layout.f0_bin_fractions.size
        # the f0 shift [Hz] counted in steps of 1 / n_f0_bin_fractions bin, rounded
        # (one bin is 1 / tsft Hz): s // n_f0_bin_fractions whole bins and
        # s % n_f0_bin_fractions bin fractions
        f0_fraction_steps = np.rint(
            bank.f0_shift(sky_idx) * bank.tsft * n_f0_bin_fractions
        ).astype(np.int32)  # (n_period, n_depth)
        period_start_idxs = layout.batch_period_start_idxs
        # each batch's run of periods, padded past the last period:
        # (n_batch, period_batch_size, n_depth)
        batch_f0_fraction_steps = padded_windows(
            f0_fraction_steps,
            start_idxs=period_start_idxs,
            window_size=layout.period_batch_size,
            fill_value=0,
        )
        # cut to each batch's depth window: (n_batch, period_batch_size, n_batch_depths)
        batch_f0_fraction_steps = window_columns(
            batch_f0_fraction_steps,
            start_idxs=layout.batch_depth_start_idxs,
            window_size=layout.n_batch_depths,
        )
        omega2_class = int(bank.omega2_class[sky_idx])
        depth_class = bank.depth_class(sky_idx)  # (n_period,)
        # each batch's run of periods, padded past the last period:
        # (n_batch, period_batch_size, 1)
        depth_class_windows = padded_windows(
            depth_class.astype(np.int32)[:, None],
            start_idxs=period_start_idxs,
            window_size=layout.period_batch_size,
            fill_value=0,
        )
        depth_classes = depth_class_windows[:, :, 0]  # (n_batch, period_batch_size)
        # the mask depends on the sky point only through its classes
        classes = (omega2_class, *depth_class.tolist())
        if classes not in self.ap_in_range_per_classes:
            self.ap_in_range_per_classes[classes] = jnp.asarray(
                layout.ap_in_range(omega2_class, depth_class)
            )
        whole_bin_shifts = batch_f0_fraction_steps // n_f0_bin_fractions
        f0_bin_fraction_shifts = batch_f0_fraction_steps % n_f0_bin_fractions
        return SkyShifts(
            whole_bin_shifts=jnp.asarray(whole_bin_shifts),
            f0_bin_fraction_shifts=jnp.asarray(f0_bin_fraction_shifts),
            depth_classes=jnp.asarray(depth_classes),
            ap_in_range=self.ap_in_range_per_classes[classes],
        )

    def doppler_correct(
        self, sky_idx: int
    ) -> Float[Array, "n_ref n_sft n_transformed_bin"]:
        """Correct the band toward one sky point at every Doppler reference.

        Args:
            sky_idx: Index of the sky point in the bank.

        Returns:
            The weighted excess power at each Doppler reference, over the bins the
                transform reads.
        """
        search_data = self.search_data
        layout = self.layout
        alpha = float(layout.bank.alpha[sky_idx])
        delta = float(layout.bank.delta[sky_idx])
        return weighted_excess_power_per_reference(
            sft_time_series=search_data.sft_time_series,
            floor=search_data.floor,
            velocity_per_detector=search_data.velocity_per_detector,
            doppler_references=layout.doppler_references,
            transformed_start_idxs=layout.transformed_start_idxs,
            n_transformed_bins=layout.n_transformed_bins,
            tsft=search_data.tsft,
            alpha=alpha,
            delta=delta,
            sft_weights=search_data.sft_weights(alpha, delta),
            mean_power=search_data.mean_power,
        )

    def modulation_spectrum(
        self,
        weighted_excess_power: Float[
            Array, "n_sky n_ref n_sft n_transformed_bin"
        ],
        solar_roemer_delays: Float[Array, "n_sky n_sft"],
    ) -> Complex[Array, "n_sky n_ref n_nu n_transformed_bin"]:
        """Transform a sky batch along time, for every trial period at once.

        Args:
            weighted_excess_power: The Doppler-corrected band of each sky point.
            solar_roemer_delays: Solar System Roemer delay at each sky point and SFT
                [s].

        Returns:
            The modulation spectrum at each sky point and Doppler reference.
        """
        plan = self.harmonics_plan
        return modulation_spectrum_per_sky_point(
            weighted_excess_power=weighted_excess_power,
            solar_roemer_delays=solar_roemer_delays,
            grid_idxs=plan.grid_idxs,
            grid_fractions=plan.grid_fractions,
            grid_correction=plan.grid_correction,
            time_step=plan.time_step,
            n_fft=plan.n_fft,
            n_nu=plan.n_nu,
        )

    def transform(
        self,
        spectrum: Complex[Array, "n_sky n_ref n_nu n_transformed_bin"],
        omega2_class: int,
        template_batch: TemplateBatch,
    ) -> Complex[
        Array, "n_sky n_ref n_batch_period n_harmonic n_transformed_bin"
    ]:
        """Read one template batch's data harmonics from a sky batch's spectrum.

        Args:
            spectrum: The modulation spectrum of each sky point.
            omega2_class: Omega^2 class of the sky batch's points.
            template_batch: The template batch whose periods are read.

        Returns:
            `F[j, k]` at each sky point, Doppler reference and trial period.
        """
        plan = self.harmonics_plan
        return data_harmonics_per_sky_point(
            spectrum=spectrum,
            nu_idxs=plan.nu_idxs,
            nu_weights=plan.nu_weights,
            factors=plan.factors,
            omega2_class=omega2_class,
            period_start_idx=template_batch.period_start_idx,
            period_batch_size=self.layout.period_batch_size,
            j_max=template_batch.j_max,
        )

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
            norms_squared=self.template_norms_squared,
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
        sky_idxs: Int[np.ndarray, " n_sky"],
        *,
        template_mask: TemplateMask,
    ) -> Iterator[TopTemplates]:
        """Search a batch of sky points and yield each match's top templates.

        Args:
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
        # each batch's window of the mask, cut as sky_shifts() cuts the f0 shifts
        period_depth_masks = padded_windows(
            period_depth_mask,
            start_idxs=self.layout.batch_period_start_idxs,
            window_size=self.layout.period_batch_size,
            fill_value=False,
        )  # (n_batch, period_batch_size, n_depth)
        batch_period_depth_masks = window_columns(
            period_depth_masks,
            start_idxs=self.layout.batch_depth_start_idxs,
            window_size=self.layout.n_batch_depths,
        )  # (n_batch, period_batch_size, n_batch_depths)
        f0_mask = jnp.asarray(template_mask.f0_mask)
        omega2_class = int(bank.omega2_class[sky_idxs[0]])
        solar_roemer_delays = solar_roemer_delay(
            self.search_data.position,
            alpha=jnp.asarray(bank.alpha[sky_idxs]),
            delta=jnp.asarray(bank.delta[sky_idxs]),
        )
        weighted_excess_power = jnp.stack(
            [self.doppler_correct(int(sky_idx)) for sky_idx in sky_idxs]
        )
        spectrum = self.modulation_spectrum(
            weighted_excess_power=weighted_excess_power,
            solar_roemer_delays=solar_roemer_delays,
        )
        sky_shifts = [self.sky_shifts(int(sky_idx)) for sky_idx in sky_idxs]
        previous_unpack = None
        for batch_idx, template_batch in enumerate(self.layout.template_batches):
            if not batch_period_depth_masks[batch_idx].any():
                continue
            batch_period_depth_mask = jnp.asarray(batch_period_depth_masks[batch_idx])
            data_harmonics = self.transform(
                spectrum=spectrum,
                omega2_class=omega2_class,
                template_batch=template_batch,
            )
            for batch_sky_idx, sky_idx in enumerate(sky_idxs):
                top_k = self.match(
                    data_harmonics=data_harmonics[batch_sky_idx],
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
