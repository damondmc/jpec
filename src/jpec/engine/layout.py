"""Where a bank's templates read from one loaded band, and how their work is batched."""

import math
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, Shaped

from jpec.bank.template_bank import TemplateBank
from jpec.constant import ARC_PAD_BINS, V_MAX
from jpec.waveform.harmonics import (
    harmonic_count,
    phase_count,
    template_harmonics,
    theta_sample_count,
)
from jpec.waveform.plane import arc_bin_offsets
from jpec.waveform.window import Window, freq_bin_curvature

# a batch's harmonic count is rounded up to a multiple of this
HARMONIC_COUNT_STEP = 32


class TemplateBatch(NamedTuple):
    """Trial periods and the modulation depths holding their in-range templates.

    Attributes:
        period_start_idx: First trial period of the batch.
        period_stop_idx: One past its last.
        modulation_depth_start_idx: First modulation depth of the window.
        j_max: Highest harmonic the batch is read and matched with.
    """

    period_start_idx: int
    period_stop_idx: int
    modulation_depth_start_idx: int
    j_max: int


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

    whole_bin_shifts: Int[Array, "n_batch n_batch_period n_batch_depth"]
    f0_bin_fraction_shifts: Int[Array, "n_batch n_batch_period n_batch_depth"]
    depth_classes: Int[Array, "n_batch n_batch_period"]
    ap_in_range: Bool[Array, "n_batch n_batch_period n_batch_depth"]


class BankLayout(NamedTuple):
    """A bank's layout on one band: f0 windows, references, bin fractions and batches.

    Attributes:
        bank: The template bank laid out.
        transformed_start_idxs: First band bin each Doppler reference transforms.
        n_transformed_bins: Number of bins every reference transforms.
        window_start_idxs: First bin of each f0 point's template window, counted from
            its reference's transformed start.
        doppler_references: Frequency of each Doppler reference [Hz].
        doppler_reference_idxs: Which Doppler reference each f0 point reads.
        f0_bin_fractions: Where in its frequency bin a template's f0 is built, from
            the bin's centre [bins].
        f0_bin_fraction_idxs: Which f0 bin fraction each f0 point takes.
        group_f0_idxs: The f0 points of each (reference, bin fraction) group.
        group_doppler_reference_idxs: The reference each group reads.
        group_f0_bin_fraction_idxs: The bin fraction each group takes before any shift.
        bin_offsets: Bin centres of every template window, offsets from f0 [bins].
        j_max: Highest harmonic a template is built with.
        n_theta: Number of orbital phases a template is sampled at for its harmonics.
        n_pad: Number of bins each window is widened by for the f0 shifts.
        omega: Orbital angular frequency of each trial period per omega^2 class
            [rad/s].
        template_batches: The batches of trial periods.
        period_batch_size: Number of trial periods per batch.
        n_batch_depths: Number of modulation depths every batch is matched
            against.
        n_phi: Number of orbital phases the statistic is read at.
    """

    bank: TemplateBank
    transformed_start_idxs: Int[Array, " n_ref"]
    n_transformed_bins: int
    window_start_idxs: Int[Array, " n_f0"]
    doppler_references: Float[Array, " n_ref"]
    doppler_reference_idxs: Int[Array, " n_f0"]
    f0_bin_fractions: Float[np.ndarray, " n_f0_bin_fraction"]
    f0_bin_fraction_idxs: Int[Array, " n_f0"]
    group_f0_idxs: Int[Array, "n_group n_member"]
    group_doppler_reference_idxs: Int[Array, " n_group"]
    group_f0_bin_fraction_idxs: Int[Array, " n_group"]
    bin_offsets: Float[np.ndarray, " n_freq"]
    j_max: int
    n_theta: int
    n_pad: int
    omega: Float[np.ndarray, "n_class n_period"]
    template_batches: list[TemplateBatch]
    period_batch_size: int
    n_batch_depths: int
    n_phi: int

    def sky_batches(
        self, sky_batch_size: int, sky_mask: Bool[np.ndarray, " n_sky"]
    ) -> list[Int[np.ndarray, " n_sky"]]:
        """The bank's searched sky points in batches, each of one omega^2 class.

        Args:
            sky_batch_size: Number of sky points per batch, at most.
            sky_mask: Whether each sky point is searched.

        Returns:
            The sky indices of each batch, class after class, increasing within one.
        """
        omega2_class = self.bank.omega2_class
        batches = []
        for class_idx in range(self.omega.shape[0]):
            sky_idxs = np.flatnonzero((omega2_class == class_idx) & sky_mask)
            batches.extend(
                sky_idxs[start_idx : start_idx + sky_batch_size]
                for start_idx in range(0, sky_idxs.size, sky_batch_size)
            )
        return batches

    def batch_period_windows(
        self,
        values: Shaped[np.ndarray, "n_period n_col"],
        *,
        fill_value: int,
    ) -> Shaped[np.ndarray, "n_batch n_batch_period n_col"]:
        """Each template batch's run of `period_batch_size` periods of a table.

        Args:
            values: The table, one row per trial period.
            fill_value: What the rows past the last trial period read.

        Returns:
            The runs, stacked.
        """
        n_periods, n_cols = values.shape
        padded = np.full(
            (n_periods + self.period_batch_size - 1, n_cols),
            fill_value,
            dtype=values.dtype,
        )
        padded[:n_periods] = values
        windows = []
        for batch in self.template_batches:
            start_idx = batch.period_start_idx
            windows.append(padded[start_idx : start_idx + self.period_batch_size])
        period_windows = np.stack(windows)
        return period_windows

    def batch_windows(
        self,
        values: Shaped[np.ndarray, "n_period n_depth"],
        *,
        fill_value: int,
    ) -> Shaped[np.ndarray, "n_batch n_batch_period n_batch_depth"]:
        """Each template batch's periods and depth window of a (period, depth) table.

        Args:
            values: The table, one row per trial period and one column per
                modulation depth.
            fill_value: What the rows past the last trial period read.

        Returns:
            The windows, stacked.
        """
        period_windows = self.batch_period_windows(values, fill_value=fill_value)
        windows = []
        for batch_idx, batch in enumerate(self.template_batches):
            start_idx = batch.modulation_depth_start_idx
            depth_idxs = slice(start_idx, start_idx + self.n_batch_depths)
            windows.append(period_windows[batch_idx, :, depth_idxs])
        batch_windows = np.stack(windows)
        return batch_windows

    @property
    def max_batch_j_max(self) -> int:
        """Highest harmonic any template batch is read and matched with."""
        batch_j_max = [batch.j_max for batch in self.template_batches]
        highest_j_max = max(batch_j_max)
        return highest_j_max

    def ap_in_range(
        self, omega2_class: int, depth_class: Int[np.ndarray, " n_period"]
    ) -> Bool[np.ndarray, "n_batch n_batch_period n_batch_depth"]:
        """Whether each (period, modulation depth) of each batch has ap in range.

        Args:
            omega2_class: Index of the sky point's omega^2 shift fraction.
            depth_class: Index of each period's depth shift fraction at the sky
                point.

        Returns:
            The mask over each batch's full run of periods and its window's depths,
                False past the batch's last period.
        """
        bank_ap_in_range = self.bank.ap_in_range(omega2_class, depth_class)
        ap_in_range = np.zeros(
            (len(self.template_batches), self.period_batch_size, self.n_batch_depths),
            dtype=bool,
        )
        for batch_idx, batch in enumerate(self.template_batches):
            period_idxs = slice(batch.period_start_idx, batch.period_stop_idx)
            depth_start_idx = batch.modulation_depth_start_idx
            depth_idxs = slice(depth_start_idx, depth_start_idx + self.n_batch_depths)
            n_batch_periods = batch.period_stop_idx - batch.period_start_idx
            ap_in_range[batch_idx, :n_batch_periods] = bank_ap_in_range[
                period_idxs, depth_idxs
            ]
        return ap_in_range

    def sky_shifts(self, sky_idx: int) -> SkyShifts:
        """How one sky point moves the base grids.

        Args:
            sky_idx: Index of the sky point in the bank.

        Returns:
            The shifts, over every template batch.
        """
        bank = self.bank
        n_f0_bin_fractions = self.f0_bin_fractions.size
        # the f0 shift [Hz] counted in steps of 1 / n_f0_bin_fractions bin, rounded
        # (one bin is 1 / tsft Hz): s // n_f0_bin_fractions whole bins and
        # s % n_f0_bin_fractions bin fractions
        f0_fraction_steps = np.rint(
            bank.f0_shift(sky_idx) * bank.tsft * n_f0_bin_fractions
        ).astype(np.int32)  # (n_period, n_depth)
        batch_f0_fraction_steps = self.batch_windows(f0_fraction_steps, fill_value=0)
        depth_class = bank.depth_class(sky_idx)  # (n_period,)
        depth_class_windows = self.batch_period_windows(
            depth_class.astype(np.int32)[:, None], fill_value=0
        )
        depth_classes = depth_class_windows[:, :, 0]
        omega2_class = int(bank.omega2_class[sky_idx])
        ap_in_range = self.ap_in_range(omega2_class, depth_class)
        whole_bin_shifts = batch_f0_fraction_steps // n_f0_bin_fractions
        f0_bin_fraction_shifts = batch_f0_fraction_steps % n_f0_bin_fractions
        sky_shifts = SkyShifts(
            whole_bin_shifts=jnp.asarray(whole_bin_shifts),
            f0_bin_fraction_shifts=jnp.asarray(f0_bin_fraction_shifts),
            depth_classes=jnp.asarray(depth_classes),
            ap_in_range=jnp.asarray(ap_in_range),
        )
        return sky_shifts


def split_periods(
    ap_in_range: Bool[np.ndarray, "n_period n_depth"],
    ap_block_idxs: Int[np.ndarray, " n_period"],
    depth_j_max: Int[np.ndarray, " n_depth"],
    batch_size: int,
) -> tuple[list[TemplateBatch], int]:
    """Periods of one ap block, `batch_size` at a time, with the depths each matches.

    Args:
        ap_in_range: Whether each (period, modulation depth) lies in its ap block.
        ap_block_idxs: The ap block each period belongs to, ap block after ap block.
        depth_j_max: Highest harmonic each modulation depth's templates need.
        batch_size: Number of trial periods per template batch.

    Returns:
        The batches that hold an in-range template, and the modulation depths every one
            of them is matched against.
    """
    n_periods, n_modulation_depths = ap_in_range.shape
    # batches never span two ap blocks: each block's periods run [start, stop)
    block_starts = np.flatnonzero(np.diff(ap_block_idxs, prepend=ap_block_idxs[0] - 1))
    block_stops = np.append(block_starts[1:], n_periods)
    template_batches = []
    n_batch_depths = 0
    for block_start, block_stop in zip(block_starts.tolist(), block_stops.tolist()):
        # the block's periods, batch_size at a time; the last batch may be shorter
        for period_start_idx in range(block_start, block_stop, batch_size):
            period_stop_idx = min(period_start_idx + batch_size, block_stop)
            depth_idxs = np.flatnonzero(
                ap_in_range[period_start_idx:period_stop_idx].any(axis=0)
            )
            # periods past the box, as an injection bank's edge has
            if depth_idxs.size == 0:
                continue
            start_idx, stop_idx = int(depth_idxs[0]), int(depth_idxs[-1]) + 1
            j_max = int(depth_j_max[depth_idxs].max())
            template_batches.append(
                TemplateBatch(
                    period_start_idx=period_start_idx,
                    period_stop_idx=period_stop_idx,
                    modulation_depth_start_idx=start_idx,
                    j_max=j_max,
                )
            )
            n_batch_depths = max(n_batch_depths, stop_idx - start_idx)
    # every batch matches the widest batch's number of depths, so one that would run
    # past the last modulation depth starts lower
    max_start_idx = n_modulation_depths - n_batch_depths
    return [
        batch._replace(
            modulation_depth_start_idx=min(
                batch.modulation_depth_start_idx, max_start_idx
            )
        )
        for batch in template_batches
    ], n_batch_depths


def f0_groups(
    doppler_reference_idxs: Int[np.ndarray, " n_f0"],
    f0_bin_fraction_idxs: Int[np.ndarray, " n_f0"],
) -> tuple[
    Int[np.ndarray, "n_group n_member"],
    Int[np.ndarray, " n_group"],
    Int[np.ndarray, " n_group"],
]:
    """The f0 points that read one reference at one bin fraction, padded to one size.

    Args:
        doppler_reference_idxs: The reference each f0 point reads.
        f0_bin_fraction_idxs: The bin fraction each f0 point takes.

    Returns:
        Each group's f0 points, its last repeated to the largest group's size, and
            each group's reference and bin fraction.
    """
    group_keys = sorted(
        set(
            zip(
                doppler_reference_idxs.tolist(),
                f0_bin_fraction_idxs.tolist(),
                strict=True,
            )
        )
    )
    members = [
        np.flatnonzero(
            (doppler_reference_idxs == reference_idx)
            & (f0_bin_fraction_idxs == fraction_idx)
        )
        for reference_idx, fraction_idx in group_keys
    ]
    n_members = max(member.size for member in members)
    group_f0_idxs = np.stack(
        [
            np.pad(member, (0, n_members - member.size), mode="edge")
            for member in members
        ]
    )
    group_doppler_reference_idxs = np.array(
        [reference_idx for reference_idx, _ in group_keys]
    )
    group_f0_bin_fraction_idxs = np.array(
        [fraction_idx for _, fraction_idx in group_keys]
    )
    return group_f0_idxs, group_doppler_reference_idxs, group_f0_bin_fraction_idxs


def doppler_reference_count(
    f0_width: float, *, tsft: float, window: Window, doppler_mismatch: float
) -> int:
    """Number of Doppler references needed to hold a bank's offsets to the mismatch.

    Each reference serves the f0 span

        f0_width_per_reference = 2 sqrt(mu_doppler / g_freq_bin) / (V_MAX tsft)

    centred on it.

    Args:
        f0_width: Span of the bank's f0 points [Hz].
        tsft: SFT length [s].
        window: The window the SFTs were made with.
        doppler_mismatch: Largest mismatch an offset from a reference may leave,
            `mu_doppler`.

    Returns:
        The count, at least 1.
    """
    g_freq_bin = freq_bin_curvature(window)
    f0_width_per_reference = (
        2.0 * math.sqrt(doppler_mismatch / g_freq_bin) / (V_MAX * tsft)
    )
    n_doppler_refs = max(1, math.ceil(f0_width / f0_width_per_reference))
    return n_doppler_refs


def freq_band_edges(
    f0_low: float, f0_high: float, *, max_modulation_depth: float, tsft: float
) -> tuple[float, float]:
    """The band a search over [f0_low, f0_high] reads, with Doppler shift and window.

    Args:
        f0_low: Lowest template f0 [Hz].
        f0_high: Highest template f0, with its shift [Hz].
        max_modulation_depth: Deepest template depth, with its shift [Hz].
        tsft: SFT length [s].

    Returns:
        The band's low and high edge [Hz].
    """
    n_window_bins = arc_bin_offsets(
        max_modulation_depth * tsft, pad_bins=ARC_PAD_BINS
    ).shape[0]
    n_doppler_bins = math.ceil(f0_high * V_MAX * tsft)
    # a window of 2h + 1 bins runs h bins below its nearest bin and h + 1 from it up;
    # the f0 shift is read in whole bins, up to one past f0_high
    n_low_bins = n_doppler_bins + n_window_bins // 2
    n_high_bins = n_doppler_bins + (n_window_bins - n_window_bins // 2) + 1
    freq_low = f0_low - n_low_bins / tsft
    freq_high = f0_high + n_high_bins / tsft
    return freq_low, freq_high


def bank_layout(
    bank: TemplateBank,
    *,
    freq_low: float,
    n_band: int,
    n_f0_bin_fractions: int,
    period_batch_size: int,
    harmonic_fraction: float,
    phase_mismatch: float,
    doppler_mismatch: float,
) -> BankLayout:
    """A bank's layout on one band: all the loop needs but data and harmonics.

    Args:
        bank: The template bank to lay out.
        freq_low: First frequency of the loaded band [Hz].
        n_band: Number of bins the loaded band holds.
        n_f0_bin_fractions: Number of bin fractions across one bin the templates are
            built at.
        period_batch_size: Number of trial periods per template batch.
        harmonic_fraction: Share of each modulation depth's harmonics matched.
        phase_mismatch: Largest mismatch the orbital phase grid may leave.
        doppler_mismatch: Largest mismatch an f0 point's offset from its Doppler
            reference may leave.

    Returns:
        The bank with its base f0 points placed on the band, their references and
            bin fractions chosen, and its periods batched.
    """
    tsft = bank.tsft
    f0 = bank.f0
    # templates are built one depth step past the deepest base depth, which holds
    # every depth class
    deepest_depth_bins = bank.max_modulation_depth * tsft
    j_max = harmonic_count(deepest_depth_bins)
    n_theta = theta_sample_count(j_max)
    bin_offsets = np.asarray(arc_bin_offsets(deepest_depth_bins, pad_bins=ARC_PAD_BINS))
    # a template at bin fraction index i < n moved by u = rint(f0_shift tsft n) bin
    # fractions, f0_shift in [0, f0_step], sits (i + u) // n bins past its window start;
    # u <= f0_step tsft n + 1/2, so (i + u) / n < f0_step tsft + 1 and the placement
    # is at most ceil(f0_step tsft)
    n_pad = math.ceil(bank.f0_step * tsft)
    # an f0 point is a whole-bin slice of the band plus a bin fraction the template
    # carries
    bins_from_freq_low = (f0 - freq_low) * tsft
    nearest_bin_idx = np.round(bins_from_freq_low).astype(int)
    exact_f0_bin_fractions = bins_from_freq_low - nearest_bin_idx  # in [-0.5, 0.5]
    band_window_start_idxs = nearest_bin_idx + int(bin_offsets[0])
    n_window_bins = bin_offsets.shape[0]
    # each window is read n_pad bins wider; dynamic_slice clamps a window that runs
    # off the band instead of failing
    if (
        band_window_start_idxs.min() < 0
        or band_window_start_idxs.max() + n_window_bins + n_pad > n_band
    ):
        windows_low = freq_low + band_window_start_idxs.min() / tsft
        windows_high = (
            freq_low + (band_window_start_idxs.max() + n_window_bins + n_pad) / tsft
        )
        raise ValueError(
            f"the bank's windows [{windows_low:.5f}, {windows_high:.5f}] Hz are not "
            f"in the data [{freq_low:.5f}, {freq_low + n_band / tsft:.5f}] Hz"
        )
    # Doppler references at the centres of equal pieces of the f0 range; each f0 point
    # takes the nearest
    n_doppler_refs = doppler_reference_count(
        float(f0[-1] - f0[0]),
        tsft=tsft,
        window=bank.window,
        doppler_mismatch=doppler_mismatch,
    )
    reference_centres = (np.arange(n_doppler_refs) + 0.5) / n_doppler_refs
    doppler_references = f0[0] + reference_centres * (f0[-1] - f0[0])
    doppler_reference_idxs = np.argmin(
        np.abs(doppler_references[None, :] - f0[:, None]), axis=1
    )

    # each reference transforms only the bins its own f0 points' windows read, every
    # reference the same count so they stack into one array
    #
    #   band:            [------------------------------------------------]
    #   reference 0:       [== its f0 points' windows ==]
    #   reference 1:                          [== its f0 points' windows ==]
    #                      ^ transformed_start_idxs[0]
    #                      |---- n_transformed_bins ----|
    #
    # a reference whose bins would run past the band starts lower; window_start_idxs
    # is then counted from the f0 point's own reference's start
    starts_per_reference = [
        band_window_start_idxs[doppler_reference_idxs == reference_idx]
        for reference_idx in range(n_doppler_refs)
    ]
    n_transformed_bins = (
        n_window_bins
        + n_pad
        + max(int(starts.max() - starts.min()) for starts in starts_per_reference)
    )
    transformed_start_idxs = np.array(
        [
            min(int(starts.min()), n_band - n_transformed_bins)
            for starts in starts_per_reference
        ]
    )
    window_start_idxs = (
        band_window_start_idxs - transformed_start_idxs[doppler_reference_idxs]
    )

    # bin fractions on one fixed grid across a bin; each f0 point takes the nearest to
    # its exact one, and a shift moves it along the whole grid
    f0_bin_fractions = (np.arange(n_f0_bin_fractions) + 0.5) / n_f0_bin_fractions - 0.5
    f0_bin_fraction_idxs = np.argmin(
        np.abs(f0_bin_fractions[None, :] - exact_f0_bin_fractions[:, None]), axis=1
    )
    group_f0_idxs, group_doppler_reference_idxs, group_f0_bin_fraction_idxs = f0_groups(
        doppler_reference_idxs=doppler_reference_idxs,
        f0_bin_fraction_idxs=f0_bin_fraction_idxs,
    )
    # no wider than the bank, as a bank around one source is
    n_periods = bank.omega2.size
    period_batch_size = min(period_batch_size, n_periods)
    # each depth's share of its harmonics at its deepest depth class, rounded up to
    # the step and at most j_max
    deepest_class_depth_bins = (
        bank.modulation_depth_at(np.asarray(bank.depth_shift_fractions.size - 1)) * tsft
    )
    depth_j_kept = [
        harmonic_count(float(depth_bins), harmonic_fraction=harmonic_fraction)
        for depth_bins in deepest_class_depth_bins
    ]
    depth_j_max = np.array(
        [
            min(HARMONIC_COUNT_STEP * math.ceil(j_kept / HARMONIC_COUNT_STEP), j_max)
            for j_kept in depth_j_kept
        ]
    )
    # in range at any omega^2 class and any depth class, which each period takes
    # independently of the others
    n_omega2_classes = bank.omega2_shift_fractions.size
    ap_in_range = np.zeros((n_periods, bank.modulation_depth.size), dtype=bool)
    for omega2_class in range(n_omega2_classes):
        for depth_class in range(bank.depth_shift_fractions.size):
            ap_in_range |= bank.ap_in_range(
                omega2_class, np.full(n_periods, depth_class)
            )
    template_batches, n_batch_depths = split_periods(
        ap_in_range=ap_in_range,
        ap_block_idxs=bank.ap_block_idxs,
        depth_j_max=depth_j_max,
        batch_size=period_batch_size,
    )
    max_batch_j_max = max(batch.j_max for batch in template_batches)
    # for n_phi: the deepest template, up to the highest harmonic any batch matches
    _template = np.asarray(
        template_harmonics(
            jnp.asarray(bin_offsets),
            modulation_depth_bins=deepest_depth_bins,
            n_theta=n_theta,
            j_max=max_batch_j_max,
            window=bank.window,
            j_kept=harmonic_count(
                deepest_depth_bins, harmonic_fraction=harmonic_fraction
            ),
        )
    )
    n_phi = phase_count(
        (np.abs(_template) ** 2).sum(axis=1),
        phase_mismatch=phase_mismatch,
    )
    # each omega^2 class's periods, padded so the last few periods can be passed with
    # the same batch size
    omega = np.stack(
        [
            np.pad(bank.omega_at(omega2_class), (0, period_batch_size - 1), mode="edge")
            for omega2_class in range(n_omega2_classes)
        ]
    )
    return BankLayout(
        bank=bank,
        transformed_start_idxs=jnp.asarray(transformed_start_idxs),
        n_transformed_bins=n_transformed_bins,
        window_start_idxs=jnp.asarray(window_start_idxs),
        doppler_references=jnp.asarray(doppler_references),
        doppler_reference_idxs=jnp.asarray(doppler_reference_idxs),
        f0_bin_fractions=f0_bin_fractions,
        f0_bin_fraction_idxs=jnp.asarray(f0_bin_fraction_idxs),
        group_f0_idxs=jnp.asarray(group_f0_idxs),
        group_doppler_reference_idxs=jnp.asarray(group_doppler_reference_idxs),
        group_f0_bin_fraction_idxs=jnp.asarray(group_f0_bin_fraction_idxs),
        bin_offsets=bin_offsets,
        j_max=j_max,
        n_theta=n_theta,
        n_pad=n_pad,
        omega=omega,
        template_batches=template_batches,
        period_batch_size=period_batch_size,
        n_batch_depths=n_batch_depths,
        n_phi=n_phi,
    )
