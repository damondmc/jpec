"""What the search loop scores, and what is kept of it."""

from typing import NamedTuple

import numpy as np
from jaxtyping import Float, Int

from jpec.bank.template_bank import TemplateBank
from jpec.constant import DAY
from jpec.params import Parameters


class Candidate(NamedTuple):
    """One template and what it scored; the statistic leads, so candidates order by it.

    Attributes:
        statistic: Maximum of `S` over the orbital phase.
        parameters: The template, its `phi_b` where that maximum sits.
        doppler_reference: Frequency the template's band was Doppler-corrected at
            [Hz].
    """

    statistic: float
    parameters: Parameters
    doppler_reference: float

    def to_dict(self) -> dict[str, float]:
        """Convert the candidate to a dictionary."""
        return {
            "f0": float(self.parameters.f0),
            "ap": float(self.parameters.ap),
            "period_days": float(self.parameters.period) / DAY,
            "phi_b": float(self.parameters.phi_b),
            "alpha": float(self.parameters.alpha),
            "delta": float(self.parameters.delta),
            "S": self.statistic,
            "doppler_reference": self.doppler_reference,
        }


class TopTemplates(NamedTuple):
    """The top in-range templates of one toplist's f0 points in one match.

    Attributes:
        sky_idx: Index of the sky point in the bank.
        toplist_idx: Index of the toplist whose f0 points they are.
        max_statistic: Maximum of `S` over the orbital phase, top first;
            `-inf` once the in-range templates run out.
        f0_idxs: Index of each template's point on the bank's base f0 grid.
        period_idxs: Index of its point on the base omega^2 grid.
        modulation_depth_idxs: Index of its point on the base modulation-depth grid.
        phase_idxs: Index of the orbital phase its maximum sits at.
        doppler_references: Frequency its band was Doppler-corrected at [Hz].
        n_phi: Number of orbital phases the statistic was read at.
    """

    sky_idx: int
    toplist_idx: int
    max_statistic: Float[np.ndarray, " n_top"]
    f0_idxs: Int[np.ndarray, " n_top"]
    period_idxs: Int[np.ndarray, " n_top"]
    modulation_depth_idxs: Int[np.ndarray, " n_top"]
    phase_idxs: Int[np.ndarray, " n_top"]
    doppler_references: Float[np.ndarray, " n_top"]
    n_phi: int


class Toplist:
    """The top templates, at most `n_toplist`, kept as arrays of bank indices."""

    def __init__(self, n_toplist: int) -> None:
        """Start the toplist empty.

        Args:
            n_toplist: Number of templates kept.
        """
        self.n_toplist = n_toplist
        self.n_phi = 0
        self.threshold = -np.inf
        self.statistic = np.empty(0)
        self.sky_idxs = np.empty(0, dtype=int)
        self.f0_idxs = np.empty(0, dtype=int)
        self.period_idxs = np.empty(0, dtype=int)
        self.modulation_depth_idxs = np.empty(0, dtype=int)
        self.phase_idxs = np.empty(0, dtype=int)
        self.doppler_references = np.empty(0)

    @property
    def n_kept(self) -> int:
        """Number of templates the toplist holds once trimmed."""
        n_kept = min(self.statistic.size, self.n_toplist)
        return n_kept

    def add_top(self, top: TopTemplates) -> None:
        """Keep every one of the top templates that beats the threshold.

        Args:
            top: The top templates of one match, top first.
        """
        self.n_phi = top.n_phi
        # top first, so the ones that beat the threshold lead
        n_new = int(np.searchsorted(-top.max_statistic, -self.threshold, side="left"))
        finite = np.isfinite(top.max_statistic[:n_new])
        new_sky_idxs = np.full(n_new, top.sky_idx)
        self.statistic = np.concatenate(
            [self.statistic, top.max_statistic[:n_new][finite]]
        )
        self.sky_idxs = np.concatenate([self.sky_idxs, new_sky_idxs[finite]])
        self.f0_idxs = np.concatenate([self.f0_idxs, top.f0_idxs[:n_new][finite]])
        self.period_idxs = np.concatenate(
            [self.period_idxs, top.period_idxs[:n_new][finite]]
        )
        self.modulation_depth_idxs = np.concatenate(
            [self.modulation_depth_idxs, top.modulation_depth_idxs[:n_new][finite]]
        )
        self.phase_idxs = np.concatenate(
            [self.phase_idxs, top.phase_idxs[:n_new][finite]]
        )
        self.doppler_references = np.concatenate(
            [self.doppler_references, top.doppler_references[:n_new][finite]]
        )
        # trimmed once the arrays hold twice the toplist, so each template is
        # copied a few times at most
        if self.statistic.size > 2 * self.n_toplist:
            self._trim()

    def _trim(self) -> None:
        """Cut the arrays back to the top `n_toplist` and raise the threshold."""
        partitioned = np.argpartition(-self.statistic, self.n_toplist - 1)
        kept_idxs = partitioned[: self.n_toplist]
        self.statistic = self.statistic[kept_idxs]
        self.sky_idxs = self.sky_idxs[kept_idxs]
        self.f0_idxs = self.f0_idxs[kept_idxs]
        self.period_idxs = self.period_idxs[kept_idxs]
        self.modulation_depth_idxs = self.modulation_depth_idxs[kept_idxs]
        self.phase_idxs = self.phase_idxs[kept_idxs]
        self.doppler_references = self.doppler_references[kept_idxs]
        self.threshold = float(self.statistic.min())

    def descending(self, bank: TemplateBank) -> list[Candidate]:
        """What it kept, top first, as candidates.

        Args:
            bank: The bank the templates were scored on.

        Returns:
            The kept templates' statistics and parameters.
        """
        if self.statistic.size > self.n_toplist:
            self._trim()
        order = np.argsort(-self.statistic, kind="stable")
        kept = bank.parameter_arrays(
            sky_idxs=self.sky_idxs[order],
            f0_idxs=self.f0_idxs[order],
            period_idxs=self.period_idxs[order],
            modulation_depth_idxs=self.modulation_depth_idxs[order],
            phase_idxs=self.phase_idxs[order],
            n_phi=self.n_phi,
        )
        rows = zip(
            self.statistic[order].tolist(),
            self.doppler_references[order].tolist(),
            kept["f0"].tolist(),
            kept["ap"].tolist(),
            kept["period"].tolist(),
            kept["phi_b"].tolist(),
            kept["alpha"].tolist(),
            kept["delta"].tolist(),
            strict=True,
        )
        candidates = []
        for statistic, reference, f0, ap, period, phi_b, alpha, delta in rows:
            parameters = Parameters(
                f0=f0, ap=ap, period=period, phi_b=phi_b, alpha=alpha, delta=delta
            )
            candidate = Candidate(
                statistic=statistic,
                parameters=parameters,
                doppler_reference=reference,
            )
            candidates.append(candidate)
        return candidates
