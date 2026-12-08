r"""Sensitivity depth of the search on real SFTs, measured by injection.

Usage:

  jpec sensitivity --setup setup/runs/<campaign>/injection_204_mu0.8_setup.json \
      --platform gpu --seed 0 --output results
"""

import argparse
import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from jpec.bank.template_bank import TemplateBank
from jpec.bank.tiling import LatticeTiling
from jpec.config import InjectionSetup, read_json
from jpec.constant import DAY
from jpec.engine.data import SearchData
from jpec.engine.loop import BandSearch
from jpec.injection.makefakedata import (
    makefakedata_command_sft_data,
    makefakedata_sft_data,
)
from jpec.injection.population import draw_injections
from jpec.injection.signal import (
    sft_with_simulated_signal,
    simulated_signal_sft_data,
)
from jpec.pipelines.monitor import RunLogger
from jpec.stat.efficiency import fit_efficiency

# injections searched between two progress lines of the log
N_INJECTIONS_PER_PROGRESS_LINE = 100
# a source's SFT data at unit strain, by --signal name
SIGNAL_SFT_DATA = {
    "closed-form": simulated_signal_sft_data,
    "makefakedata": makefakedata_sft_data,
    "makefakedata-command": makefakedata_command_sft_data,
}


def measure_sensitivity_depth(
    run_logger: RunLogger, setup: InjectionSetup, args: argparse.Namespace
) -> None:
    """Inject sources, search around each, and fit the sensitivity depth per threshold.

    Args:
        run_logger: The run's log and output.
        setup: The injection setup.
        args: The parsed flags, carrying `setup`, `seed` and `signal`.
    """
    started = time.perf_counter()
    trials_config = setup.trials
    search_loop_config = setup.search_loop

    search_data = SearchData.load(
        setup.data,
        setup.files,
        setup.freq_low,
        setup.freq_high,
        floor_width=search_loop_config.floor_width,
        floor_batch_size=search_loop_config.floor_batch_size,
    )

    # sample the injection population
    prior = setup.parameter_space.prior()
    key = jax.random.key(args.seed)
    injections = draw_injections(
        prior,
        cos_iota=trials_config.cos_iota,
        psi=trials_config.psi,
        key=key,
        n_injections=trials_config.n_injections,
    )
    # one h0 per injection, its sensitivity depth uniform in log over the range
    low_depth, high_depth = trials_config.sensitivity_depth
    h0 = search_data.sqrt_sn / np.exp(
        np.asarray(
            jax.random.uniform(
                jax.random.fold_in(key, 1),
                (len(injections),),
                minval=np.log(low_depth),
                maxval=np.log(high_depth),
            ),
            dtype=np.float64,
        )
    )

    thresholds = setup.thresholds
    run_logger.injection_summary(
        setup, search_data, setup_path=args.setup, seed=args.seed
    )
    run_logger.info(f"Signal: {args.signal}")
    signal_sft_data = SIGNAL_SFT_DATA[args.signal]

    # the search job's bank over the prior and its search, built once
    tiling = LatticeTiling.from_dict(setup.tiling)
    bank = TemplateBank.over_f0_interval(
        tiling,
        f0_low=prior.f0[0],
        f0_high=prior.f0[1],
        velocity=search_data.velocity,
        window=setup.data.window,
    )
    band_search = BandSearch(
        bank,
        search_data,
        search_loop_config,
        n_top=1,
        toplist_f0_edges=np.array([-np.inf, np.inf]),
    )
    # the noise SFTs on the device once, each injection added to them there
    noise_sfts = []
    for sft in search_data.sfts:
        noise_sfts.append(replace(sft, sft_data=jnp.asarray(sft.sft_data)))
    # noise + h0 x signal over the loaded band, its floor taken before the injection,
    # then the bank's templates around the source, the top in-range one kept
    top_statistic = np.full(len(injections), -np.inf)
    for injection_idx, (injection, injection_h0) in enumerate(
        zip(injections, h0, strict=True)
    ):
        injected_sfts = []
        for noise_sft in noise_sfts:
            unit_injection_sft = signal_sft_data(
                noise_sft, injection, t_ref=search_data.t_ref
            )
            injected_sft = sft_with_simulated_signal(
                noise_sft, unit_injection_sft, h0=float(injection_h0)
            )
            injected_sfts.append(injected_sft)
        band_search.search_data = SearchData(
            injected_sfts, floor=search_data.floor, t_ref=search_data.t_ref
        )
        template_mask = bank.templates_around(
            tiling,
            injection.parameters,
            velocity=search_data.velocity,
            n_sky_neighbours=trials_config.n_sky_neighbours,
            n_steps=trials_config.n_steps,
        )
        sky_batches = band_search.layout.sky_batches(
            search_loop_config.sky_batch_size, template_mask.sky_mask
        )
        for sky_idxs in sky_batches:
            for top in band_search.search_sky_batch(
                sky_idxs, template_mask=template_mask
            ):
                top_statistic[injection_idx] = max(
                    top_statistic[injection_idx], float(top.max_statistic[0])
                )
        n_searched = injection_idx + 1
        if n_searched % N_INJECTIONS_PER_PROGRESS_LINE == 0:
            run_logger.info(
                f"  {n_searched} / {len(injections)} injections searched, "
                f"{time.perf_counter() - started:.0f} s"
            )

    # per threshold, the sigmoid of the recoveries against h0, read at the efficiency;
    # NaN where every injection is recovered or none is
    h0_ul = np.full(len(thresholds), np.nan)
    h0_ul_error = np.full(len(thresholds), np.nan)
    for threshold_idx, threshold in enumerate(thresholds):
        recovered = top_statistic >= threshold
        if recovered.all() or not recovered.any():
            continue
        fit = fit_efficiency(h0, recovered)
        h0_ul[threshold_idx], h0_ul_error[threshold_idx] = (
            float(value) for value in fit.h0_at(setup.efficiency)
        )
    elapsed = time.perf_counter() - started

    sensitivity_depth = search_data.sqrt_sn / h0_ul
    sensitivity_depth_error = search_data.sqrt_sn * h0_ul_error / h0_ul**2
    for threshold, threshold_depth, threshold_depth_error, threshold_h0_ul in zip(
        thresholds, sensitivity_depth, sensitivity_depth_error, h0_ul, strict=True
    ):
        run_logger.info(
            f"Sensitivity depth at S {threshold:.4g}: {threshold_depth:.1f} "
            f"+- {threshold_depth_error:.1f} (h0_ul {threshold_h0_ul:.3e}), "
            f"{np.mean(top_statistic >= threshold):.1%} of the injections recovered"
        )
    run_logger.info(f"Done: time used {elapsed:.1f} s")

    run_logger.save_result(
        f"sensitivity_mu{setup.tiling['mismatch']:g}",
        {
            "setup": args.setup,
            "seed": args.seed,
            "signal": args.signal,
            "mismatch": setup.tiling["mismatch"],
            "thresholds": thresholds,
            "t_ref": search_data.t_ref,
            "sqrt_sn": search_data.sqrt_sn,
            "search_loop": search_loop_config.model_dump(),
            "efficiency": setup.efficiency,
            "seconds": elapsed,
            "injections": [
                {
                    "f0": float(injection.parameters.f0),
                    "ap": float(injection.parameters.ap),
                    "period_days": float(injection.parameters.period) / DAY,
                    "phi_b": float(injection.parameters.phi_b),
                    "alpha": float(injection.parameters.alpha),
                    "delta": float(injection.parameters.delta),
                    "cos_iota": float(injection.orientation.cos_iota),
                    "psi": float(injection.orientation.psi),
                }
                for injection in injections
            ],
            # per injection
            "h0": h0.tolist(),
            "top_statistic": top_statistic.tolist(),
            # [threshold, injection]
            "recovered": [
                (top_statistic >= threshold).tolist() for threshold in thresholds
            ],
            # per threshold
            "h0_ul": h0_ul.tolist(),
            "h0_ul_error": h0_ul_error.tolist(),
            "sensitivity_depth": sensitivity_depth.tolist(),
            "sensitivity_depth_error": sensitivity_depth_error.tolist(),
        },
    )


def run(args: argparse.Namespace) -> None:
    """Measure the sensitivity depth at the setup's mismatch, one per threshold.

    Args:
        args: The parsed flags.
    """
    run_logger = RunLogger(
        "sensitivity", args.output, platform=args.platform, x64=False
    )
    measure_sensitivity_depth(run_logger, read_json(args.setup, InjectionSetup), args)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the command's flags.

    Args:
        parser: The command's parser.
    """
    parser.add_argument(
        "--platform",
        choices=["cpu", "gpu"],
        default=None,
        help="JAX backend; default is whatever JAX picks",
    )
    parser.add_argument(
        "--output", default="results", help="directory the JSON result is written into"
    )
    parser.add_argument("--setup", required=True, help="jpec injection-setup result")
    parser.add_argument("--seed", type=int, default=0, help="seed of the drawn sources")
    parser.add_argument(
        "--signal",
        choices=list(SIGNAL_SFT_DATA),
        default="closed-form",
        help="how the source's SFT data is made",
    )
