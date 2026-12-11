"""Command line: `firespread <step> [options]`. Run `firespread --help`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from . import config as config_mod


def _fire_steps(cfg, fire_ids, steps, args):
    from . import (
        fuel_moisture,
        lfmc_check,
        live_fuel_moisture,
        samples,
        spread_engine,
        stack,
        stations,
        surface_spread,
        weather,
    )

    for fid in fire_ids:
        for step in steps:
            if step == "stack":
                stack.run(cfg, fid, landfire_dir=args.landfire_dir)
            elif step == "weather":
                weather.run(cfg, fid, max_hours=args.max_hours, retry_missing=args.retry_missing)
            elif step == "stations":
                stations.run(cfg, fid, networks=args.networks, refresh=args.refresh)
            elif step == "fuel-moisture":
                fuel_moisture.run(cfg, fid, max_cells=args.max_cells, all_cells=args.all_cells)
            elif step == "live-fuel-moisture":
                live_fuel_moisture.run(cfg, fid)
            elif step == "lfmc-check":
                lfmc_check.run(cfg, fid)
            elif step == "surface-spread":
                surface_spread.run(cfg, fid)
            elif step == "build-samples":
                samples.run(cfg, fid)
            elif step == "physics":
                if getattr(args, "spotting", False):
                    cfg.physics.spotting = True
                spread_engine.run(cfg, fid, factor_stack=getattr(args, "factor_stack", False))
            elif step == "windninja":
                from . import windninja

                windninja.run(cfg, fid, max_times=args.max_times, workers=args.workers)


def _train(cfg, args) -> None:
    import json

    from . import logs, ml

    run_dir = cfg.outputs_dir / "training" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    log_ = logs.setup(cfg.outputs_dir / "logs", f"train_{args.run}")
    sample_dir = args.samples_dir or cfg.processed_dir / "fires"
    fires = ml.load_shards(sample_dir, cfg.outputs_dir / "split.csv")
    counts = {s: sum(f.split == s for f in fires) for s in ("train", "val", "test")}
    log_.info("Loaded %s fires from %s; phys_prob: %s", counts, sample_dir, ml.PHYS_PROB in fires[0].channels)
    if args.summary_only:
        modes = [m for m in args.modes if not m.startswith("hybrid") or ml.PHYS_PROB in fires[0].channels]
        results = {}
        for m in modes:
            for s in args.seeds:
                p = run_dir / f"{m}_s{s}" / f"{m}_results.json"
                if p.exists():
                    results[f"{m}_s{s}"] = json.loads(p.read_text())
    else:
        results = ml.run_experiments(
            fires, run_dir, args.modes, args.seeds, log=log_.info, epochs=args.epochs, batch=args.batch
        )
    if results:
        table = ml.summarize_runs(results, fires, run_dir)
        log_.info("\n%s\nSaved to %s", table.to_string(), run_dir)


def _evaluate(cfg, args) -> None:
    from . import logs, ml, spatial_eval

    run_dir = cfg.outputs_dir / "training" / args.run
    log_ = logs.setup(cfg.outputs_dir / "logs", f"evaluate_{args.run}")
    fires = ml.load_shards(args.samples_dir or cfg.processed_dir / "fires", cfg.outputs_dir / "split.csv")
    table = spatial_eval.run(fires, run_dir, log=log_.info)
    log_.info("\n%s\nSaved to %s", table.to_string(), run_dir)


def _independent(cfg, args) -> None:
    from . import independent, logs

    log_ = logs.setup(cfg.outputs_dir / "logs", f"independent_{args.run}")
    table = independent.run(
        cfg,
        run=args.run,
        fire_ids=args.fire_id,
        source=args.source,
        sample_dir=args.samples_dir,
        logf=log_.info,
    )
    log_.info("\n%s\nSaved to %s", table.to_string(), cfg.outputs_dir / "training" / args.run)


def _figures(cfg, args) -> None:
    from . import figures, logs

    log_ = logs.setup(cfg.outputs_dir / "logs", "figures")
    made = figures.run(
        cfg.outputs_dir,
        run=args.run,
        ablation=args.ablation,
        maps=[] if args.no_maps else args.maps,
        seed=args.seed,
        sample_dir=args.samples_dir or cfg.processed_dir / "fires",
        log=log_.info,
    )
    log_.info("%d figures in %s", len(made), cfg.outputs_dir / "figures")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="firespread", description="Hybrid wildfire spread modeling pipeline")
    ap.add_argument("--version", action="version", version=f"firespread {__version__}")
    ap.add_argument("--config", type=Path, help="pipeline YAML (default: config/pipeline.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inspect", help="list layers/columns/CRS of the source datasets")
    sub.add_parser("socal", help="filter Largefire to the Southern California study area")
    sub.add_parser("test-fires", help="match FRAP named fires to Largefire fire IDs")
    sub.add_parser("split", help="train/val/test split by fire")
    sub.add_parser("validate", help="check every fire's outputs; writes outputs/validation_report.json")

    def fire_parser(name, help_):
        p = sub.add_parser(name, help=help_)
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--fire-id", type=int, nargs="+", help="one or more fire IDs")
        g.add_argument("--all", action="store_true", help="every fire listed in the config")
        return p

    p = fire_parser("stack", "30 m grid, terrain, perimeters, LANDFIRE fuels")
    p.add_argument("--landfire-dir", type=Path, help="override the LANDFIRE folder chosen by fire year")
    p = fire_parser("weather", "hourly HRRR weather cube")
    p.add_argument("--max-hours", type=int, help="only the first N hours (quick test)")
    p.add_argument("--retry-missing", action="store_true", help="re-check hours the archive lacked last time")
    p = fire_parser("stations", "check HRRR against ASOS/RAWS stations")
    p.add_argument("--networks", nargs="+", default=["asos", "raws"], choices=["asos", "raws"])
    p.add_argument("--refresh", action="store_true", help="ignore cached station downloads")
    p = fire_parser("fuel-moisture", "hourly Nelson dead fuel moisture (NFDRS4)")
    p.add_argument(
        "--max-cells", type=int, default=0, help="only N cells nearest ignition; writes *.test.zarr"
    )
    p.add_argument("--all-cells", action="store_true", help="include ocean cells")
    fire_parser("live-fuel-moisture", "daily live herbaceous/woody fuel moisture (NFDRS4 GSI, gridMET)")
    fire_parser("lfmc-check", "compare live fuel moisture with Globe-LFMC field samples (chamise)")
    fire_parser("build-samples", "ML training samples (360 m grid, one per perimeter step)")
    p = fire_parser("windninja", "terrain-adjusted winds (WindNinja runs from HRRR; resumable)")
    p.add_argument("--max-times", type=int, help="only the next N run times (timing test)")
    p.add_argument("--workers", type=int, help="parallel WindNinja processes (default windninja.workers)")
    p = fire_parser("physics", "physics-only spread forecast per step (writes phys_prob into the samples)")
    p.add_argument("--spotting", action="store_true", help="ember spotting on (overrides physics.spotting)")
    p.add_argument(
        "--factor-stack",
        action="store_true",
        help="also write phys_stack: forecasts at every physics.stack_factors value (for hybrid_fuel)",
    )
    p = sub.add_parser(
        "train",
        help="train ml / physics_features / hybrid / hybrid_fuel x seeds on the local GPU (needs the ml extra)",
    )
    p.add_argument("--run", default="run_02", help="results go to outputs/training/<run>/")
    p.add_argument("--modes", nargs="+", default=["ml", "physics_features", "hybrid"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 2026])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--samples-dir",
        type=Path,
        help="folder of <id>.zarr shards or of <id>/samples/samples.zarr (default: data/processed/fires)",
    )
    p.add_argument("--summary-only", action="store_true", help="only rebuild the tables from finished runs")
    p = sub.add_parser(
        "evaluate", help="displacement-tolerant scores (tolerance F1, Fractions Skill Score) of trained runs"
    )
    p.add_argument("--run", default="run_02", help="outputs/training/<run>/")
    p.add_argument("--samples-dir", type=Path, help="as for train (default: data/processed/fires)")
    p = sub.add_parser("independent", help="score labels and models against GeoMAC incident perimeters")
    p.add_argument("--run", default="run_02", help="trained run whose checkpoints are scored")
    p.add_argument("--fire-id", type=int, nargs="+", help="fires to check (default: all val and test fires)")
    p.add_argument(
        "--source", type=Path, help="GeoMAC vector file (zip/gdb/gpkg/shp); default: download once"
    )
    p.add_argument("--samples-dir", type=Path, help="as for train (default: data/processed/fires)")
    p = sub.add_parser("figures", help="report figures (PNG + CSV) from finished runs into outputs/figures/")
    p.add_argument("--run", default="run_02", help="main run: per-fire bars, growth, maps, training, FSS")
    p.add_argument(
        "--ablation",
        nargs="+",
        help="run:mode:label entries for the ablation figure (default: run_02 hybrid, run_03 hybrid, "
        "run_05 hybrid_fuel)",
    )
    p.add_argument("--maps", nargs="+", help="fireID:step pairs to map (default: 4299:9 3922:0, the surges)")
    p.add_argument("--no-maps", action="store_true", help="skip the maps (they load samples and checkpoints)")
    p.add_argument("--seed", type=int, default=42, help="model seed shown in the maps")
    p.add_argument("--samples-dir", type=Path, help="as for train (default: data/processed/fires)")
    p = sub.add_parser("calibrate-physics", help="fit the ROS adjustment factor on training fires")
    p.add_argument(
        "--steps", type=int, help="training steps to sample (0 = all); default physics.calib_steps"
    )
    p.add_argument("--spotting", action="store_true", help="ember spotting on (overrides physics.spotting)")
    p.add_argument(
        "--factors", type=float, nargs="+", help="ROS factors to try (default physics.calib_factors)"
    )
    p.add_argument("--spot-fracs", type=float, nargs="+", help="spot fractions to try with --spotting")
    fire_parser("surface-spread", "Rothermel spread per perimeter step + check against observed advance")
    p = fire_parser(
        "run-fire", "stack -> weather -> stations -> fuel-moisture -> live-fuel-moisture -> surface-spread"
    )
    p.add_argument("--landfire-dir", type=Path)
    p = fire_parser("publish", "publish observed (or --predicted) perimeters to ArcGIS Online (needs arcgis)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="prepare the GeoPackage only")
    p.add_argument(
        "--predicted", action="store_true", help="publish the predict-perimeters GeoPackage instead"
    )
    p.add_argument("--run", default="run_02", help="with --predicted: which run's predictions")
    p = fire_parser(
        "predict-perimeters", "forecast polygons per step and model, for maps (needs the ml extra)"
    )
    p.add_argument("--run", default="run_02", help="trained run whose checkpoints are used")
    p.add_argument("--seed", type=int, default=42, help="model seed")
    p.add_argument(
        "--models",
        nargs="+",
        default=["physics", "ml", "hybrid"],
        help="physics, ml, physics_features, hybrid",
    )
    p.add_argument("--samples-dir", type=Path, help="as for train (default: data/processed/fires)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = config_mod.load(args.config)
    fire_ids = cfg.fires if getattr(args, "all", False) else getattr(args, "fire_id", None)
    try:
        if args.cmd == "inspect":
            from .catalog import inspect_sources

            inspect_sources(cfg)
        elif args.cmd == "socal":
            from .catalog import filter_socal

            filter_socal(cfg)
        elif args.cmd == "test-fires":
            from .catalog import find_test_fires

            find_test_fires(cfg)
        elif args.cmd == "split":
            from .split import make_split

            make_split(cfg)
        elif args.cmd == "train":
            _train(cfg, args)
        elif args.cmd == "evaluate":
            _evaluate(cfg, args)
        elif args.cmd == "figures":
            _figures(cfg, args)
        elif args.cmd == "independent":
            _independent(cfg, args)
        elif args.cmd == "calibrate-physics":
            from . import spread_engine

            if args.steps is not None:
                cfg.physics.calib_steps = args.steps
            if args.spotting:
                cfg.physics.spotting = True
            if args.factors:
                cfg.physics.calib_factors = args.factors
            if args.spot_fracs:
                cfg.physics.calib_spot_fracs = args.spot_fracs
            spread_engine.calibrate(cfg)
        elif args.cmd == "validate":
            from . import validate

            problems = validate.run(cfg)
            return 1 if problems else 0
        elif args.cmd == "publish":
            from . import publish

            for fid in fire_ids:
                publish.run(
                    cfg,
                    fid,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                    predicted=args.predicted,
                    run_name=args.run,
                )
        elif args.cmd == "predict-perimeters":
            from . import logs, predictions

            for fid in fire_ids:
                log_ = logs.setup(cfg.outputs_dir / "logs", "predict_perimeters", fid)
                predictions.run(
                    cfg,
                    fid,
                    run=args.run,
                    seed=args.seed,
                    models=args.models,
                    sample_dir=args.samples_dir,
                    logf=log_.info,
                )
        elif args.cmd == "run-fire":
            defaults = argparse.Namespace(
                landfire_dir=args.landfire_dir,
                max_hours=None,
                retry_missing=False,
                networks=["asos", "raws"],
                refresh=False,
                max_cells=0,
                all_cells=False,
            )
            _fire_steps(
                cfg,
                fire_ids,
                ["stack", "weather", "stations", "fuel-moisture", "live-fuel-moisture", "surface-spread"],
                defaults,
            )
        else:
            _fire_steps(cfg, fire_ids, [args.cmd], args)
    except (RuntimeError, FileNotFoundError, KeyError, ValueError) as e:
        import logging

        logging.getLogger("firespread").error("FAILED: %s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
