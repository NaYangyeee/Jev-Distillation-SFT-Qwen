"""Offline-first Project 03 CLI. Use a fresh output path per snapshot."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .contract import load_jsonl
from .p3_consensus import publish, reconcile, verify_accepted
from .p3_dataset import export_dataset
from .p3_packets import (GENERATORS, LEDGER, bundle_tasks, clean_generation, prepare_e1, read_packet, ticket,
                         write_generation)
from .p3_providers import collect, from_jev, import_results, read_cache, validate_record
from .validate import write_jsonl


def import_shards(rows, inputs, provider, model, cache):
    ids = {ticket(row): row["id"] for row in rows}
    entries = []
    for path in inputs:
        if path.resolve() == cache.resolve():
            raise ValueError("form and cache must be separate files")
        for record in load_jsonl(path):
            blind_id = record.get("sample_id")
            if blind_id not in ids:
                raise ValueError(f"{path}: unknown blinded sample ID")
            entries.append({**record, "sample_id": ids[blind_id]})
    if not entries:
        raise ValueError("empty import")
    with TemporaryDirectory() as directory:
        staging = Path(directory) / "responses.jsonl"
        write_jsonl(staging, entries)
        return import_results(rows, staging, provider, model, cache)


def run(args):
    if args.command == "prepare":
        return prepare_e1(args.output, ledger=args.ledger, size=args.size, passed_pilot=args.passed_pilot)
    if args.command == "bundle":
        return bundle_tasks(args.packet, args.output)
    if args.command == "generation":
        return write_generation(args.output)
    if args.command == "clean":
        return clean_generation(args.inputs, args.partition, args.output, exclude=args.exclude)
    if args.command == "export":
        accepted = [r for path in args.train for r in load_jsonl(path)]
        dev = load_jsonl(args.dev)
        if args.version in ("E1-C", "E1-control") and not args.compare_e1:
            raise ValueError("E1-C requires paired export")
        return export_dataset(accepted, dev, args.output, version=args.version, dev_version=args.dev_version,
                              compare_e1=args.compare_e1)
    rows = read_packet(args.packet)
    if args.command in ("import", "collect"):
        if args.command == "import":
            results = import_shards(rows, args.inputs, args.provider, args.model, args.cache)
        else:
            results = collect(rows, args.provider, args.model, args.cache, budget=args.budget,
                              authorize_live=args.authorize_live, timeout=args.timeout, retry_failed=args.retry_failed)
        return {"provider": args.provider, "existing": len(results), "valid": sum(map(validate_record, results)),
                "pending_or_missing": len(rows) - sum(map(validate_record, results))}
    history = args.packet / "private/jev.jsonl"
    if history.is_file():
        if args.ledger is not None:
            raise ValueError("E1 packet already binds historical JEV evidence")
        results = load_jsonl(history)
    else:
        results = from_jev(rows, args.ledger) if args.ledger else []
    for provider in GENERATORS:
        spec = getattr(args, provider)
        if spec:
            model, cache = spec
            results.extend(read_cache(rows, provider, model, Path(cache)))
    reviews = load_jsonl(args.reviews) if args.reviews else []
    prior = args.packet / "private/pilot_accepted.jsonl"
    if prior.exists():
        # Rebuild the pilot join. Never append old labels directly to the qualified pool.
        for item in load_jsonl(prior):
            verify_accepted(item)
            rows.append({k: v for k, v in item.items() if k not in (
                "teachers", "final_label", "reviewer", "reason", "status", "disagreement_reason", "evidence_sha256",
            )})
            results.extend(item["teachers"].values())
            if item["status"] == "human_adjudicated":
                reviews.append(item)
        if len(rows) != 999:
            raise ValueError("incomplete E1-C population")
    queues, stats = reconcile(rows, results, reviews)
    publish(args.output, queues, stats)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {key: sub.add_parser(key) for key in
                ("prepare", "bundle", "generation", "clean", "import", "collect", "resolve", "export")}
    for key, cmd in commands.items():
        if key not in ("import", "collect"):
            cmd.add_argument("--output", required=True, type=Path)
        if key in ("import", "collect", "resolve", "bundle"):
            cmd.add_argument("--packet", type=Path, required=True)
        if key in ("import", "collect"):
            cmd.add_argument("--provider", choices=GENERATORS, required=True)
            cmd.add_argument("--model", required=True, help="pin one exact provider version per cache")
            cmd.add_argument("--cache", required=True, type=Path)
        if key in ("import", "clean"):
            cmd.add_argument("--inputs", required=True, type=Path, nargs="+")
    prepare = commands["prepare"]
    prepare.add_argument("--ledger", type=Path, default=LEDGER)
    prepare.add_argument("--size", type=int, default=10)
    prepare.add_argument("--passed-pilot", type=Path, help="100 accepted pilot records to unlock the 999-row packet")
    commands["clean"].add_argument("--partition", choices=("train-v1", "dev-v1"), required=True)
    commands["clean"].add_argument("--exclude", nargs="+", type=Path, default=[], help="previous candidates to exclude")
    live = commands["collect"]
    live.add_argument("--authorize-live", action="store_true")
    live.add_argument("--budget", required=True, type=int, help="cumulative request ceiling for this provider cache")
    live.add_argument("--retry-failed", action="store_true")
    live.add_argument("--timeout", type=float, default=60)
    resolve = commands["resolve"]
    resolve.add_argument("--ledger", type=Path, help="JEV collector ledger for newly generated data")
    resolve.add_argument("--reviews", type=Path)
    for provider in GENERATORS:
        resolve.add_argument("--" + provider, nargs=2, metavar=("MODEL", "CACHE"))
    export = commands["export"]
    export.add_argument("--train", type=Path, nargs="+", required=True)
    export.add_argument("--dev", type=Path, required=True)
    export.add_argument("--version", required=True)
    export.add_argument("--dev-version", required=True)
    export.add_argument("--compare-e1", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.exit(2, f"project03: {exc}\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("files", "shards")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
