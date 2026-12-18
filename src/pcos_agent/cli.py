from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from .config import Settings


def _utf8_console() -> None:
    # Guideline excerpts contain characters such as "●" and "≥" that cp1252 cannot print.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _encoder(settings: Settings):
    from .embeddings import BGEEncoder

    return BGEEncoder(settings.encoder)


def _store(settings: Settings, encoder_info: dict):
    from .vectorstore import VectorStore

    return VectorStore(settings.store_dir, settings.fingerprint, encoder_info)


def _encoder_info(settings: Settings) -> dict:
    return {"name": settings.encoder.name, "revision": settings.encoder.revision, "dimension": 1024}


def build_retriever(settings: Settings):
    """The production retriever: bge-large encoder over the persisted Chroma index."""
    from .retrieval import Retriever
    from .sources import load_manifest

    entries = load_manifest(settings.manifest_path)
    encoder = _encoder(settings)
    store = _store(settings, encoder.describe())
    return Retriever(store, encoder, entries, settings)


def cmd_manifest(args, settings: Settings) -> int:
    from .sources import build_manifest, write_manifest

    manifest = build_manifest(settings.data_dir)
    counts = Counter((e["source_type"], e["split"]) for e in manifest["entries"])
    for (source_type, split), n in sorted(counts.items()):
        print(f"{source_type:12} {split:13} {n}")
    if args.check:
        current = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
        same = current.get("manifest_version") == manifest["manifest_version"]
        print("manifest up to date" if same else "manifest differs from files on disk")
        return 0 if same else 1
    write_manifest(manifest, settings.manifest_path)
    print(f"Wrote {settings.manifest_path} (version {manifest['manifest_version']})")
    return 0


def cmd_fetch(args, settings: Settings) -> int:
    from .sources import download_guideline

    path, sha = download_guideline(settings.data_dir / "pcos-guideline-2023.pdf")
    print(f"{path} SHA-256 {sha}")
    print("Existing different copies are never overwritten; regenerate the manifest to register it.")
    return 0


def cmd_ingest(args, settings: Settings) -> int:
    from .ingest import ingest
    from .sources import load_manifest

    entries = load_manifest(settings.manifest_path)
    only = set(args.only) if args.only else None
    if args.source_type != "all":
        # Filter through `only` (not by dropping entries) so documents of the other type
        # are never mistaken for stale index content and deleted.
        typed = {e.document_id for e in entries if e.source_type == args.source_type}
        only = typed if only is None else only & typed
    if args.rebuild and only is not None:
        print("--rebuild drops both collections; run it without --only/--source-type.")
        return 1
    encoder = _encoder(settings)
    store = _store(settings, encoder.describe())
    print(f"Index fingerprint {settings.fingerprint}; store {store.path}")
    summary = ingest(
        entries, settings, store, encoder,
        rebuild=args.rebuild, force=args.force, only=only,
        markdown_dir=args.export_markdown,
        progress=lambda message: print(f"{datetime.now():%H:%M:%S} {message}", flush=True),
    )
    report_dir = settings.store_dir.parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = args.report or report_dir / f"ingest-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("counts", "qc_failures", "chunks_missing_provenance")}))
    print(f"Excluded from index: {len(summary['excluded_from_index'])}; report: {report}")
    return 2 if summary["qc_failures"] or summary["counts"]["failed"] else 0


def cmd_qc(args, settings: Settings) -> int:
    from transformers import AutoTokenizer

    from .ingest import audit
    from .sources import load_manifest

    entries = load_manifest(settings.manifest_path)
    store = _store(settings, _encoder_info(settings))
    tokenizer = AutoTokenizer.from_pretrained(settings.encoder.name, revision=settings.encoder.revision)
    report = audit(entries, settings, store, tokenizer)
    out = args.report or settings.store_dir.parent / "reports" / f"qc-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("qc_status_counts", "chunk_id_mismatches", "chunks_missing_provenance")}))
    print(f"QC report: {out}")
    failed = report["qc_status_counts"]["fail"] or report["chunk_id_mismatches"] or report["chunks_missing_provenance"]
    return 2 if failed else 0


def cmd_retrieve(args, settings: Settings) -> int:
    retriever = build_retriever(replace(settings, retrieval_top_k=args.top_k))
    where = {"disease": args.disease} if args.disease else None
    if args.document:
        where = {"document_id": args.document}
    for c in retriever.search(args.collection, (args.query,), args.top_k, where):
        print(f"{c.score:.3f}  {c.document_id}  p.{','.join(map(str, c.pages))}  [{c.heading[:70]}]")
        print("       " + c.quote[:300].replace("\n", " "))
    return 0


def cmd_assess(args, settings: Settings) -> int:
    from .pipeline import dumps_trace, run_assessment

    if args.no_llm:
        settings = replace(settings, llm_base_url=None)
    narrative = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
    result = dumps_trace(run_assessment(narrative, build_retriever(settings), settings))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(result)
    return 0


def cmd_leakage(args, settings: Settings) -> int:
    from .leakage import check_leakage, load_eval_cases
    from .sources import load_manifest

    entries = load_manifest(settings.manifest_path)
    store = _store(settings, _encoder_info(settings))
    cases = load_eval_cases(args.eval_set) if args.eval_set else None
    report = check_leakage(store, entries, settings.data_dir, cases)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def cmd_evaluate(args, settings: Settings) -> int:
    from .evaluation import run_evaluation
    from .pipeline import run_assessment

    if args.no_llm:
        settings = replace(settings, llm_base_url=None)
    retriever = build_retriever(settings)
    report = run_evaluation(
        args.eval_set, args.gold,
        lambda narrative: run_assessment(narrative, retriever, settings).to_dict(),
        args.traces,
    )
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    for case in report["cases"]:
        crit = " ".join(f"{k}={v['predicted'][:5]}{'' if v['acceptable'] else '(x)'}" for k, v in case["criteria"].items())
        mark = "ok " if case["overall_status"]["correct"] else "MISS"
        print(f"{mark} {case['case_id']}  {case['overall_status']['predicted']:<40} {crit}")
    if args.output:
        print(f"Wrote {args.output}")
    return 0


def cmd_status(args, settings: Settings) -> int:
    from .sources import load_manifest

    entries = load_manifest(settings.manifest_path)
    store = _store(settings, _encoder_info(settings))
    print(json.dumps({
        "store": str(store.path),
        "current_fingerprint": settings.fingerprint,
        "stored_fingerprints": store.stored_fingerprints(),
        "encoder": f"{settings.encoder.name}@{settings.encoder.revision}",
        "llm": f"{settings.llm_model} (digest {settings.llm_model_digest_prefix}) at {settings.llm_base_url}",
        "manifest": dict(Counter(f"{e.source_type}/{e.split}" for e in entries)),
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> None:
    _utf8_console()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="pcos-agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("manifest", help="build the versioned source manifest from data/")
    p.add_argument("--check", action="store_true", help="only report whether the manifest is current")
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("fetch-guideline", help="download the official Monash PDF (never overwrites)")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("ingest", help="Docling -> chunks -> bge-large -> Chroma, with QC")
    p.add_argument("--source-type", choices=["all", "guideline", "case_report"], default="all")
    p.add_argument("--only", nargs="+", metavar="DOCUMENT_ID")
    p.add_argument("--rebuild", action="store_true", help="drop and rebuild both collections")
    p.add_argument("--force", action="store_true", help="re-index documents even if unchanged")
    p.add_argument("--export-markdown", type=Path, metavar="DIR", help="optional review export")
    p.add_argument("--report", type=Path)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("qc", help="re-run ingestion QC from the Docling cache and verify chunk IDs")
    p.add_argument("--report", type=Path)
    p.set_defaults(func=cmd_qc)

    p = sub.add_parser("retrieve", help="inspect dense retrieval for a query")
    p.add_argument("query")
    p.add_argument("--collection", choices=["guideline", "case_report"], default="guideline")
    p.add_argument("--disease")
    p.add_argument("--document")
    p.add_argument("--top-k", type=int, default=5)
    p.set_defaults(func=cmd_retrieve)

    p = sub.add_parser("assess", help="assess a patient narrative")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--no-llm", action="store_true", help="deterministic reasoning only")
    p.set_defaults(func=cmd_assess)

    p = sub.add_parser("check-leakage", help="verify held-out evaluation cases are not retrievable")
    p.add_argument("--eval-set", type=Path)
    p.set_defaults(func=cmd_leakage)

    p = sub.add_parser("evaluate", help="score the agent on an evaluation set against gold labels")
    p.add_argument("--eval-set", type=Path, default=Path("eval/heldout.json"))
    p.add_argument("--gold", type=Path, default=Path("eval/heldout_gold.json"))
    p.add_argument("--no-llm", action="store_true", help="deterministic reasoning only")
    p.add_argument("--output", type=Path, help="full JSON report")
    p.add_argument("--traces", type=Path, metavar="DIR", help="also write one audit trace per case")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("status", help="show index, encoder and model configuration")
    p.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    raise SystemExit(args.func(args, Settings.from_env()))


if __name__ == "__main__":
    main()
