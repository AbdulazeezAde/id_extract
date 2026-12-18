from __future__ import annotations

import argparse
from pathlib import Path

from idextract import ExtractorConfig, IDExtractor


def _write_or_print(payload: str, output: str | None) -> None:
    if output:
        Path(output).write_text(payload, encoding="utf-8")
    else:
        print(payload)


def main() -> None:
    parser = argparse.ArgumentParser(prog="idextract")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract")
    extract.add_argument("image")
    extract.add_argument("--language-hint")
    extract.add_argument("--country-hint")
    extract.add_argument("--document-type-hint")
    extract.add_argument("--pretty", action="store_true")
    extract.add_argument("--output")
    extract.add_argument("--return-raw-ocr", action="store_true")

    doc = sub.add_parser("extract-document")
    doc.add_argument("--front")
    doc.add_argument("--back")
    doc.add_argument("--output")
    doc.add_argument("--pretty", action="store_true")

    sub.add_parser("capabilities")
    bench = sub.add_parser("benchmark")
    bench.add_argument("input")

    args = parser.parse_args()
    extractor = IDExtractor(ExtractorConfig(return_raw_ocr=getattr(args, "return_raw_ocr", False)))
    if args.command == "extract":
        extract_result = extractor.extract(
            args.image,
            language_hint=args.language_hint,
            country_hint=args.country_hint,
            document_type_hint=args.document_type_hint,
        )
        _write_or_print(
            extract_result.model_dump_json(indent=2 if args.pretty else None),
            args.output,
        )
    elif args.command == "extract-document":
        document_result = extractor.extract_document(front=args.front, back=args.back)
        _write_or_print(
            document_result.model_dump_json(indent=2 if args.pretty else None),
            args.output,
        )
    elif args.command == "capabilities":
        print(extractor.capabilities().model_dump_json(indent=2))
    elif args.command == "benchmark":
        raise SystemExit("Use scripts/benchmark_pipeline.py for repeatable benchmark runs.")


if __name__ == "__main__":
    main()
