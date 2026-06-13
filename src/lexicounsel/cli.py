from __future__ import annotations

import argparse
import json
import sys

from lexicounsel import __version__
from lexicounsel.paths import data_root, project_root, prompts_root, results_root
from lexicounsel.pipeline import run_demo


def doctor() -> int:
    checks = {
        "project_root": str(project_root()),
        "data_root": str(data_root()),
        "prompts_root": str(prompts_root()),
        "results_root": str(results_root()),
        "sample_data": (data_root() / "samples" / "legal_qa_50.json").exists(),
        "rag_prompt": (prompts_root() / "exp2" / "rag_qa.txt").exists(),
    }
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if checks["sample_data"] and checks["rag_prompt"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lexicounsel",
        description="Chinese legal-assistant research toolkit / 中文法律咨询研究工具包",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor", help="check paths and assets / 检查路径与样例资源")
    demo = subparsers.add_parser("demo", help="run an offline pipeline test / 运行离线流程测试")
    demo.add_argument("query")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return doctor()
    if args.command == "demo":
        print(json.dumps(run_demo(args.query).to_dict(), ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
