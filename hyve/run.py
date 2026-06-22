import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import hyve.llm as llm
from hyve.api import explain_circuit
from hyve.logger import reset_prompt_log_state
from hyve.providers import get_provider
from hyve.providers.interpbench import list_case_ids


def setup_logging(tag_id: str, output_dir: str) -> None:
    log_dir = Path(output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = llm.model_tag(llm.DEFAULT_MODEL)
    log_path = log_dir / f"{tag_id}_{tag}_{timestamp}.log"

    root = logging.getLogger()
    for h in root.handlers[:]:
        h.close()
        stream = getattr(h, "stream", None)
        if stream is not None and stream not in (sys.stderr, sys.stdout):
            stream.close()
        root.removeHandler(h)
    root.setLevel(logging.DEBUG)

    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")

    log_file = open(str(log_path), "w", buffering=1, encoding="utf-8")
    fh = logging.StreamHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)

    root.addHandler(fh)
    root.addHandler(sh)

    for lib in ("langgraph", "httpx", "openai", "urllib3", "httpcore",
                "anthropic", "google_genai", "google.genai"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    logging.info(f"Log: {log_path}")


def run(provider, args) -> None:
    """Explain one circuit, whatever provider resolved it."""
    label = f"task_{provider.spec.task_id}"
    if args.output_dir:
        output_dir = str(Path(args.output_dir) / label)
    else:
        output_dir = str(REPO_ROOT / "results" / label)
    setup_logging(label, output_dir)
    reset_prompt_log_state()

    logging.info(f"\n{'='*60}")
    logging.info(f"  Circuit Explanation Agent  |  {label}")
    logging.info(f"  Provider: {provider.provider_name}  |  Model: {args.model or 'default'}")
    logging.info(f"{'='*60}")
    logging.info(f"  Task: {provider.spec.task_description[:100]}")
    logging.info(f"  Components: {provider.spec.all_components}")

    logging.info("Loading model...")
    final_state = explain_circuit(
        provider,
        max_iter=args.max_iter,
        max_execute_rounds=args.max_execute_rounds,
        hide_task_description=args.hide_task_description,
        skip_validation=args.skip_validation,
        taxonomy=args.taxonomy,
        output_dir=output_dir,
        only=args.only,
    )

    out_path = save_final_output(final_state, output_dir, args)
    logging.info(f"\n[DONE] Results saved to {out_path}")
    logging.info("\nCircuit Summary:")
    logging.info(json.dumps(final_state.get("circuit_summary"), indent=2, ensure_ascii=False))


def run_case(case_id: int, args) -> None:
    provider = get_provider({"task": {"provider": "interpbench", "model": str(case_id)}})
    run(provider, args)


def run_circuit(circuit_path: str, args) -> None:
    with open(circuit_path, encoding="utf-8") as f:
        spec = json.load(f)
    run(get_provider(spec), args)


def save_final_output(final_state: dict, output_dir, args) -> Path:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model_name = args.model or llm.DEFAULT_MODEL
    parts = [f"task_{final_state['task_id']}", llm.model_tag(model_name)]
    if args.hide_task_description:
        parts.append("no_description")
    if args.skip_validation:
        parts.append("no_validation")
    out_path = Path(output_dir) / ("_".join(parts) + ".json")
    output = {
        "task_id": final_state["task_id"],
        "task_description": final_state["task_description"],
        "all_components": final_state["all_components"],
        "validated_hypotheses": final_state["validated_hypotheses"],
        "component_role_descriptions": final_state.get("component_role_descriptions"),
        "component_classifications": final_state.get("component_classifications"),
        "circuit_summary": final_state["circuit_summary"],
        "component_artifacts": final_state.get("component_artifacts", []),
    }
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Run the HyVE circuit explanation agent."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case_id", type=int,
                       help="Single InterpBench case ID to run (e.g. 69).")
    group.add_argument("--cases", type=str,
                       help="Comma-separated InterpBench case IDs or 'all'.")
    group.add_argument("--circuit", type=str,
                       help="Path to a circuit spec JSON (bring-your-own).")
    parser.add_argument("--model", type=str, default=None,
                        help="LLM model name (e.g. gpt-5.4, claude-sonnet-4-6)")
    parser.add_argument("--max_iter", type=int, default=3,
                        help="Max hypothesis-validation iterations per component")
    parser.add_argument("--max_execute_rounds", type=int, default=5,
                        help="Max execute_python attempts per agentic stage (obs/val)")
    parser.add_argument("--hide_task_description", action="store_true", default=False,
                        help="Omit task description from system prompt; agent must infer it")
    parser.add_argument("--skip_validation", action="store_true", default=False,
                        help="Ablation: skip val_plan/val_agentic; first hypothesis is final.")
    parser.add_argument("--taxonomy", action="store_true", default=False,
                        help="Finalize with the 5-class taxonomy classification instead of free-form role descriptions.")
    parser.add_argument("--only", type=str, nargs="+", default=None, metavar="COMPONENT",
                        help="Restrict the run to the named component id(s), e.g. --only L20_MLP.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output root directory; each run is written to <output_dir>/task_{id}/.")
    args = parser.parse_args()

    if args.model:
        llm.DEFAULT_MODEL = args.model

    if args.circuit:
        run_circuit(args.circuit, args)
        return

    if args.case_id is not None:
        case_ids = [args.case_id]
    elif args.cases.strip().lower() == "all":
        case_ids = list_case_ids()
        if not case_ids:
            parser.error("No annotation files found in the AgenticInterpBench dataset.")
    else:
        try:
            case_ids = [int(x.strip()) for x in args.cases.split(",") if x.strip()]
        except ValueError:
            parser.error("--cases must be 'all' or a comma-separated list of integers.")
        if not case_ids:
            parser.error("--cases must contain at least one case ID.")

    succeeded = []
    failed = []
    for case_id in case_ids:
        try:
            run_case(case_id, args)
            succeeded.append(case_id)
        except Exception as e:
            failed.append(case_id)
            logging.error(f"[FAILED] Case {case_id}: {e}", exc_info=True)

    if len(case_ids) > 1:
        print(f"\n{'='*60}")
        print(f"[SUMMARY] {len(case_ids)} cases run: {len(succeeded)} succeeded, {len(failed)} failed.")
        if failed:
            print(f"  Failed cases: {failed}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
