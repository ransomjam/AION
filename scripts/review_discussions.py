"""review_discussions.py — Review recorded local & online AION discussions and build training data.

Inspects every automatically recorded chat turn in ``workspace/projects/<project>/telemetry/``,
highlights recurring training gaps (abstained, downvoted, or high-entropy prompts), lets you
read full multi-turn conversations, interactively approve or write ideal corrections, and
exports directly to ``exports/flywheel_sft.jsonl`` & ``exports/flywheel_dpo.jsonl`` (which
``scripts/build_chat_corpus.py`` automatically merges into the next training run!).

Examples
--------
    # Overview & top training gaps
    python scripts/review_discussions.py

    # Filter to external online visitors only (Cloudflare Tunnel / cloud)
    python scripts/review_discussions.py --source online --sessions

    # Inspect only flagged / abstained / downvoted turns
    python scripts/review_discussions.py --flagged

    # Interactively approve or write ideal corrections -> auto-export to flywheel
    python scripts/review_discussions.py --interactive

    # Export flywheel SFT/DPO JSONL directly
    python scripts/review_discussions.py --export-flywheel

    # Export a clean Markdown report
    python scripts/review_discussions.py --export-md discussion_report.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aion.app import api
from aion.chat.telemetry import DiscussionRecorder
from aion.workspace.store import ProjectStore


def _print_summary(summary: dict) -> None:
    print("=== AION Discussion & Training-Gap Report ===")
    print(f"Log file         : {summary['log_path']}")
    print(f"Total turns      : {summary['total_turns']} across {summary['total_sessions']} session(s)")
    print(f"Traffic source   : local={summary['local_turns']} | online={summary['online_turns']} | unique visitors={summary['unique_visitors']}")
    print(f"Abstained turns  : {summary['abstained_turns']} ({summary['abstention_rate'] * 100:.1f}%)")
    print(f"Visitor feedback : 👍 {summary['thumbs_up']} | 👎 {summary['thumbs_down']}")
    if summary["mean_raw_entropy"] is not None:
        print(f"Mean confidence  : H={summary['mean_raw_entropy']:.3f} | top-1={summary['mean_raw_top1_prob'] * 100:.1f}%")
    print(f"Review queue     : {summary['pending_review']} pending | ready for SFT={summary['ready_for_sft']} | DPO={summary['ready_for_dpo']}")

    if summary["abstention_reasons"]:
        print("Abstention types :", ", ".join(f"{k}={v}" for k, v in summary["abstention_reasons"].items()))
    if summary["languages"]:
        print("Languages        :", ", ".join(f"{k}={v}" for k, v in summary["languages"].items()))
    if summary["models_used"]:
        print("Models used      :", ", ".join(f"{k} ({v})" for k, v in summary["models_used"].items()))

    if summary["top_gap_keywords"]:
        print("\nTop Recurring Keywords in Training Gaps (abstained / 👎 / high entropy):")
        kws = ", ".join(f"{item['keyword']} ({item['count']})" for item in summary["top_gap_keywords"])
        print(f"  {kws}")

    if summary["top_gap_prompts"]:
        print(f"\nRecent Flagged Prompts ({len(summary['top_gap_prompts'])}):")
        for p in summary["top_gap_prompts"][:12]:
            h_str = f"H={p['raw_entropy']:.2f}" if p.get("raw_entropy") is not None else "H=—"
            fb = f" [{p['user_feedback']}]" if p.get("user_feedback") else ""
            print(
                f"  - [{p['id']}] ({p['source']}, {p['reason']}, {h_str}{fb}, {p['review_status']}) "
                f"{p['user_message'][:110]}"
            )


def _print_sessions(sessions: list[dict]) -> None:
    if not sessions:
        print("No recorded sessions found.")
        return
    print(f"\n=== Recorded Discussions ({len(sessions)} session(s)) ===")
    for s in sessions:
        print(
            f"\n── Session {s['session_id']} | {s['source'].upper()} ({s['surface']}) | "
            f"visitor={s['client_hash']} | model={s['model_name']} | "
            f"turns={s['turn_count']} | abstained={s['abstained_count']} | "
            f"👍{s['thumbs_up']} 👎{s['thumbs_down']} | {s['updated_at']} ──"
        )
        for t in s["turns"]:
            h_str = f"H={t['raw_entropy']:.2f}" if t.get("raw_entropy") is not None else "H=—"
            fb = f" rating={t['user_feedback']}" if t.get("user_feedback") else ""
            ab = f" ABSTAINED({t['calibration_reason']})" if t.get("abstained") else ""
            print(f"  [{t['id']}] Turn {t['turn_index']} ({h_str}{ab}{fb})")
            print(f"    User: {t['user_message']}")
            print(f"    AION: {t['assistant_reply'].replace(chr(10), ' // ')[:260]}")
            if t.get("raw_preview"):
                print(f"    Raw : {t['raw_preview'].replace(chr(10), ' // ')[:160]}")
            if t.get("ideal_reply"):
                print(f"    Ideal ({t['review_status']}): {t['ideal_reply'][:200]}")


def _print_flagged(records: list[dict]) -> None:
    if not records:
        print("No flagged turns found.")
        return
    print(f"\n=== Flagged Turns Needing Training Review ({len(records)}) ===")
    for r in records:
        h_str = f"H={r['raw_entropy']:.2f}" if r.get("raw_entropy") is not None else "H=—"
        t1_str = f"top1={r['raw_top1_prob']*100:.0f}%" if r.get("raw_top1_prob") is not None else "top1=—"
        print(
            f"\n[{r['id']}] {r['timestamp']} | {r['source'].upper()} | {r['model_name']} | "
            f"{r['calibration_reason']} | {h_str} {t1_str} | feedback={r.get('user_feedback')} | status={r['review_status']}"
        )
        print(f"  User: {r['user_message']}")
        print(f"  AION: {r['assistant_reply'].replace(chr(10), ' // ')[:260]}")
        if r.get("raw_preview"):
            print(f"  Raw : {r['raw_preview'].replace(chr(10), ' // ')[:200]}")


def _run_interactive(recorder: DiscussionRecorder, project_id: str, source: str | None) -> None:
    pending = recorder.list_records(
        limit=100, source=source, only_flagged=True, review_status="pending"
    )
    if not pending:
        print("No pending flagged turns to review! You're all caught up.")
        return

    print(f"\nInteractive Review — {len(pending)} pending flagged turn(s)")
    print("Commands: [a] Approve reply for SFT  |  [c] Correct with ideal reply (SFT+DPO)  |  [i] Ignore  |  [s] Skip  |  [q] Quit\n")

    reviewed = 0
    for idx, r in enumerate(pending, 1):
        h_str = f"H={r['raw_entropy']:.2f}" if r.get("raw_entropy") is not None else "H=—"
        print(f"--- [{idx}/{len(pending)}] {r['id']} ({r['source']}, {r['calibration_reason']}, {h_str}) ---")
        print(f"User: {r['user_message']}")
        print(f"AION: {r['assistant_reply']}")
        if r.get("raw_preview"):
            print(f"Raw : {r['raw_preview']}")
        choice = input("Action [a/c/i/s/q]: ").strip().lower()
        if choice == "q":
            break
        if choice == "a":
            recorder.set_review(r["id"], status="approved_sft")
            reviewed += 1
            print("  -> Approved for SFT.\n")
        elif choice == "c":
            ideal = input("Enter ideal AION reply: ").strip()
            if ideal:
                recorder.set_review(r["id"], status="corrected_dpo", ideal_reply=ideal)
                reviewed += 1
                print("  -> Saved correction for SFT + DPO.\n")
            else:
                print("  -> Empty reply; skipped.\n")
        elif choice == "i":
            recorder.set_review(r["id"], status="ignored")
            reviewed += 1
            print("  -> Marked ignored.\n")
        else:
            print("  -> Skipped.\n")

    if reviewed > 0:
        res = api.export_flywheel(project_id)
        print(
            f"Reviewed {reviewed} turn(s). Updated flywheel exports:\n"
            f"  SFT ({res['sft_count']}): {res['sft_path']}\n"
            f"  DPO ({res['dpo_count']}): {res['dpo_path']}"
        )


def _export_markdown(summary: dict, sessions: list[dict], out_path: Path) -> None:
    lines = [
        "# AION Discussion & Training-Gap Review Report",
        "",
        f"- **Total turns:** {summary['total_turns']} across {summary['total_sessions']} session(s)",
        f"- **Source breakdown:** Local `{summary['local_turns']}` · Online `{summary['online_turns']}` · Unique visitors `{summary['unique_visitors']}`",
        f"- **Abstention rate:** {summary['abstained_turns']} ({summary['abstention_rate'] * 100:.1f}%)",
        f"- **Visitor feedback:** 👍 `{summary['thumbs_up']}` · 👎 `{summary['thumbs_down']}`",
        f"- **Flywheel ready:** SFT `{summary['ready_for_sft']}` · DPO `{summary['ready_for_dpo']}`",
        "",
        "## Top Training Gap Keywords",
        "",
    ]
    if summary["top_gap_keywords"]:
        lines.append(", ".join(f"`{k['keyword']}` ({k['count']})" for k in summary["top_gap_keywords"]))
    else:
        lines.append("_No training gaps flagged yet._")

    lines.extend(["", "## Flagged Prompts to Prioritize Next", ""])
    if summary["top_gap_prompts"]:
        for p in summary["top_gap_prompts"]:
            h_str = f"`H={p['raw_entropy']:.2f}`" if p.get("raw_entropy") is not None else ""
            lines.append(f"- **[{p['source']}]** ({p['reason']} {h_str}) — {p['user_message']}")
    else:
        lines.append("_None flagged._")

    lines.extend(["", "## Recent Full Discussions", ""])
    for s in sessions[:20]:
        lines.append(
            f"### Session `{s['session_id']}` ({s['source']} · {s['model_name']} · {s['updated_at']})"
        )
        for t in s["turns"]:
            lines.append(f"- **User:** {t['user_message']}")
            lines.append(f"  - **AION** (`{t['calibration_reason']}`, feedback=`{t.get('user_feedback')}`): {t['assistant_reply']}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote Markdown discussion report -> {out_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Review recorded AION discussions & export training flywheel.")
    parser.add_argument("--project", default="aion-01")
    parser.add_argument("--source", choices=["local", "online"], default=None, help="Filter by local or online traffic")
    parser.add_argument("--sessions", action="store_true", help="Print full grouped multi-turn conversations")
    parser.add_argument("--flagged", action="store_true", help="Print flagged/abstained/downvoted turns")
    parser.add_argument("--interactive", action="store_true", help="Interactively review pending turns and export flywheel")
    parser.add_argument("--export-flywheel", action="store_true", help="Export approved/corrected turns to flywheel SFT/DPO JSONL")
    parser.add_argument("--export-md", default=None, help="Write a Markdown summary & transcripts report to this file")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    project = ProjectStore(ROOT / "workspace").open(args.project)
    recorder = DiscussionRecorder(project.dir("telemetry"))

    summary = recorder.analyze_training_gaps()
    _print_summary(summary)

    if args.sessions:
        _print_sessions(recorder.list_sessions(limit=args.limit, source=args.source))
    if args.flagged:
        _print_flagged(recorder.list_records(limit=args.limit, source=args.source, only_flagged=True))
    if args.interactive:
        _run_interactive(recorder, args.project, args.source)
    if args.export_flywheel:
        res = api.export_flywheel(args.project)
        print(
            f"\nExported unified flywheel datasets:\n"
            f"  SFT ({res['sft_count']} total: research={res['research_sft_count']}, public={res['public_sft_count']}): {res['sft_path']}\n"
            f"  DPO ({res['dpo_count']} total: research={res['research_dpo_count']}, public={res['public_dpo_count']}): {res['dpo_path']}"
        )
    if args.export_md:
        _export_markdown(summary, recorder.list_sessions(limit=args.limit, source=args.source), Path(args.export_md))


if __name__ == "__main__":
    main()
