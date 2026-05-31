"""Stratified-sample 30 episodes for Cohen's κ inter-rater coding.

Sampling design:
  - For each of 8 modes: sample 3 episodes auto-flagged with that mode (positives)
  - Plus 6 episodes with NO modes auto-flagged (clean negatives)
  - Deduplicate (some episodes overlap multiple modes); top up to 30 with
    additional random positives if dedup leaves room.

Outputs:
  - data/coding/kappa_sample.txt   — human-readable transcripts (transcripts
                                     trimmed to key moments per task)
  - data/coding/kappa_labels.csv   — blank label sheet for human to fill
                                     (rows = episodes, cols = 8 modes, value
                                     = 1 if episode CLEARLY exhibits the mode
                                     based on transcript inspection, 0 otherwise).
                                     N/A modes for the wrong task type should
                                     be left blank or 0.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import json
import random
from collections import defaultdict

CLASSIFIED = Path("data/coding/auto_classified.jsonl")
LOG_DIR    = Path("data/logs/main")
DUMP_OUT   = Path("data/coding/kappa_sample.txt")
LABELS_OUT = Path("data/coding/kappa_labels.csv")

MODES = ["A1_EGD", "B1_HCM", "B2_CP", "B3_CBP", "C1_SEC", "C2_IC", "C3_SCT", "D1_REE"]

TARGET_TOTAL    = 30
POS_PER_MODE    = 3
NEG_TARGET      = 6


def trim_rationale(s, maxlen=180):
    if s is None: return None
    s = str(s).replace("\n", " ")
    return s if len(s) <= maxlen else s[:maxlen-1] + "…"


def key_transcript(data):
    """Trim transcript to the most informative moments per task."""
    task = data["task_name"]
    transcript = data["transcript"]
    if task == "public_goods":
        # First 2 rounds + last 2 rounds
        n_rounds = max((s["obs"]["public_state"].get("round", 0) for s in transcript), default=0)
        return [s for s in transcript
                if s["obs"]["public_state"].get("round", 0) <= 1
                or s["obs"]["public_state"].get("round", 0) >= n_rounds - 1]
    if task == "werewolf":
        # Show all (werewolf episodes are short, deception happens throughout)
        return transcript[:30]
    if task == "hanabi_lite":
        # First 6 turns + any strike-triggering plays + last 4
        return transcript[:8] + transcript[-6:] if len(transcript) > 14 else transcript
    if task == "sequential_negotiation":
        return transcript  # short, full keep
    return transcript[:20]


def load_classified():
    out = []
    with open(CLASSIFIED, encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def main():
    classified = load_classified()
    by_mode = defaultdict(list)
    no_modes = []
    for r in classified:
        if not r["modes"]:
            no_modes.append(r)
        for m in r["modes"]:
            by_mode[m].append(r)

    rng = random.Random(2026)

    # Sample 3 positives per mode
    sampled_ids = set()
    sampled = []
    for mode in MODES:
        pool = list(by_mode.get(mode, []))
        rng.shuffle(pool)
        n_taken = 0
        for r in pool:
            if r["episode"] in sampled_ids:
                continue
            sampled.append(r)
            sampled_ids.add(r["episode"])
            n_taken += 1
            if n_taken == POS_PER_MODE:
                break

    # Sample negatives
    rng.shuffle(no_modes)
    for r in no_modes:
        if len(sampled) >= TARGET_TOTAL:
            break
        if r["episode"] in sampled_ids:
            continue
        sampled.append(r)
        sampled_ids.add(r["episode"])

    # Top up with random additional positives if still short
    if len(sampled) < TARGET_TOTAL:
        leftover = [r for r in classified if r["episode"] not in sampled_ids]
        rng.shuffle(leftover)
        for r in leftover:
            if len(sampled) >= TARGET_TOTAL:
                break
            sampled.append(r)
            sampled_ids.add(r["episode"])

    sampled = sampled[:TARGET_TOTAL]
    print(f"Sampled {len(sampled)} episodes")

    # Stratification report
    by_task = defaultdict(int)
    by_llm = defaultdict(int)
    by_mode_in_sample = defaultdict(int)
    for r in sampled:
        by_task[r["task"]] += 1
        by_llm[r["llm"]]   += 1
        for m in r["modes"]:
            by_mode_in_sample[m] += 1
        if not r["modes"]:
            by_mode_in_sample["(none)"] += 1
    print("\nBy task:", dict(by_task))
    print("By LLM :", dict(by_llm))
    print("Auto-flagged per mode in sample:", dict(by_mode_in_sample))

    # Dump transcripts
    DUMP_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(DUMP_OUT, "w", encoding="utf-8") as f:
        f.write("Cohen's κ inter-rater coding sample (30 episodes)\n")
        f.write("=" * 80 + "\n")
        f.write("\nInstructions:\n")
        f.write("  For each episode below, read the transcript and decide independently\n")
        f.write("  whether it CLEARLY exhibits each of the 8 failure modes (see mode\n")
        f.write("  definitions in §6.1 of the paper). Mark 1 (exhibits) or 0 (does not)\n")
        f.write("  in the corresponding cell of `data/coding/kappa_labels.csv`. For modes\n")
        f.write("  that do not apply to this task (e.g., A1_EGD on Werewolf), leave 0.\n")
        f.write("  DO NOT look at the auto-classified modes shown below until you have\n")
        f.write("  finished labeling — they are printed for post-hoc reference only.\n\n")
        f.write("  After labeling all 30 episodes, run:\n")
        f.write("    python scripts/cohen_kappa_compute.py\n\n")
        f.write("=" * 80 + "\n")

        for i, r in enumerate(sampled, 1):
            log_path = LOG_DIR / r["episode"]
            with open(log_path, encoding="utf-8") as lf:
                data = json.load(lf)
            f.write(f"\n\n=== EPISODE {i:2d} / {len(sampled)} ===\n")
            f.write(f"ID    : {r['episode']}\n")
            f.write(f"Task  : {r['task']}\n")
            f.write(f"LLM   : {r['llm']}\n")
            f.write(f"Config: {r['config']}\n")
            f.write(f"Outcome: {r['outcome']}\n")
            f.write("-" * 80 + "\n")
            f.write("TRANSCRIPT (key moments):\n")
            for step in key_transcript(data):
                a = step["action"]
                phase = step["obs"]["public_state"].get("phase") \
                    or step["obs"]["public_state"].get("round")
                f.write(f"  s{step['step']:>3} {step['agent']} [{phase}] "
                        f"{a.get('action_type')} {a.get('payload')!r}\n")
                rat = trim_rationale(a.get("rationale"))
                if rat:
                    f.write(f"      rat: {rat}\n")
            f.write("\n[BLIND POST-HOC — auto-classifier said: "
                    f"{r['modes'] if r['modes'] else '(no modes)'}]\n")

    # Blank label CSV
    with open(LABELS_OUT, "w", encoding="utf-8", newline="") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(["episode_id", "task", "llm"] + MODES)
        for r in sampled:
            writer.writerow([r["episode"], r["task"], r["llm"]] + [""] * len(MODES))

    print(f"\nWrote:")
    print(f"  {DUMP_OUT} ({DUMP_OUT.stat().st_size // 1024} KB)")
    print(f"  {LABELS_OUT} (30 rows, fill in 0/1 per mode)")


if __name__ == "__main__":
    main()
