#!/usr/bin/env python3
"""Speculative multi-slot serving (`--serve` with 2/4/8 slots, `--spec 8`) matches one slot token for token.

    batch_spec_identity_test.py ENGINE MODEL.basalt [--compare-ple] [ENGINE ARGS...]

Runs the model's benchmark token fixtures (`conv`, `struct`, `prose`) under greedy decoding (`--spec 8 --prompt-cache 0`)
first in a single-slot engine, then in one of B slots for B in (2, 4, 8) (`--max-running`):
  1. Each slot's prompt run alone in slot 0 must match the one-slot reference.
  2. All B slots run concurrently (cold / graph-capture pass) must match the one-slot reference.
  3. All B slots run concurrently a second time in the same engine (warm / graph-replay pass) must match the reference.

With --compare-ple there is no one-slot reference. For each requested slot count B, a RAM engine (`--ple-io ram`)
and then a VRAM engine (`--ple-io vram`) are run sequentially, both with B slots, through the same alone / cold / warm
phases. The warm pass rotates prompts so each slot starts with a different history. Outputs are compared slot by slot
per phase, RAM against VRAM and each mode against its own alone result for the same prompt, so corruption common to
both modes cannot pass. A replay prompt that no slot runs cold (1 or 2 slots) gets an extra alone job as its baseline.
The first mismatch of a slot is reported with phase, token index and the differing values, and empty output or an
empty baseline is a failure. With an explicit positive --expert-cache N the dry run and the startup INFO line must
also agree on N. Automatic expert counts can vary between processes as free memory changes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from batch_identity import run_slots as batch_slots  # noqa: E402

PROMPTS = ("conv", "struct", "prose")
PHASES = ("alone", "cold", "warm")


def default_fixtures(model: str) -> Path:
    base = ROOT / "data" / "bench"
    low = Path(model).name.lower()
    if "inkling" in low and (base / "inkling2" / "conv.ids").is_file():
        return base / "inkling2"
    return base


def fixture_ids(fixtures: Path, name: str) -> str:
    line = (fixtures / f"{name}.ids").read_text().splitlines()[0].strip()
    return ",".join(t.strip() for t in line.split(",") if t.strip())


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self.info = set()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log_path})")
            if line.startswith("INFO "):
                self.info.update(line.split()[1:])
            if line.startswith("READY"):
                break

    def send(self, line: str) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        assert self.p.stdout is not None
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited unexpectedly")
        return line.rstrip("\n")

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def run_slots(eng: Engine, jobs: list[tuple[int, str]], max_new: int) -> dict[int, list[int]]:
    return batch_slots(eng, jobs, max_new)[0]


def solo_prompts(ids: list[str], warm_ids: list[str]) -> list[str]:
    """Alone-phase prompts: every cold prompt, then each replay prompt not among them, so all have a solo baseline."""
    return [*ids, *(w for w in dict.fromkeys(warm_ids) if w not in ids)]


def check_expert_plan(cmd: list[str]) -> int | None:
    # An exact count is reproducible across the two processes even if free memory changes.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--expert-cache")
    cache = parser.parse_known_args(cmd[1:])[0].expert_cache
    if not cache or not cache.isdecimal() or int(cache) == 0:
        return None
    result = subprocess.run([*cmd, "--gpu-plan"], capture_output=True, text=True, check=True)
    plan = json.loads(result.stdout)["memory"]
    cards = (plan or {}).get("cards", [])
    if len(cards) != 1 or cards[0]["experts"]["count"] != int(cache):
        raise RuntimeError(f"--expert-cache {cache}: unexpected GPU plan {plan}")
    return int(cache)


def run_phases(
    cmd: list[str], log_path: Path, ids: list[str], warm_ids: list[str], max_new: int, *, check_plan: bool = False
) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[int, list[int]]]:
    """Run alone / cold / warm in one engine; the engine is stopped before returning."""
    count = check_expert_plan(cmd) if check_plan else None
    eng = Engine(cmd, log_path)
    try:
        if count is not None and f"expert_slots={count}" not in eng.info:
            actual = [word for word in eng.info if word.startswith("expert_slots=")]
            raise RuntimeError(f"plan expected {count} expert slots, startup reported {actual}")
        alone = {j: run_slots(eng, [(0, s)], max_new)[0] for j, s in enumerate(solo_prompts(ids, warm_ids))}
        cold = run_slots(eng, list(enumerate(ids)), max_new)
        warm = run_slots(eng, list(enumerate(warm_ids)), max_new)
    finally:
        eng.stop()
    return alone, cold, warm


def first_diff(a: list[int], b: list[int]) -> tuple[int, object, object] | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    if len(a) != len(b):
        i = min(len(a), len(b))
        return i, a[i] if i < len(a) else "<end>", b[i] if i < len(b) else "<end>"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--slots", default="2,4,8,16,32,64")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--fixtures", default="")
    ap.add_argument("--compare-ple", action="store_true", help="compare RAM and VRAM n-gram tables at identical slot counts, and each against its own alone outputs")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if "--spec" not in extra:
        extra = ["--spec", "8", *extra]

    if args.compare_ple and any(arg.split("=")[0] == "--ple-io" for arg in extra):
        ap.error("--compare-ple sets --ple-io for both engines")

    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    flag = "--max-running"
    slot_counts = [int(x) for x in args.slots.split(",") if x.strip()]
    if not slot_counts or min(slot_counts) < 1 or args.tokens < 1:
        ap.error("--slots and --tokens must be positive")

    with tempfile.TemporaryDirectory(prefix="basalt_batch_spec_") as tmp:
        tmp_dir = Path(tmp)
        failures = 0

        if args.compare_ple:
            for n in slot_counts:
                names = [PROMPTS[j % len(PROMPTS)] for j in range(n)]
                replay = [PROMPTS[(j + 1) % len(PROMPTS)] for j in range(n)]
                ids = [fixture_ids(fixtures, name) for name in names]
                warm_ids = [fixture_ids(fixtures, name) for name in replay]
                runs = {}
                for io in ("ram", "vram"):
                    runs[io] = run_phases(
                        [args.engine, "--model", args.model, "--serve", flag, str(n), "--prompt-cache", "0", *extra, "--ple-io", io],
                        tmp_dir / f"{io}_{n}.log",
                        ids,
                        warm_ids,
                        args.tokens,
                        check_plan=True,
                    )

                # Per-mode solo baseline for every prompt, keyed by ids; the first alone run of a prompt wins.
                base: dict[str, dict[str, list[int]]] = {io: {} for io in runs}
                for io in runs:
                    for j, s in enumerate(solo_prompts(ids, warm_ids)):
                        base[io].setdefault(s, runs[io][0].get(j) or [])

                bad = 0
                for b in range(n):
                    for p, phase in enumerate(PHASES):
                        prompt = replay[b] if phase == "warm" else names[b]
                        key = warm_ids[b] if phase == "warm" else ids[b]
                        out = {io: runs[io][p].get(b) or [] for io in runs}
                        where = f"FAIL --compare-ple {flag} {n} slot {b} phase {phase} ({prompt})"
                        checks = [("ram", out["ram"], "vram", out["vram"])]
                        checks += [(io, out[io], f"{io}_alone", base[io][key]) for io in runs]
                        errors = []
                        for la, a, lb, c in checks:
                            sizes = f"({la} {len(a)} tokens, {lb} {len(c)} tokens)"
                            if not a or not c:
                                errors.append(f"empty output {sizes}")
                                continue
                            diff = first_diff(a, c)
                            if diff is not None:
                                i, x, y = diff
                                errors.append(f"first mismatch at token {i}: {la}={x} {lb}={y} {sizes}")
                        if errors:
                            bad += 1
                            for e in errors:
                                print(f"{where}: {e}")
                            break
                failures += bad
                if bad == 0:
                    print(
                        f"--compare-ple {flag} {n} ({args.tokens} tok/slot, ram vs vram and each vs its own alone, "
                        "alone + cold + warm): IDENTICAL"
                    )
        else:
            ref_eng = Engine(
                [args.engine, "--model", args.model, "--serve", flag, "1", "--prompt-cache", "0", *extra],
                tmp_dir / "ref.log",
            )
            try:
                ref = {name: run_slots(ref_eng, [(0, fixture_ids(fixtures, name))], args.tokens)[0] for name in PROMPTS}
            finally:
                ref_eng.stop()

            for n in slot_counts:
                names = [PROMPTS[j % len(PROMPTS)] for j in range(n)]
                ids = [fixture_ids(fixtures, name) for name in names]
                alone, cold, warm = run_phases(
                    [args.engine, "--model", args.model, "--serve", flag, str(n), "--prompt-cache", "0", *extra],
                    tmp_dir / f"batch_{n}.log",
                    ids,
                    ids,
                    args.tokens,
                )

                for b in range(n):
                    want = ref[names[b]]
                    ok_alone = alone[b] == want
                    ok_cold = cold[b] == want
                    ok_warm = warm[b] == want
                    if not (ok_alone and ok_cold and ok_warm):
                        failures += 1
                        print(
                            f"FAIL {flag} {n} slot {b} ({names[b]}): "
                            f"alone={'ok' if ok_alone else 'DIFF'} "
                            f"cold={'ok' if ok_cold else 'DIFF'} "
                            f"warm={'ok' if ok_warm else 'DIFF'}"
                        )
                if failures == 0:
                    print(f"{flag} {n} ({args.tokens} tok/slot, alone + cold + warm): IDENTICAL")

    if failures:
        print(f"batch_spec_identity_test: {failures} slot failures")
        return 1
    print("batch_spec_identity_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
