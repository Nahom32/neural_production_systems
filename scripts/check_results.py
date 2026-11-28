"""Check training and evaluation logs against docs/expected_results.md.

    python scripts/check_results.py arith-train synthetic/3-32-64-3-False/train.log
    python scripts/check_results.py arith-eval  synthetic/3-32-64-3-False/eval.log
    python scripts/check_results.py mnist       MNIST/run.log

Exits 1 if any check fails. MSE checks report three levels: "in range" (inside
the README's reported range), "close" (at most twice the reference) and "FAIL".
"""
import argparse
import ast
import itertools
import re
import sys

OPERATIONS = ("addition", "subtraction", "multiplication")
TRANSFORMS = ("rotate_left", "rotate_right", "translate_up", "translate_down",
              "translate_left", "translate_right")

ARITH_MSE_RANGE = (0.0004, 0.0006)
ARITH_EVAL_REFERENCE = {10: 0.0003, 20: 0.0005, 30: 0.0008, 40: 0.0014, 50: 0.0018}

NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def literal(text):
    """Parse a printed dict, accepting NumPy 2 scalar reprs such as np.int64(3)."""
    return ast.literal_eval(re.sub(r"np\.\w+\(([^()]*)\)", r"\1", text))


def last_block(lines, pattern):
    """Return the matches of the last run of consecutive lines matching pattern."""
    block, current = [], []
    for line in lines:
        match = pattern.match(line.strip())
        if match:
            current.append(match)
        elif current:
            block, current = current, []
    return current or block


def one_to_one(table):
    """table maps row -> {column: count}. True if every row with any counts has
    exactly one non-zero column and no column is shared between rows."""
    used = []
    for counts in table.values():
        nonzero = [k for k, v in counts.items() if v]
        if len(nonzero) > 1:
            return False
        used.extend(nonzero)
    return len(used) == len(set(used))


def purity(table):
    """Fraction of all counts that fall on the best one-to-one row/column pairing."""
    rows = [r for r in table if any(table[r].values())]
    columns = sorted({c for counts in table.values() for c in counts}, key=str)
    total = sum(sum(table[r].values()) for r in rows)
    if not total or len(rows) > len(columns):
        return 0.0
    best = max(sum(table[r].get(c, 0) for r, c in zip(rows, cols))
               for cols in itertools.permutations(columns, len(rows)))
    return best / total


def grade_mse(value, low, high):
    if value <= high:  # lower than the reference range is fine too
        return "in range"
    if value <= 2 * high:
        return "close"
    return "FAIL"


def check_arith_train(lines):
    ok = True
    pattern = re.compile(r"^(\d+) : (\{'addition'.*\})$")
    rows = last_block(lines, pattern)
    if not rows:
        print("rule separation: FAIL (no rule statistics found)")
        return False
    table = {int(m.group(1)): literal(m.group(2)) for m in rows}
    for rule in sorted(table):
        print(f"  rule {rule}: {table[rule]}")
    covered = {op for counts in table.values() for op, n in counts.items() if n}
    separated = one_to_one(table) and covered == set(OPERATIONS)
    print(f"rule separation: {'PASS' if separated else 'FAIL'} (purity {purity(table):.1%})")
    ok &= separated

    values = [NUMBER.search(l.split(":", 1)[1]) for l in lines if l.startswith("best_eval_mse:")]
    values = [float(v.group()) for v in values if v]
    if not values:
        print("best_eval_mse: FAIL (not found)")
        return False
    best = values[-1]
    grade = grade_mse(best, *ARITH_MSE_RANGE)
    print(f"best_eval_mse: {best:.4g} -> {grade} (reference {ARITH_MSE_RANGE[0]}-{ARITH_MSE_RANGE[1]})")
    return ok and grade != "FAIL"


def check_arith_eval(lines):
    rows = last_block(lines, re.compile(rf"^(\d+)\s*\|\s*({NUMBER.pattern})$"))
    results = {int(m.group(1)): float(m.group(2)) for m in rows}
    if not results:
        print("eval MSE: FAIL (no results table found)")
        return False
    ok = True
    for length, ref in ARITH_EVAL_REFERENCE.items():
        value = results.get(length)
        if value is None:
            print(f"  length {length}: FAIL (missing)")
            ok = False
            continue
        grade = "in range" if value <= ref * 1.25 else "close" if value <= 2 * ref else "FAIL"
        ok &= grade != "FAIL"
        print(f"  length {length}: {value:.4f} (reference {ref:.4f}) -> {grade}")
    ordered = [results[k] for k in sorted(results)]
    increasing = all(a <= b for a, b in zip(ordered, ordered[1:]))
    print(f"MSE increases with length: {'yes' if increasing else 'no'}")
    print(f"eval MSE: {'PASS' if ok else 'FAIL'}")
    return ok


def check_mnist(lines):
    pattern = re.compile(rf"^({'|'.join(TRANSFORMS)}) : (\{{.*\}})$")
    rows = last_block(lines, pattern)
    if not rows:
        print("rule separation: FAIL (no transform statistics found)")
        return False
    table = {m.group(1): literal(m.group(2)) for m in rows}
    for name in sorted(table):
        print(f"  {name}: {table[name]}")
    separated = one_to_one(table)
    print(f"rule separation: {'PASS' if separated else 'FAIL'} (purity {purity(table):.1%})")
    return separated


CHECKS = {"arith-train": check_arith_train, "arith-eval": check_arith_eval, "mnist": check_mnist}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=CHECKS)
    parser.add_argument("log")
    args = parser.parse_args()
    with open(args.log, errors="replace") as f:
        lines = f.read().splitlines()
    print(f"== {args.kind}: {args.log}")
    sys.exit(0 if CHECKS[args.kind](lines) else 1)


if __name__ == "__main__":
    main()
