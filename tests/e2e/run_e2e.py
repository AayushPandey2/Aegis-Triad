"""Standalone E2E runner and self-check tool for ``tests/e2e/``."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import py_compile
import re
import sys
import tempfile
from typing import Any
import unittest

import numpy as np
from PIL import Image

E2E_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = E2E_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.e2e.harness import (  # noqa: E402
    DISTRACTOR_CATEGORIES,
    PORTRAIT_SOURCES,
    build_synthetic_12mp_fixture,
    build_synthetic_data_root,
    resolve_torch_python,
    scan_python_placeholders,
    validate_distractors_manifest,
    validate_portraits_manifest,
    validate_splits_json,
    validate_target_index,
)

TIER_FILES: dict[int, str] = {
    1: "test_tier1_features.py",
    2: "test_tier2_boundaries.py",
    3: "test_tier3_pairwise.py",
    4: "test_tier4_scenarios.py",
}

TIER_MIN_COUNTS: dict[int, int] = {
    1: 85,
    2: 85,
    3: 17,
    4: 9,
}
TOTAL_MIN_COUNT: int = 196
PER_FEATURE_MIN_COUNT: int = 5
NUM_FEATURES: int = 17


def _iter_test_cases(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    cases: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            cases.extend(_iter_test_cases(item))
        else:
            cases.append(item)
    return cases


def _discover_tier_suite(tier: int) -> tuple[unittest.TestSuite, list[str]]:
    filename = TIER_FILES[tier]
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(E2E_DIR), pattern=filename, top_level_dir=str(REPO_ROOT))
    errors = list(getattr(loader, "errors", []))
    return suite, errors


def _filter_suite_by_feature(suite: unittest.TestSuite, feature: int) -> unittest.TestSuite:
    prefix = f"test_f{feature:02d}_"
    tag = f"_f{feature:02d}_"
    filtered = unittest.TestSuite()
    for case in _iter_test_cases(suite):
        method_name = getattr(case, "_testMethodName", "")
        if method_name.startswith(prefix) or tag in method_name:
            filtered.addTest(case)
    return filtered


def _run_fixture_self_tests() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cloak_e2e_selfcheck_") as tmp_str:
        tmp = Path(tmp_str)
        fix_12mp = build_synthetic_12mp_fixture(tmp / "fixture_12mp")
        img_path = Path(fix_12mp["image_path"])
        mask_path = Path(fix_12mp["mask_path"])
        if not img_path.is_file() or not mask_path.is_file():
            raise AssertionError("12 MP fixture did not create image_path and mask_path")
        with Image.open(img_path) as im:
            if im.size != (4000, 3000):
                raise AssertionError(f"Expected 12 MP image size (4000, 3000), got {im.size}")
        with Image.open(mask_path) as mk:
            if mk.size != (4000, 3000):
                raise AssertionError(f"Expected 12 MP mask size (4000, 3000), got {mk.size}")
        sd = fix_12mp["signed_distance"]
        if sd.shape != (3000, 4000):
            raise AssertionError(f"Expected signed_distance shape (3000, 4000), got {sd.shape}")
        if not (np.any(sd <= 0.0) and np.any((sd > 0.0) & (sd <= 48.0)) and np.any(sd > 48.0)):
            raise AssertionError("12 MP signed_distance missing exterior, 48px skirt, or interior region")

        data_bundle = build_synthetic_data_root(tmp / "data_root")
        portraits = validate_portraits_manifest(data_bundle["portraits_manifest"], min_records=12)
        distractors = validate_distractors_manifest(data_bundle["distractors_manifest"], min_records=12)

        portrait_ids = {rec["id"] for rec in portraits}
        portrait_clusters = {rec["id"]: rec["identity_cluster"] for rec in portraits}
        distractor_ids = {rec["id"] for rec in distractors}

        sources_present = {rec["source"] for rec in portraits}
        if sources_present != set(PORTRAIT_SOURCES):
            raise AssertionError(f"Synthetic portraits missing sources: {set(PORTRAIT_SOURCES) - sources_present}")
        fitz_present = {rec["fitzpatrick"] for rec in portraits}
        if fitz_present != {1, 2, 3, 4, 5, 6}:
            raise AssertionError(f"Synthetic portraits missing Fitzpatrick types: {{1..6}} vs {fitz_present}")

        cats_present = {rec["category"] for rec in distractors}
        if cats_present != set(DISTRACTOR_CATEGORIES):
            raise AssertionError(f"Synthetic distractors missing categories: {set(DISTRACTOR_CATEGORIES) - cats_present}")

        splits = validate_splits_json(
            data_bundle["splits_json"],
            known_portrait_ids=portrait_ids,
            portrait_clusters=portrait_clusters,
        )
        if not splits["stage3_12mp"]:
            raise AssertionError("Synthetic splits stage3_12mp must be non-empty")

        validate_target_index(
            data_bundle["target_index_manifest"],
            known_portrait_ids=portrait_ids,
            known_distractor_ids=distractor_ids,
            portrait_clusters=portrait_clusters,
            min_records=12,
        )

    return {
        "fixture_12mp": "4000x3000 OK",
        "synthetic_data_root": f"{len(portraits)} portraits, {len(distractors)} distractors OK",
    }


def _check_all_e2e_syntax_and_stubs() -> tuple[list[str], list[str]]:
    py_files = sorted(E2E_DIR.glob("*.py"))
    checked: list[str] = []
    violations: list[str] = []
    for path in py_files:
        checked.append(path.name)
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
        py_compile.compile(str(path), doraise=True)
        violations.extend(scan_python_placeholders(path, test_only_pass_check=True))
    return checked, violations


def run_self_check(*, allow_partial: bool = False, json_report: str | None = None) -> int:
    """Validate E2E harness compilation, synthetic fixtures, stub hygiene, and test inventory."""
    print("=== Cloak E2E Self-Check ===")
    checked_files, stub_violations = _check_all_e2e_syntax_and_stubs()
    print(f"[PASS] Syntax & AST compiled {len(checked_files)} files: {', '.join(checked_files)}")

    if stub_violations:
        print("[FAIL] Placeholder / stub violations detected:")
        for v in stub_violations:
            print(f"  - {v}")
        return 1
    print("[PASS] Zero banned placeholder/stub patterns in tests/e2e/*.py")

    fixture_status = _run_fixture_self_tests()
    print(f"[PASS] Live fixture self-tests: {fixture_status['fixture_12mp']}, {fixture_status['synthetic_data_root']}")

    tier_counts: dict[int, int] = {}
    missing_tiers: list[int] = []
    loader_errors: list[str] = []
    feature_counts: dict[int, dict[int, int]] = {1: {}, 2: {}}

    for tier, filename in TIER_FILES.items():
        tier_path = E2E_DIR / filename
        if not tier_path.is_file():
            missing_tiers.append(tier)
            tier_counts[tier] = 0
            continue
        suite, errs = _discover_tier_suite(tier)
        if errs:
            loader_errors.extend(errs)
        cases = _iter_test_cases(suite)
        tier_counts[tier] = len(cases)
        if tier in (1, 2):
            counts = {f: 0 for f in range(1, NUM_FEATURES + 1)}
            for case in cases:
                m = re.match(r"^test_f(\d{2})_", getattr(case, "_testMethodName", ""))
                if m:
                    fnum = int(m.group(1))
                    if 1 <= fnum <= NUM_FEATURES:
                        counts[fnum] += 1
            feature_counts[tier] = counts

    total_tests = sum(tier_counts.values())
    print("\n--- E2E Inventory Status ---")
    for tier in sorted(TIER_FILES):
        filename = TIER_FILES[tier]
        req = TIER_MIN_COUNTS[tier]
        if tier in missing_tiers:
            print(f"  Tier {tier} ({filename}): MISSING (required >= {req})")
        else:
            count = tier_counts[tier]
            state = "OK" if count >= req else "BELOW_THRESHOLD"
            print(f"  Tier {tier} ({filename}): {count} tests (required >= {req}) [{state}]")
    print(f"  Total discovered: {total_tests} tests (required >= {TOTAL_MIN_COUNT})")

    inventory_failures: list[str] = []
    if loader_errors:
        inventory_failures.extend(f"Loader error: {e}" for e in loader_errors)
    if missing_tiers:
        inventory_failures.append(f"Missing tier files for tiers: {missing_tiers}")
    for tier, req in TIER_MIN_COUNTS.items():
        if tier not in missing_tiers and tier_counts[tier] < req:
            inventory_failures.append(f"Tier {tier} count {tier_counts[tier]} < {req}")
    if total_tests < TOTAL_MIN_COUNT:
        inventory_failures.append(f"Total E2E tests {total_tests} < {TOTAL_MIN_COUNT}")
    for tier in (1, 2):
        if tier not in missing_tiers:
            low = [f for f, c in feature_counts[tier].items() if c < PER_FEATURE_MIN_COUNT]
            if low:
                inventory_failures.append(
                    f"Tier {tier} features with < {PER_FEATURE_MIN_COUNT} tests: {low}"
                )

    torch_py = resolve_torch_python()
    torch_status = torch_py if torch_py is not None else "UNAVAILABLE (torch-executing tests will skip cleanly)"
    print(f"\nTorch interpreter: {torch_status}")

    inventory_complete = len(inventory_failures) == 0
    if not inventory_complete:
        if allow_partial:
            print("\n[INFO] Partial/bootstrap inventory mode active; full 196+ suite inventory NOT complete:")
            for reason in inventory_failures:
                print(f"  - {reason}")
        else:
            print("\n[FAIL] E2E inventory check failed:")
            for reason in inventory_failures:
                print(f"  - {reason}")
            if json_report:
                _write_json_report(
                    json_report,
                    {
                        "mode": "self-check",
                        "inventory_complete": False,
                        "allow_partial": allow_partial,
                        "tier_counts": tier_counts,
                        "total": total_tests,
                        "inventory_failures": inventory_failures,
                        "torch_python": torch_py,
                        "success": False,
                    },
                )
            return 1
    else:
        print("[PASS] Full E2E inventory verified (all 4 tiers & features #1-#17 meet thresholds)")

    if json_report:
        _write_json_report(
            json_report,
            {
                "mode": "self-check",
                "inventory_complete": inventory_complete,
                "allow_partial": allow_partial,
                "tier_counts": tier_counts,
                "total": total_tests,
                "inventory_failures": inventory_failures,
                "torch_python": torch_py,
                "success": True,
            },
        )
    return 0


def _write_json_report(path_str: str, payload: dict[str, Any]) -> None:
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_tests(
    *,
    tier: str,
    feature: int | None,
    verbosity: int,
    json_report: str | None,
) -> int:
    """Discover and execute selected E2E tests."""
    tiers = [1, 2, 3, 4] if tier == "all" else [int(tier)]
    master_suite = unittest.TestSuite()
    for t in tiers:
        tier_path = E2E_DIR / TIER_FILES[t]
        if not tier_path.is_file():
            print(f"[FAIL] Missing tier test file: {tier_path}", file=sys.stderr)
            return 1
        suite, errs = _discover_tier_suite(t)
        if errs:
            for err in errs:
                print(f"[FAIL] Test discovery error: {err}", file=sys.stderr)
            return 1
        if feature is not None:
            suite = _filter_suite_by_feature(suite, feature)
        master_suite.addTest(suite)

    total = master_suite.countTestCases()
    if total == 0:
        print(
            f"[FAIL] Zero tests matched selection (tier={tier}, feature={feature}).",
            file=sys.stderr,
        )
        return 1

    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(master_suite)
    failed = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)
    passed = result.testsRun - failed - errors - skipped

    summary = {
        "mode": "run",
        "tier": tier,
        "feature": feature,
        "total": result.testsRun,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "torch_python": resolve_torch_python(),
        "success": result.wasSuccessful(),
    }
    if json_report:
        _write_json_report(json_report, summary)

    return 0 if result.wasSuccessful() else 1


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``run_e2e.py``."""
    parser = argparse.ArgumentParser(
        description="Run or self-check the Cloak opaque-box E2E test suite."
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Validate E2E syntax, synthetic fixture generators, stub hygiene, and test inventory.",
    )
    parser.add_argument(
        "--bootstrap-check",
        action="store_true",
        help="Alias for --allow-partial-inventory during pre-tier harness verification.",
    )
    parser.add_argument(
        "--allow-partial-inventory",
        action="store_true",
        help="Permit missing or partial test_tier*.py files during --self-check.",
    )
    parser.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "all"),
        default="all",
        help="Select E2E tier to execute (default: all).",
    )
    parser.add_argument(
        "--feature",
        type=int,
        choices=range(1, NUM_FEATURES + 1),
        metavar="1..17",
        default=None,
        help="Filter execution to a specific feature #1..#17.",
    )
    parser.add_argument(
        "--json-report",
        type=str,
        default=None,
        help="Optional path to write JSON execution/self-check summary.",
    )
    parser.add_argument(
        "--verbosity",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help="unittest verbosity level (default: 2).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_arg_parser().parse_args(argv)
    if args.self_check:
        allow_partial = bool(args.allow_partial_inventory or args.bootstrap_check)
        return run_self_check(allow_partial=allow_partial, json_report=args.json_report)
    return run_tests(
        tier=args.tier,
        feature=args.feature,
        verbosity=args.verbosity,
        json_report=args.json_report,
    )


if __name__ == "__main__":
    raise SystemExit(main())
