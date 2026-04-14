#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent
BENCHMARK_ROOT = REPO_ROOT / 'benchmark_reports'
TEST_RESULTS_ROOT = REPO_ROOT / 'test_results'
MODEL_NAME = 'PatchTST_VarToken'

ABLATED_LOG_RE = re.compile(
    r'^(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)_(?P<interaction>full|restricted)_(?P<token_usage>all_tokens|patch_only)_pl(?P<pred_len>\d+)_seed(?P<seed>\d+)\.log$'
)
BASELINE_LOG_RE = re.compile(
    r'^(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)_pl(?P<pred_len>\d+)_seed(?P<seed>\d+)\.log$'
)
LEGACY_LOG_RE = re.compile(
    r'^(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)_seed(?P<seed>\d+)\.log$'
)
SINGLE_PRED_RE = re.compile(r'_pl(?P<pred_len>\d+)_')
ABLATED_MODEL_RE = re.compile(
    r'(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)_(?P<interaction>full|restricted)_(?P<token_usage>all_tokens|patch_only)_pl(?P<pred_len>\d+)_seed(?P<seed>\d+)$'
)
BASELINE_MODEL_RE = re.compile(
    r'(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)_pl(?P<pred_len>\d+)_seed(?P<seed>\d+)$'
)
CONCISE_TEST_DIR_RE = re.compile(
    r'^(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)-(?P<interaction>full|restricted)-(?P<token_usage>all_tokens|patch_only)_pred_len(?P<pred_len>\d+)_seed(?P<seed>\d+)_PatchTST_VarToken$'
)
LONG_ABLATED_TEST_DIR_RE = re.compile(
    r'.*?_(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)_(?P<interaction>full|restricted)_(?P<token_usage>all_tokens|patch_only)_pl(?P<pred_len>\d+)_seed(?P<seed>\d+)_PatchTST_VarToken.*'
)
LONG_BASELINE_TEST_DIR_RE = re.compile(
    r'.*?_(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)_pl(?P<pred_len>\d+)_seed(?P<seed>\d+)_PatchTST_VarToken.*'
)
LONG_LEGACY_TEST_DIR_RE = re.compile(
    r'.*?_(?P<dataset>etth1|ettm1|weather)_(?P<head>channel|global)_seed(?P<seed>\d+)_PatchTST_VarToken.*_pl(?P<pred_len>\d+).*'
)


def build_experiment_label(head: str, interaction: str, token_usage: str) -> str:
    return f'{head}-{interaction}-{token_usage}'


def parse_log_name(log_name: str, suite_name: str) -> Optional[Tuple[str, int, int, str]]:
    match = ABLATED_LOG_RE.fullmatch(log_name)
    if match:
        info = match.groupdict()
        return (
            info['dataset'],
            int(info['pred_len']),
            int(info['seed']),
            build_experiment_label(info['head'], info['interaction'], info['token_usage']),
        )

    match = BASELINE_LOG_RE.fullmatch(log_name)
    if match:
        info = match.groupdict()
        return (
            info['dataset'],
            int(info['pred_len']),
            int(info['seed']),
            build_experiment_label(info['head'], 'full', 'all_tokens'),
        )

    match = LEGACY_LOG_RE.fullmatch(log_name)
    if match:
        suite_match = SINGLE_PRED_RE.search(suite_name)
        if suite_match is None:
            return None
        info = match.groupdict()
        return (
            info['dataset'],
            int(suite_match.group('pred_len')),
            int(info['seed']),
            build_experiment_label(info['head'], 'full', 'all_tokens'),
        )

    return None


def parse_test_result_dir_name(dir_name: str) -> Optional[Tuple[str, int, int, str]]:
    match = CONCISE_TEST_DIR_RE.fullmatch(dir_name)
    if match:
        info = match.groupdict()
        return (
            info['dataset'],
            int(info['pred_len']),
            int(info['seed']),
            build_experiment_label(info['head'], info['interaction'], info['token_usage']),
        )

    match = LONG_ABLATED_TEST_DIR_RE.fullmatch(dir_name)
    if match:
        info = match.groupdict()
        return (
            info['dataset'],
            int(info['pred_len']),
            int(info['seed']),
            build_experiment_label(info['head'], info['interaction'], info['token_usage']),
        )

    match = LONG_BASELINE_TEST_DIR_RE.fullmatch(dir_name)
    if match:
        info = match.groupdict()
        return (
            info['dataset'],
            int(info['pred_len']),
            int(info['seed']),
            build_experiment_label(info['head'], 'full', 'all_tokens'),
        )

    match = LONG_LEGACY_TEST_DIR_RE.fullmatch(dir_name)
    if match:
        info = match.groupdict()
        return (
            info['dataset'],
            int(info['pred_len']),
            int(info['seed']),
            build_experiment_label(info['head'], 'full', 'all_tokens'),
        )

    return None


def parse_active_run_tokens() -> set[str]:
    active_tokens: set[str] = set()
    result = subprocess.run(
        ['ps', '-eo', 'cmd'],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    for line in result.stdout.splitlines():
        if 'run_longExp.py' not in line or f'--model {MODEL_NAME}' not in line:
            continue
        model_match = re.search(r'--model_id\s+(\S+)', line)
        if model_match is None:
            continue
        model_id = model_match.group(1)
        active_tokens.add(model_id)
        match = ABLATED_MODEL_RE.search(model_id)
        if match:
            info = match.groupdict()
            active_tokens.add(
                f"{info['dataset']}_{info['head']}_{info['interaction']}_{info['token_usage']}_pl{info['pred_len']}_seed{info['seed']}.log"
            )
            active_tokens.add(
                f"{info['dataset']}_{info['head']}-{info['interaction']}-{info['token_usage']}_pred_len{info['pred_len']}_seed{info['seed']}_{MODEL_NAME}"
            )
            active_tokens.add(
                f"{info['dataset']}_{info['head']}_{info['interaction']}_{info['token_usage']}_pl{info['pred_len']}_seed{info['seed']}"
            )
            continue
        match = BASELINE_MODEL_RE.search(model_id)
        if match:
            info = match.groupdict()
            active_tokens.add(f"{info['dataset']}_{info['head']}_pl{info['pred_len']}_seed{info['seed']}.log")
            active_tokens.add(
                f"{info['dataset']}_{info['head']}-full-all_tokens_pred_len{info['pred_len']}_seed{info['seed']}_{MODEL_NAME}"
            )
            active_tokens.add(f"{info['dataset']}_{info['head']}_pl{info['pred_len']}_seed{info['seed']}")
    return active_tokens


def build_log_target(suite_dir: Path, experiment_label: str, dataset: str, pred_len: int, seed: int) -> Path:
    return suite_dir / experiment_label / dataset / f'pred_len{pred_len}' / f'seed{seed}.log'


def build_test_target(experiment_label: str, dataset: str, pred_len: int, seed: int) -> Path:
    return TEST_RESULTS_ROOT / experiment_label / dataset / f'pred_len{pred_len}' / f'seed{seed}'


def move_flat_logs(suite_dir: Path, active_tokens: set[str]) -> tuple[int, int]:
    moved = 0
    skipped_active = 0
    for log_path in sorted(suite_dir.glob('*.log')):
        parsed = parse_log_name(log_path.name, suite_dir.name)
        if parsed is None:
            continue
        if log_path.name in active_tokens:
            skipped_active += 1
            continue
        dataset, pred_len, seed, experiment_label = parsed
        target_path = build_log_target(suite_dir, experiment_label, dataset, pred_len, seed)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists():
            if log_path.resolve() != target_path.resolve():
                raise RuntimeError(f'Target already exists for {log_path}: {target_path}')
            continue
        log_path.rename(target_path)
        moved += 1
    return moved, skipped_active


def rewrite_per_run_csv(suite_dir: Path) -> bool:
    csv_path = suite_dir / 'per_run_metrics.csv'
    if not csv_path.is_file():
        return False

    with csv_path.open('r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            return False
        rows = list(reader)

    changed = False
    for row in rows:
        log_file = row.get('log_file', '')
        if '/' in log_file:
            continue
        parsed = parse_log_name(log_file, suite_dir.name)
        if parsed is None:
            continue
        dataset, pred_len, seed, experiment_label = parsed
        target_path = build_log_target(suite_dir, experiment_label, dataset, pred_len, seed)
        relative_path = target_path.relative_to(suite_dir)
        if row['log_file'] != str(relative_path):
            row['log_file'] = str(relative_path)
            changed = True

    if changed:
        tmp_path = csv_path.with_suffix('.tmp')
        with tmp_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        tmp_path.replace(csv_path)
    return changed


def merge_directory_contents(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in sorted(src_dir.iterdir()):
        target = dst_dir / child.name
        if target.exists():
            if child.is_dir() and target.is_dir():
                merge_directory_contents(child, target)
                child.rmdir()
                continue
            raise RuntimeError(f'Target already exists while merging {child} -> {target}')
        shutil.move(str(child), str(target))


def reorganize_test_results(active_tokens: set[str]) -> tuple[int, int]:
    if not TEST_RESULTS_ROOT.exists():
        return 0, 0

    moved = 0
    skipped_active = 0
    for path in sorted(TEST_RESULTS_ROOT.iterdir()):
        if not path.is_dir():
            continue
        parsed = parse_test_result_dir_name(path.name)
        if parsed is None:
            continue
        if any(token and token in path.name for token in active_tokens):
            skipped_active += 1
            continue
        dataset, pred_len, seed, experiment_label = parsed
        target_dir = build_test_target(experiment_label, dataset, pred_len, seed)
        if target_dir.exists():
            merge_directory_contents(path, target_dir)
            path.rmdir()
        else:
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target_dir)
        moved += 1
    return moved, skipped_active


def main() -> None:
    active_tokens = parse_active_run_tokens()
    moved_logs_total = 0
    skipped_active_logs_total = 0
    moved_test_results_total = 0
    skipped_active_test_results_total = 0
    updated_csvs = []

    for suite_dir in sorted(BENCHMARK_ROOT.iterdir()):
        if not suite_dir.is_dir():
            continue
        moved_logs, skipped_active_logs = move_flat_logs(suite_dir, active_tokens)
        moved_logs_total += moved_logs
        skipped_active_logs_total += skipped_active_logs
        if rewrite_per_run_csv(suite_dir):
            updated_csvs.append(str(suite_dir.relative_to(BENCHMARK_ROOT) / 'per_run_metrics.csv'))

    moved_test_results_total, skipped_active_test_results_total = reorganize_test_results(active_tokens)

    print(f'moved_logs={moved_logs_total}')
    print(f'skipped_active_logs={skipped_active_logs_total}')
    print(f'moved_test_results={moved_test_results_total}')
    print(f'skipped_active_test_results={skipped_active_test_results_total}')
    if updated_csvs:
        print('updated_csvs=')
        for csv_rel in updated_csvs:
            print(f'  {csv_rel}')


if __name__ == '__main__':
    main()
