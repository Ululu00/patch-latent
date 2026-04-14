#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = REPO_ROOT / 'benchmark_reports'
RUNS_PER_DATASET = 5
BASE_SEED = 2021
SEQ_LEN = 96
PRED_LENS = [96, 192, 336, 720]
LABEL_LEN = 48
MODEL_NAME = 'PatchTST_VarToken'
INPUT_MODES = ['global_interleave', 'channel_patch_global_variate']
HEAD_TYPES = ['channel', 'global']
INTERACTION_MODES = ['full', 'restricted']
PREDICTION_TOKEN_USAGES = ['all_tokens', 'patch_only']
VARIATE_COMPRESSION_MODES = ['none', 'concat_mlp_latent', 'shared_trunk_latent', 'slot_attention_latent', 'perceiver_latent']
LATENT_DIVERSITY_LOSSES = ['none', 'orth', 'orth_var']
LATENT_PREDICTION_USAGES = ['encoder_only', 'all_tokens']
ATTENTION_MAP_BATCHES = 1
ATTENTION_MAP_SAMPLES = 1
PYTHON_BIN = Path(os.environ.get('PATCHTST_PYTHON', sys.executable)).resolve()
CSV_SCHEMA_MODE_LEGACY = 'legacy'
CSV_SCHEMA_MODE_SLIM_DEFAULTS = 'slim_defaults'
ATTENTION_STORAGE_MODE_BENCHMARK_REPORTS = 'benchmark_reports'
ATTENTION_STORAGE_MODE_TEST_RESULTS = 'test_results'
DEFAULT_NEW_SUITE_CSV_SCHEMA_MODE = CSV_SCHEMA_MODE_SLIM_DEFAULTS
DEFAULT_NEW_SUITE_ATTENTION_STORAGE_MODE = ATTENTION_STORAGE_MODE_TEST_RESULTS
SUITE_EXISTS_ACTION_APPEND = 'append'
SUITE_EXISTS_ACTION_NEW = 'new'
APPEND_PRESET_SOURCE_CURRENT = 'current'
APPEND_PRESET_SOURCE_SUITE = 'suite'
APPEND_PRESET_SOURCE_MERGE = 'merge'
BENCHMARK_APPEND_PRESET_SOURCE = APPEND_PRESET_SOURCE_CURRENT
PRESET_DEFAULTS = {
    'input_mode': 'channel_patch_global_variate',
    'head_type': 'channel',
    'interaction_mode': 'full',
}
BENCHMARK_SUITE_NAME = 'perceiver_orthvar_alltokens'
BENCHMARK_SUITE_EXISTS_ACTION = SUITE_EXISTS_ACTION_NEW


# Edit the preset list below to choose which ablations to run.
# You can use either a single value or a list of values in each field.
# You can also set a simple suite name here.
# If BENCHMARK_SUITE_NAME matches an existing suite:
# - BENCHMARK_SUITE_EXISTS_ACTION='append' -> append new presets/runs into that suite
# - BENCHMARK_SUITE_EXISTS_ACTION='new' -> create a new timestamp-suffixed suite name
# The fields below default to:
#   input_mode='channel_patch_global_variate'
#   head_type='channel'
#   interaction_mode='full'
# Example:
# {
#     'prediction_token_usage': 'all_tokens',
#     'variate_compression_mode': ['concat_mlp_latent', 'shared_trunk_latent'],
#     'num_latent_tokens': [4, 8, 12],
#     'latent_diversity_loss': ['orth_var', 'orth'],
#     'latent_prediction_usage': ['encoder_only', 'all_tokens'],
# }
# will expand into every valid combination automatically.
EXPERIMENT_PRESETS = [
    # {
    #     'input_mode': 'channel_patch_global_variate',
    #     'head_type': 'channel',
    #     'interaction_mode': 'full',
    #     'prediction_token_usage': 'all_tokens',
    # },
    # {
    #     'input_mode': 'channel_patch_global_variate',
    #     'head_type': 'channel',
    #     'interaction_mode': 'full',
    #     'prediction_token_usage': 'patch_only',
    # },
    # {
    #     'prediction_token_usage': 'all_tokens',
    #     'variate_compression_mode': ['concat_mlp_latent', 'shared_trunk_latent'],
    #     'num_latent_tokens': [8, 12],
    #     'latent_diversity_loss': ['orth_var'],
    #     'latent_prediction_usage': ['all_tokens'],
    # },
    # {
#     'prediction_token_usage': 'all_tokens',
#     'variate_compression_mode': 'slot_attention_latent',
#     'num_latent_tokens': [4, 8, 16, 32],
#     'latent_diversity_loss': ['orth_var'],
#     'latent_prediction_usage': ['all_tokens'],
#     'slot_num_iterations': [3],
#     'slot_balance_weight': [0.1, 0.01, 1e-],
# }
{
    'prediction_token_usage': 'all_tokens',
    'variate_compression_mode': 'perceiver_latent',
    'num_latent_tokens': [4, 8, 16, 32],
    'latent_diversity_loss': ['orth_var'],
    'latent_prediction_usage': ['all_tokens'],
    'perceiver_refinement_layers': [1, 2, 3],
}


 
]

# Edit only these paths if your dataset files move.
DATASETS = {
    # 'etth1': 'dataset/ETT/ETTh1.csv',
    # 'ettm1': 'dataset/ETT/ETTm1.csv',
    'weather': 'dataset/weather/weather.csv',
    'traffic': 'dataset/traffic/traffic.csv',
    'electricity': 'dataset/electricity/electricity.csv',

}

# Add ablation metadata here later if you want extra summary CSV columns.
SUMMARY_TAGS: Dict[str, str] = {}

COMMON_ARGS = {
    'model': MODEL_NAME,
    'features': 'M',
    'target': 'OT',
    'seq_len': SEQ_LEN,
    'label_len': LABEL_LEN,
    'patch_len': 16,
    'stride': 8,
    'padding_patch': 'end',
    'e_layers': 3,
    'head_dropout': 0.0,
    'itr': 1,
    'num_workers': 0,
    'des': 'benchmark',
    'save_attention_maps': True,
    'attention_map_batches': ATTENTION_MAP_BATCHES,
    'attention_map_samples': ATTENTION_MAP_SAMPLES,
    'variate_compression_mode': 'none',
    'num_latent_tokens': 4,
    'latent_diversity_loss': 'none',
    'latent_prediction_usage': 'encoder_only',
    'latent_diversity_weight': 1e-3,
    'latent_variance_floor': 0.1,
    'slot_num_iterations': 3,
    'slot_eps': 1e-8,
    'slot_balance_weight': 1e-3,
    'perceiver_refinement_layers': 1,
}

# Dataset-specific model/data hyperparameters are loaded from scripts/PatchTST/<dataset>.sh.
# Keep this empty unless you intentionally need a one-off benchmark-only override.
DATASET_CONFIGS: Dict[str, Dict[str, object]] = {}

METRIC_RE = re.compile(r'mse:([0-9eE+\-.]+), mae:([0-9eE+\-.]+), rse:([0-9eE+\-.]+)')
PATCHTST_SCRIPT_CONFIG_KEYS = {
    'data': str,
    'freq': str,
    'enc_in': int,
    'dec_in': int,
    'c_out': int,
    'n_heads': int,
    'd_model': int,
    'd_ff': int,
    'dropout': float,
    'fc_dropout': float,
    'train_epochs': int,
    'batch_size': int,
    'learning_rate': float,
    'patience': int,
    'lradj': str,
    'pct_start': float,
}


def _parse_shell_variables(script_text: str) -> Dict[str, str]:
    variables: Dict[str, str] = {}
    for line in script_text.splitlines():
        match = re.match(r'\s*([A-Za-z_][A-Za-z0-9_]*)=(.+?)\s*$', line)
        if not match:
            continue
        name, value = match.groups()
        value = value.strip().strip('"').strip("'")
        variables[name] = value
    return variables


def _resolve_script_value(value: str, variables: Dict[str, str]) -> str:
    value = value.strip().strip('"').strip("'")
    if value.startswith('$') and re.match(r'^\$[A-Za-z_][A-Za-z0-9_]*$', value):
        return variables.get(value[1:], value)
    return value


def load_patchtst_script_dataset_config(dataset_key: str) -> Optional[Dict[str, object]]:
    script_path = REPO_ROOT / 'scripts' / 'PatchTST' / f'{dataset_key}.sh'
    if not script_path.is_file():
        return None

    script_text = script_path.read_text(encoding='utf-8')
    variables = _parse_shell_variables(script_text)
    command_text = re.sub(r'\\\s*\n', ' ', script_text)
    command_text = command_text.replace('\\', ' ')

    parsed_args: Dict[str, str] = {}
    for key, value in re.findall(r'--([A-Za-z_][A-Za-z0-9_]*)\s+([^\\\s>]+)', command_text):
        if key in PATCHTST_SCRIPT_CONFIG_KEYS:
            parsed_args[key] = _resolve_script_value(value, variables)

    if 'enc_in' not in parsed_args:
        return None

    config: Dict[str, object] = {}
    for key, caster in PATCHTST_SCRIPT_CONFIG_KEYS.items():
        if key not in parsed_args:
            continue
        config[key] = caster(parsed_args[key])

    enc_in = int(config['enc_in'])
    config.setdefault('data', 'custom')
    data_name = str(config.get('data', '')).lower()
    config.setdefault('freq', 't' if data_name.startswith('ettm') else 'h')
    config.setdefault('dec_in', enc_in)
    config.setdefault('c_out', enc_in)
    return config


def build_current_dataset_configs(dataset_paths: Dict[str, str]) -> Dict[str, Dict[str, object]]:
    configs: Dict[str, Dict[str, object]] = {}
    for dataset_key in dataset_paths:
        script_config = load_patchtst_script_dataset_config(dataset_key)
        if script_config is not None:
            configs[dataset_key] = script_config

        if dataset_key in DATASET_CONFIGS:
            configs.setdefault(dataset_key, {})
            configs[dataset_key].update(DATASET_CONFIGS[dataset_key])
    return configs


def format_mean_std(values: List[float]) -> str:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f'{mean:.4f} ± {std:.4f}'


def format_mean(values: List[float]) -> str:
    return f'{statistics.fmean(values):.4f}'


def parse_metrics(output: str) -> Tuple[float, float]:
    matches = METRIC_RE.findall(output)
    if not matches:
        raise RuntimeError('Could not find mse/mae in run output.')
    mse_str, mae_str, _ = matches[-1]
    return float(mse_str), float(mae_str)


def is_grid_value(value: object) -> bool:
    return isinstance(value, (list, tuple))


def normalize_suite_exists_action(action: str) -> str:
    if action not in {SUITE_EXISTS_ACTION_APPEND, SUITE_EXISTS_ACTION_NEW}:
        raise ValueError(f'Unsupported suite exists action: {action}')
    return action


def normalize_append_preset_source(source: str) -> str:
    if source not in {
        APPEND_PRESET_SOURCE_CURRENT,
        APPEND_PRESET_SOURCE_SUITE,
        APPEND_PRESET_SOURCE_MERGE,
    }:
        raise ValueError(f'Unsupported append preset source: {source}')
    return source


def sanitize_suite_name(name: str) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9._-]+', '_', name.strip())
    return cleaned.strip('._-')


def build_auto_suite_name() -> str:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f'{MODEL_NAME.lower()}_{timestamp}'


def expand_preset_grid(preset: Dict[str, object]) -> List[Dict[str, object]]:
    scalar_items: List[Tuple[str, object]] = []
    grid_keys: List[str] = []
    grid_values: List[List[object]] = []

    for key, value in preset.items():
        if is_grid_value(value):
            candidates = list(value)
            if not candidates:
                raise ValueError(f'Preset field {key} cannot be an empty list.')
            grid_keys.append(key)
            grid_values.append(candidates)
        else:
            scalar_items.append((key, value))

    if not grid_keys:
        return [dict(preset)]

    expanded_presets: List[Dict[str, object]] = []
    for combination in itertools.product(*grid_values):
        expanded_preset = dict(scalar_items)
        for key, chosen_value in zip(grid_keys, combination):
            expanded_preset[key] = chosen_value
        expanded_presets.append(expanded_preset)
    return expanded_presets


def expand_experiment_presets(presets: List[Dict[str, object]]) -> List[Dict[str, object]]:
    expanded_presets: List[Dict[str, object]] = []
    for preset in presets:
        expanded_presets.extend(expand_preset_grid(preset))
    return expanded_presets


def get_preset_variate_compression_mode(preset: Dict[str, object]) -> str:
    return str(preset.get('variate_compression_mode', COMMON_ARGS['variate_compression_mode']))


def get_preset_input_mode(preset: Dict[str, object]) -> str:
    return str(preset.get('input_mode', PRESET_DEFAULTS['input_mode']))


def get_preset_head_type(preset: Dict[str, object]) -> str:
    return str(preset.get('head_type', PRESET_DEFAULTS['head_type']))


def get_preset_interaction_mode(preset: Dict[str, object]) -> str:
    return str(preset.get('interaction_mode', PRESET_DEFAULTS['interaction_mode']))


def get_preset_num_latent_tokens(preset: Dict[str, object]) -> int:
    return int(preset.get('num_latent_tokens', COMMON_ARGS['num_latent_tokens']))


def get_preset_latent_diversity_loss(preset: Dict[str, object]) -> str:
    return str(preset.get('latent_diversity_loss', COMMON_ARGS['latent_diversity_loss']))


def get_preset_latent_prediction_usage(preset: Dict[str, object]) -> str:
    return str(preset.get('latent_prediction_usage', COMMON_ARGS['latent_prediction_usage']))


def get_preset_slot_num_iterations(preset: Dict[str, object]) -> int:
    return int(preset.get('slot_num_iterations', COMMON_ARGS['slot_num_iterations']))


def get_preset_slot_eps(preset: Dict[str, object]) -> float:
    return float(preset.get('slot_eps', COMMON_ARGS['slot_eps']))


def get_preset_slot_balance_weight(preset: Dict[str, object]) -> float:
    return float(preset.get('slot_balance_weight', COMMON_ARGS['slot_balance_weight']))


def get_preset_perceiver_refinement_layers(preset: Dict[str, object]) -> int:
    return int(preset.get('perceiver_refinement_layers', COMMON_ARGS['perceiver_refinement_layers']))


def build_compression_suffix(preset: Dict[str, object]) -> str:
    compression_mode = get_preset_variate_compression_mode(preset)
    if compression_mode == 'none':
        return ''
    suffix = (
        f"__{compression_mode}"
        f"-k{get_preset_num_latent_tokens(preset)}"
        f"-loss{get_preset_latent_diversity_loss(preset)}"
        f"-pred{get_preset_latent_prediction_usage(preset)}"
    )
    if compression_mode == 'slot_attention_latent':
        suffix += f"-iter{get_preset_slot_num_iterations(preset)}"
        suffix += f"-bal{get_preset_slot_balance_weight(preset):g}"
        slot_eps = get_preset_slot_eps(preset)
        if slot_eps != COMMON_ARGS['slot_eps']:
            suffix += f"-eps{slot_eps:g}"
    if compression_mode == 'perceiver_latent':
        suffix += f"-ref{get_preset_perceiver_refinement_layers(preset)}"
    return suffix


def build_prediction_label(preset: Dict[str, object]) -> str:
    compression_mode = get_preset_variate_compression_mode(preset)
    if compression_mode == 'none':
        return str(preset['prediction_token_usage'])
    return f"latent_{get_preset_latent_prediction_usage(preset)}"


def build_preset_id(preset: Dict[str, object]) -> str:
    compression_mode = get_preset_variate_compression_mode(preset)
    input_mode = get_preset_input_mode(preset)
    head_type = get_preset_head_type(preset)
    interaction_mode = get_preset_interaction_mode(preset)
    if compression_mode == 'none':
        return '_'.join(
            [
                input_mode,
                head_type,
                interaction_mode,
                str(preset['prediction_token_usage']),
            ]
        )
    latent_prediction_usage = get_preset_latent_prediction_usage(preset)
    preset_id = (
        f"{input_mode}_{head_type}_{interaction_mode}_latent_{latent_prediction_usage}"
        f"__{compression_mode}_k{get_preset_num_latent_tokens(preset)}"
        f"_loss_{get_preset_latent_diversity_loss(preset)}"
        f"_pred_{latent_prediction_usage}"
    )
    if compression_mode == 'slot_attention_latent':
        preset_id += (
            f"_iter_{get_preset_slot_num_iterations(preset)}"
            f"_bal_{get_preset_slot_balance_weight(preset):g}"
        )
        slot_eps = get_preset_slot_eps(preset)
        if slot_eps != COMMON_ARGS['slot_eps']:
            preset_id += f"_eps_{slot_eps:g}"
    if compression_mode == 'perceiver_latent':
        preset_id += f"_ref_{get_preset_perceiver_refinement_layers(preset)}"
    return preset_id


def build_experiment_label(preset: Dict[str, object]) -> str:
    return (
        f"{get_preset_input_mode(preset)}__{get_preset_head_type(preset)}-{get_preset_interaction_mode(preset)}-{build_prediction_label(preset)}"
        f"{build_compression_suffix(preset)}"
    )


def build_setting_hint(dataset_key: str, preset: Dict[str, object], pred_len: int, seed: int) -> str:
    head_label = (
        f"{get_preset_head_type(preset)}-{get_preset_interaction_mode(preset)}-"
        f"{build_prediction_label(preset)}{build_compression_suffix(preset)}"
    )
    return f"{dataset_key} / {get_preset_input_mode(preset)} / {head_label} / pred_len {pred_len} / seed {seed} / {MODEL_NAME}"


def build_preset_root(suite_dir: Path, preset: Dict[str, object]) -> Path:
    return suite_dir / build_experiment_label(preset)


def build_dataset_root(suite_dir: Path, preset: Dict[str, object], dataset_key: str) -> Path:
    return build_preset_root(suite_dir, preset) / dataset_key


def build_pred_len_root(suite_dir: Path, preset: Dict[str, object], dataset_key: str, pred_len: int) -> Path:
    return build_dataset_root(suite_dir, preset, dataset_key) / f'pred_len{pred_len}'


def build_log_path(suite_dir: Path, preset: Dict[str, object], dataset_key: str, pred_len: int, seed: int) -> Path:
    return build_pred_len_root(suite_dir, preset, dataset_key, pred_len) / f'seed{seed}.log'


def build_attention_root(suite_dir: Path, preset: Dict[str, object], dataset_key: str, pred_len: int) -> Path:
    return build_pred_len_root(suite_dir, preset, dataset_key, pred_len) / 'attention_maps'


def validate_csv_schema_mode(csv_schema_mode: str) -> str:
    if csv_schema_mode not in {CSV_SCHEMA_MODE_LEGACY, CSV_SCHEMA_MODE_SLIM_DEFAULTS}:
        raise ValueError(f'Unsupported csv_schema_mode: {csv_schema_mode}')
    return csv_schema_mode


def validate_attention_storage_mode(attention_storage_mode: str) -> str:
    if attention_storage_mode not in {
        ATTENTION_STORAGE_MODE_BENCHMARK_REPORTS,
        ATTENTION_STORAGE_MODE_TEST_RESULTS,
    }:
        raise ValueError(f'Unsupported attention_storage_mode: {attention_storage_mode}')
    return attention_storage_mode


def build_common_csv_fields(preset: Dict[str, object], csv_schema_mode: str) -> Dict[str, object]:
    row = {
        'prediction_token_usage': preset['prediction_token_usage'],
        'variate_compression_mode': get_preset_variate_compression_mode(preset),
        'num_latent_tokens': get_preset_num_latent_tokens(preset),
        'latent_diversity_loss': get_preset_latent_diversity_loss(preset),
        'latent_prediction_usage': get_preset_latent_prediction_usage(preset),
        'slot_num_iterations': get_preset_slot_num_iterations(preset),
        'slot_eps': get_preset_slot_eps(preset),
        'slot_balance_weight': get_preset_slot_balance_weight(preset),
        'perceiver_refinement_layers': get_preset_perceiver_refinement_layers(preset),
    }
    if csv_schema_mode == CSV_SCHEMA_MODE_LEGACY:
        row.update(
            {
                'input_mode': get_preset_input_mode(preset),
                'head_type': get_preset_head_type(preset),
                'interaction_mode': get_preset_interaction_mode(preset),
            }
        )
    return row


def build_summary_fieldnames(csv_schema_mode: str) -> List[str]:
    fieldnames = ['time', 'dataset', 'preset_id']
    if csv_schema_mode == CSV_SCHEMA_MODE_LEGACY:
        fieldnames.extend(['input_mode', 'head_type', 'interaction_mode'])
    fieldnames.extend(
        [
            'prediction_token_usage',
            'variate_compression_mode',
            'num_latent_tokens',
            'latent_diversity_loss',
            'latent_prediction_usage',
            'slot_num_iterations',
            'slot_eps',
            'slot_balance_weight',
            'perceiver_refinement_layers',
            'pred_len',
            'MSE',
            'MAE',
        ]
    )
    fieldnames.extend(SUMMARY_TAGS.keys())
    return fieldnames


def build_per_run_fieldnames(csv_schema_mode: str) -> List[str]:
    fieldnames = ['time', 'dataset', 'preset_id']
    if csv_schema_mode == CSV_SCHEMA_MODE_LEGACY:
        fieldnames.extend(['input_mode', 'head_type', 'interaction_mode'])
    fieldnames.extend(
        [
            'prediction_token_usage',
            'variate_compression_mode',
            'num_latent_tokens',
            'latent_diversity_loss',
            'latent_prediction_usage',
            'slot_num_iterations',
            'slot_eps',
            'slot_balance_weight',
            'perceiver_refinement_layers',
            'pred_len',
            'seed',
            'setting_hint',
            'log_file',
            'mse',
            'mae',
        ]
    )
    return fieldnames


def validate_experiment_preset(preset: Dict[str, object]) -> None:
    list_like_keys = [key for key, value in preset.items() if is_grid_value(value)]
    if list_like_keys:
        raise ValueError(
            f'Preset contains list-valued fields after expansion step: {sorted(list_like_keys)}. '
            'Expand presets before validation.'
        )

    required_keys = {'prediction_token_usage'}
    missing_keys = required_keys.difference(preset.keys())
    if missing_keys:
        raise ValueError(f'Missing preset keys: {sorted(missing_keys)}')

    input_mode = get_preset_input_mode(preset)
    head_type = get_preset_head_type(preset)
    interaction_mode = get_preset_interaction_mode(preset)
    prediction_token_usage = str(preset['prediction_token_usage'])
    variate_compression_mode = get_preset_variate_compression_mode(preset)
    num_latent_tokens = get_preset_num_latent_tokens(preset)
    latent_diversity_loss = get_preset_latent_diversity_loss(preset)
    latent_prediction_usage = get_preset_latent_prediction_usage(preset)
    slot_num_iterations = get_preset_slot_num_iterations(preset)
    slot_eps = get_preset_slot_eps(preset)
    slot_balance_weight = get_preset_slot_balance_weight(preset)
    perceiver_refinement_layers = get_preset_perceiver_refinement_layers(preset)

    if input_mode not in INPUT_MODES:
        raise ValueError(f'Unsupported input_mode in preset: {input_mode}')
    if head_type not in HEAD_TYPES:
        raise ValueError(f'Unsupported head_type in preset: {head_type}')
    if interaction_mode not in INTERACTION_MODES:
        raise ValueError(f'Unsupported interaction_mode in preset: {interaction_mode}')
    if prediction_token_usage not in PREDICTION_TOKEN_USAGES:
        raise ValueError(f'Unsupported prediction_token_usage in preset: {prediction_token_usage}')
    if input_mode == 'channel_patch_global_variate' and head_type != 'channel':
        raise ValueError(
            f'Invalid preset {build_preset_id(preset)}: channel_patch_global_variate only supports head_type=channel'
        )
    if input_mode == 'channel_patch_global_variate' and interaction_mode != 'full':
        raise ValueError(
            f'Invalid preset {build_preset_id(preset)}: channel_patch_global_variate only supports interaction_mode=full'
        )
    if head_type == 'global' and interaction_mode != 'full':
        raise ValueError(
            f'Invalid preset {build_preset_id(preset)}: global head only supports interaction_mode=full'
        )
    if head_type == 'global' and prediction_token_usage != 'all_tokens':
        raise ValueError(
            f'Invalid preset {build_preset_id(preset)}: global head only supports prediction_token_usage=all_tokens'
        )
    if variate_compression_mode not in VARIATE_COMPRESSION_MODES:
        raise ValueError(f'Unsupported variate_compression_mode in preset: {variate_compression_mode}')
    if latent_diversity_loss not in LATENT_DIVERSITY_LOSSES:
        raise ValueError(f'Unsupported latent_diversity_loss in preset: {latent_diversity_loss}')
    if latent_prediction_usage not in LATENT_PREDICTION_USAGES:
        raise ValueError(f'Unsupported latent_prediction_usage in preset: {latent_prediction_usage}')
    if num_latent_tokens <= 0:
        raise ValueError(f'num_latent_tokens must be positive in preset: {num_latent_tokens}')
    if slot_num_iterations <= 0:
        raise ValueError(f'slot_num_iterations must be positive in preset: {slot_num_iterations}')
    if slot_eps <= 0:
        raise ValueError(f'slot_eps must be positive in preset: {slot_eps}')
    if slot_balance_weight < 0:
        raise ValueError(f'slot_balance_weight must be non-negative in preset: {slot_balance_weight}')
    if perceiver_refinement_layers < 0:
        raise ValueError(
            f'perceiver_refinement_layers must be non-negative in preset: {perceiver_refinement_layers}'
        )
    if variate_compression_mode != 'none' and input_mode != 'channel_patch_global_variate':
        raise ValueError(
            f'Invalid preset {build_preset_id(preset)}: latent compression only supports input_mode=channel_patch_global_variate'
        )
    if variate_compression_mode != 'none' and head_type != 'channel':
        raise ValueError(
            f'Invalid preset {build_preset_id(preset)}: latent compression only supports head_type=channel'
        )
    if variate_compression_mode != 'none' and interaction_mode != 'full':
        raise ValueError(
            f'Invalid preset {build_preset_id(preset)}: latent compression only supports interaction_mode=full'
        )


def build_suite_name(presets: List[Dict[str, str]], pred_lens: List[int]) -> str:
    del presets, pred_lens
    return build_auto_suite_name()


def resolve_dataset(
    dataset_key: str,
    dataset_paths: Dict[str, str],
    dataset_configs: Dict[str, Dict[str, object]],
) -> Tuple[Path, Dict[str, object]]:
    if dataset_key not in dataset_configs:
        raise KeyError(f'Missing DATASET_CONFIGS entry for {dataset_key}')
    if dataset_key not in dataset_paths:
        raise KeyError(f'Missing DATASETS entry for {dataset_key}')
    dataset_path = (REPO_ROOT / dataset_paths[dataset_key]).resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f'Dataset file not found: {dataset_path}')
    return dataset_path, dict(dataset_configs[dataset_key])


def build_command(
    dataset_key: str,
    preset: Dict[str, object],
    pred_len: int,
    suite_name: str,
    seed: int,
    attention_storage_mode: str,
    dataset_paths: Dict[str, str],
    dataset_configs: Dict[str, Dict[str, object]],
) -> Tuple[List[str], Dict[str, object], str]:
    dataset_path, dataset_cfg = resolve_dataset(dataset_key, dataset_paths, dataset_configs)
    suite_dir = OUTPUT_ROOT / suite_name
    args = dict(COMMON_ARGS)
    args.update(dataset_cfg)
    attention_storage_mode = validate_attention_storage_mode(attention_storage_mode)
    experiment_label = build_experiment_label(preset)
    args.update(
        {
            'random_seed': seed,
            'is_training': 1,
            'pred_len': pred_len,
            'root_path': str(dataset_path.parent),
            'data_path': dataset_path.name,
            'model_id': f'{dataset_key}_{experiment_label}_pred_len{pred_len}_seed{seed}',
            'checkpoints': str(REPO_ROOT / 'checkpoints' / suite_name),
            'input_mode': get_preset_input_mode(preset),
            'var_token_head_type': get_preset_head_type(preset),
            'interaction_mode': get_preset_interaction_mode(preset),
            'prediction_token_usage': preset['prediction_token_usage'],
            'variate_compression_mode': get_preset_variate_compression_mode(preset),
            'num_latent_tokens': get_preset_num_latent_tokens(preset),
            'latent_diversity_loss': get_preset_latent_diversity_loss(preset),
            'latent_prediction_usage': get_preset_latent_prediction_usage(preset),
            'slot_num_iterations': get_preset_slot_num_iterations(preset),
            'slot_eps': get_preset_slot_eps(preset),
            'slot_balance_weight': get_preset_slot_balance_weight(preset),
            'perceiver_refinement_layers': get_preset_perceiver_refinement_layers(preset),
            'benchmark_dataset_name': dataset_key,
            'attention_run_name': f'seed{seed}',
        }
    )
    if attention_storage_mode == ATTENTION_STORAGE_MODE_BENCHMARK_REPORTS:
        args['attention_output_root'] = str(build_attention_root(suite_dir, preset, dataset_key, pred_len))

    setting_hint = build_setting_hint(dataset_key, preset, pred_len, seed)
    cmd = [str(PYTHON_BIN), '-u', 'run_longExp.py']
    for key, value in args.items():
        if isinstance(value, bool):
            if value:
                cmd.append(f'--{key}')
            continue
        cmd.extend([f'--{key}', str(value)])
    return cmd, args, setting_hint


def run_one_experiment(cmd: List[str], log_path: Path) -> str:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    captured_lines: List[str] = []
    with log_path.open('w', encoding='utf-8') as log_file:
        assert process.stdout is not None
        for line in process.stdout:
            log_file.write(line)
            log_file.flush()
            captured_lines.append(line)

    returncode = process.wait()
    output = ''.join(captured_lines)
    if returncode != 0:
        raise RuntimeError(f'Run failed with exit code {returncode}. See log: {log_path}')
    return output


def ensure_training_python() -> None:
    check = subprocess.run(
        [str(PYTHON_BIN), '-c', 'import torch'],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check.returncode != 0:
        raise RuntimeError(
            'Training python cannot import torch. Run this script inside the patchtst env or set PATCHTST_PYTHON.'
        )


def normalize_head_types(head_types: List[str]) -> List[str]:
    normalized: List[str] = []
    for head_type in head_types:
        if head_type not in HEAD_TYPES:
            raise ValueError(f'Unsupported head type: {head_type}')
        if head_type not in normalized:
            normalized.append(head_type)
    return normalized


def normalize_pred_lens(pred_lens: List[int]) -> List[int]:
    normalized: List[int] = []
    for pred_len in pred_lens:
        if pred_len <= 0:
            raise ValueError(f'pred_len must be positive: {pred_len}')
        if pred_len not in normalized:
            normalized.append(pred_len)
    return normalized


def list_available_presets(presets: List[Dict[str, object]]) -> List[Dict[str, object]]:
    available_presets: List[Dict[str, object]] = []
    seen_preset_ids = set()

    for preset in expand_experiment_presets(presets):
        validate_experiment_preset(preset)
        preset_id = build_preset_id(preset)
        if preset_id in seen_preset_ids:
            continue

        preset_with_id = dict(preset)
        preset_with_id['preset_id'] = preset_id
        available_presets.append(preset_with_id)
        seen_preset_ids.add(preset_id)

    return available_presets


def normalize_preset_filter_ids(
    preset_ids: List[str],
    available_preset_ids: List[str],
    arg_name: str,
) -> List[str]:
    normalized: List[str] = []
    available_set = set(available_preset_ids)

    for preset_id in preset_ids:
        if preset_id not in available_set:
            raise ValueError(
                f'Unknown preset id for {arg_name}: {preset_id}. Available preset ids: {available_preset_ids}'
            )
        if preset_id not in normalized:
            normalized.append(preset_id)

    return normalized


def select_experiment_presets(
    presets: List[Dict[str, object]],
    head_types: List[str],
    include_preset_ids: Optional[List[str]] = None,
    exclude_preset_ids: Optional[List[str]] = None,
) -> List[Dict[str, object]]:
    available_presets = list_available_presets(presets)
    available_preset_ids = [preset['preset_id'] for preset in available_presets]
    include_preset_ids = normalize_preset_filter_ids(include_preset_ids or [], available_preset_ids, '--preset-ids')
    exclude_preset_ids = normalize_preset_filter_ids(exclude_preset_ids or [], available_preset_ids, '--exclude-preset-ids')

    overlap = sorted(set(include_preset_ids).intersection(exclude_preset_ids))
    if overlap:
        raise ValueError(f'Preset ids cannot appear in both --preset-ids and --exclude-preset-ids: {overlap}')

    selected_presets: List[Dict[str, object]] = []
    for preset in available_presets:
        preset_id = preset['preset_id']
        if get_preset_head_type(preset) not in head_types:
            continue
        if include_preset_ids and preset_id not in include_preset_ids:
            continue
        if preset_id in exclude_preset_ids:
            continue
        selected_presets.append(preset)

    if not selected_presets:
        raise ValueError(
            'No experiment presets selected after filtering. Check EXPERIMENT_PRESETS, --head-types, and preset filters.'
        )
    return selected_presets


def merge_experiment_presets(
    existing_presets: List[Dict[str, object]],
    new_presets: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    merged_presets: List[Dict[str, object]] = []
    seen_preset_ids: Set[str] = set()

    for preset in [*existing_presets, *new_presets]:
        preset_id = str(preset.get('preset_id') or build_preset_id(preset))
        normalized_preset = dict(preset)
        normalized_preset['preset_id'] = preset_id
        if preset_id in seen_preset_ids:
            continue
        merged_presets.append(normalized_preset)
        seen_preset_ids.add(preset_id)

    return merged_presets


def resolve_append_experiment_presets(
    existing_presets: List[Dict[str, object]],
    current_presets: List[Dict[str, object]],
    append_preset_source: str,
) -> List[Dict[str, object]]:
    append_preset_source = normalize_append_preset_source(append_preset_source)
    if append_preset_source == APPEND_PRESET_SOURCE_CURRENT:
        return current_presets
    if append_preset_source == APPEND_PRESET_SOURCE_SUITE:
        return existing_presets
    return merge_experiment_presets(existing_presets, current_presets)


def merge_dataset_sources(
    existing_dataset_paths: Dict[str, str],
    existing_dataset_configs: Dict[str, Dict[str, object]],
    current_dataset_paths: Dict[str, str],
    current_dataset_configs: Dict[str, Dict[str, object]],
) -> Tuple[Dict[str, str], Dict[str, Dict[str, object]], List[str]]:
    merged_paths = dict(existing_dataset_paths)
    merged_paths.update(current_dataset_paths)

    merged_configs = {key: dict(value) for key, value in existing_dataset_configs.items()}
    for key, value in current_dataset_configs.items():
        merged_configs[key] = dict(value)

    merged_keys = list(dict.fromkeys([*existing_dataset_paths.keys(), *current_dataset_paths.keys()]))
    return merged_paths, merged_configs, merged_keys


def count_completed_target_runs(
    completed_run_keys: Set[Tuple[str, str, int, int]],
    experiment_presets: List[Dict[str, object]],
    dataset_keys: List[str],
    pred_lens: List[int],
    dataset_configs: Dict[str, Dict[str, object]],
) -> int:
    target_run_keys: Set[Tuple[str, str, int, int]] = set()
    for preset in experiment_presets:
        preset_id = str(preset['preset_id'])
        for dataset_key in dataset_keys:
            skip_reason = get_preset_skip_reason_for_dataset(preset, dataset_key, dataset_configs)
            if skip_reason is not None:
                continue
            for pred_len in pred_lens:
                for run_idx in range(RUNS_PER_DATASET):
                    seed = BASE_SEED + run_idx
                    target_run_keys.add((preset_id, dataset_key, pred_len, seed))
    return len(completed_run_keys.intersection(target_run_keys))


def get_preset_skip_reason_for_dataset(
    preset: Dict[str, object],
    dataset_key: str,
    dataset_configs: Dict[str, Dict[str, object]],
) -> Optional[str]:
    compression_mode = get_preset_variate_compression_mode(preset)
    if compression_mode == 'none':
        return None

    if dataset_key not in dataset_configs:
        return f'missing dataset config for {dataset_key}'

    num_variate_tokens = int(dataset_configs[dataset_key]['enc_in'])
    num_latent_tokens = get_preset_num_latent_tokens(preset)
    if num_latent_tokens > num_variate_tokens:
        return (
            f'num_latent_tokens={num_latent_tokens} exceeds '
            f'num_variate_tokens={num_variate_tokens}'
        )
    return None


def write_suite_config(
    path: Path,
    dataset_paths: Dict[str, str],
    dataset_configs: Dict[str, Dict[str, object]],
    experiment_presets: List[Dict[str, object]],
    pred_lens: List[int],
    suite_name: str,
    csv_schema_mode: str,
    attention_storage_mode: str,
) -> None:
    csv_schema_mode = validate_csv_schema_mode(csv_schema_mode)
    attention_storage_mode = validate_attention_storage_mode(attention_storage_mode)
    payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'suite_name': suite_name,
        'python': str(PYTHON_BIN),
        'runs_per_dataset': RUNS_PER_DATASET,
        'base_seed': BASE_SEED,
        'csv_schema_mode': csv_schema_mode,
        'attention_storage_mode': attention_storage_mode,
        'experiment_presets': experiment_presets,
        'pred_lens': pred_lens,
        'common_args': COMMON_ARGS,
        'attention_map_batches': ATTENTION_MAP_BATCHES,
        'attention_map_samples': ATTENTION_MAP_SAMPLES,
        'dataset_paths': dataset_paths,
        'dataset_configs': dataset_configs,
        'summary_tags': SUMMARY_TAGS,
    }
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def initialize_csv(path: Path, fieldnames: List[str]) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()


def append_csv_row(path: Path, fieldnames: List[str], row: Dict[str, object]) -> None:
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def rewrite_summary_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_suite_config(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open('r', newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def read_csv_fieldnames(path: Path) -> List[str]:
    if not path.exists():
        return []
    with path.open('r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or [])


def sync_csv_header(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    existing_fieldnames = read_csv_fieldnames(path)
    if existing_fieldnames == fieldnames:
        return
    rewrite_summary_csv(path, fieldnames, rows)


def resolve_resume_suite_dir(resume_suite: str) -> Path:
    candidate = Path(resume_suite)
    if candidate.is_absolute():
        return candidate

    output_relative = OUTPUT_ROOT / candidate
    if output_relative.exists():
        return output_relative

    repo_relative = (REPO_ROOT / candidate).resolve()
    return repo_relative


def build_completed_run_keys(per_run_rows: List[Dict[str, str]]) -> Set[Tuple[str, str, int, int]]:
    completed: Set[Tuple[str, str, int, int]] = set()
    for row in per_run_rows:
        try:
            completed.add(
                (
                    row['preset_id'],
                    row['dataset'],
                    int(row['pred_len']),
                    int(row['seed']),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return completed


def build_existing_metric_map(
    per_run_rows: List[Dict[str, str]]
) -> Dict[Tuple[str, str, int], Dict[int, Tuple[float, float]]]:
    existing_metrics: Dict[Tuple[str, str, int], Dict[int, Tuple[float, float]]] = {}
    for row in per_run_rows:
        try:
            key = (row['preset_id'], row['dataset'], int(row['pred_len']))
            seed = int(row['seed'])
            existing_metrics.setdefault(key, {})[seed] = (float(row['mse']), float(row['mae']))
        except (KeyError, TypeError, ValueError):
            continue
    return existing_metrics


def restore_summary_state(
    experiment_presets: List[Dict[str, object]],
    dataset_keys: List[str],
    pred_lens: List[int],
    existing_metrics: Dict[Tuple[str, str, int], Dict[int, Tuple[float, float]]],
    csv_schema_mode: str,
) -> Tuple[Dict[Tuple[str, str, object], Dict[str, object]], Dict[Tuple[str, str, int], Tuple[float, float]]]:
    csv_schema_mode = validate_csv_schema_mode(csv_schema_mode)
    summary_row_map: Dict[Tuple[str, str, object], Dict[str, object]] = {}
    summary_mean_map: Dict[Tuple[str, str, int], Tuple[float, float]] = {}

    for preset in experiment_presets:
        preset_id = preset['preset_id']
        for dataset_key in dataset_keys:
            for pred_len in pred_lens:
                metrics_by_seed = existing_metrics.get((preset_id, dataset_key, pred_len), {})
                if len(metrics_by_seed) != RUNS_PER_DATASET:
                    continue

                ordered_seeds = sorted(metrics_by_seed)
                mse_values = [metrics_by_seed[seed][0] for seed in ordered_seeds]
                mae_values = [metrics_by_seed[seed][1] for seed in ordered_seeds]
                dataset_mse_mean = statistics.fmean(mse_values)
                dataset_mae_mean = statistics.fmean(mae_values)
                summary_mean_map[(preset_id, dataset_key, pred_len)] = (dataset_mse_mean, dataset_mae_mean)

                dataset_row = {
                    'time': datetime.now().isoformat(timespec='seconds'),
                    'dataset': dataset_key,
                    'preset_id': preset_id,
                    **build_common_csv_fields(preset, csv_schema_mode),
                    'pred_len': pred_len,
                    'MSE': format_mean_std(mse_values),
                    'MAE': format_mean_std(mae_values),
                }
                dataset_row.update(SUMMARY_TAGS)
                summary_row_map[(preset_id, dataset_key, pred_len)] = dataset_row

            completed_pred_lens = [
                candidate_pred_len
                for candidate_pred_len in pred_lens
                if (preset_id, dataset_key, candidate_pred_len) in summary_mean_map
            ]
            if len(completed_pred_lens) != len(pred_lens):
                continue

            dataset_avg_mses = [summary_mean_map[(preset_id, dataset_key, candidate_pred_len)][0] for candidate_pred_len in pred_lens]
            dataset_avg_maes = [summary_mean_map[(preset_id, dataset_key, candidate_pred_len)][1] for candidate_pred_len in pred_lens]
            avg_row = {
                'time': datetime.now().isoformat(timespec='seconds'),
                'dataset': dataset_key,
                'preset_id': preset_id,
                **build_common_csv_fields(preset, csv_schema_mode),
                'pred_len': 'avg',
                'MSE': format_mean(dataset_avg_mses),
                'MAE': format_mean(dataset_avg_maes),
            }
            avg_row.update(SUMMARY_TAGS)
            summary_row_map[(preset_id, dataset_key, 'avg')] = avg_row

    return summary_row_map, summary_mean_map


def normalize_summary_pred_len(value: object) -> object:
    if value == 'avg':
        return 'avg'
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def build_summary_row_key(row: Dict[str, object]) -> Tuple[object, object, object]:
    return (
        row.get('preset_id'),
        row.get('dataset'),
        normalize_summary_pred_len(row.get('pred_len')),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Run repeated PatchTST_VarToken benchmarks and summarize MSE/MAE.')
    parser.add_argument('--dry-run', action='store_true', help='Print the commands and output locations without launching training.')
    parser.add_argument(
        '--head-types',
        nargs='+',
        default=HEAD_TYPES,
        choices=HEAD_TYPES,
        help='One or more PatchTST_VarToken head types to run. Default: channel global',
    )
    parser.add_argument(
        '--pred-lens',
        nargs='+',
        type=int,
        default=PRED_LENS,
        help='One or more prediction lengths to run. Default: 96 192 336 720',
    )
    parser.add_argument(
        '--preset-ids',
        nargs='+',
        default=[],
        help='Optional preset ids to include. Use --list-presets to inspect valid preset ids.',
    )
    parser.add_argument(
        '--exclude-preset-ids',
        nargs='+',
        default=[],
        help='Optional preset ids to exclude after inclusion filtering.',
    )
    parser.add_argument(
        '--list-presets',
        action='store_true',
        help='Print the available experiment preset ids and exit.',
    )
    parser.add_argument(
        '--resume-suite',
        type=str,
        default=None,
        help='Resume an existing benchmark suite directory by skipping runs already recorded in per_run_metrics.csv.',
    )
    parser.add_argument(
        '--suite-name',
        type=str,
        default='',
        help='Optional simple suite name. If it already exists, --suite-exists-action controls whether to append or create a new name.',
    )
    parser.add_argument(
        '--suite-exists-action',
        type=str,
        default=BENCHMARK_SUITE_EXISTS_ACTION,
        choices=[SUITE_EXISTS_ACTION_APPEND, SUITE_EXISTS_ACTION_NEW],
        help='Behavior when the requested suite name already exists. Default follows BENCHMARK_SUITE_EXISTS_ACTION.',
    )
    parser.add_argument(
        '--append-preset-source',
        type=str,
        default=BENCHMARK_APPEND_PRESET_SOURCE,
        choices=[
            APPEND_PRESET_SOURCE_CURRENT,
            APPEND_PRESET_SOURCE_SUITE,
            APPEND_PRESET_SOURCE_MERGE,
        ],
        help=(
            'Preset source for --resume-suite or suite append. '
            'current uses the current EXPERIMENT_PRESETS while still skipping completed CSV rows; '
            'suite reuses suite_config presets; merge keeps old presets and adds current ones.'
        ),
    )
    args = parser.parse_args()

    expanded_presets = expand_experiment_presets(EXPERIMENT_PRESETS)
    available_presets = list_available_presets(expanded_presets)
    if args.list_presets:
        print('Available preset ids:')
        for preset in available_presets:
            print(
                f"  {preset['preset_id']}: input={get_preset_input_mode(preset)} head={get_preset_head_type(preset)} interaction={get_preset_interaction_mode(preset)} "
                f"tokens={preset['prediction_token_usage']} compression={get_preset_variate_compression_mode(preset)} "
                f"k={get_preset_num_latent_tokens(preset)} latent_loss={get_preset_latent_diversity_loss(preset)} "
                f"latent_pred={get_preset_latent_prediction_usage(preset)} "
                f"slot_iter={get_preset_slot_num_iterations(preset)} "
                f"slot_eps={get_preset_slot_eps(preset):g} "
                f"slot_bal={get_preset_slot_balance_weight(preset):g} "
                f"perceiver_ref={get_preset_perceiver_refinement_layers(preset)}"
            )
        return

    current_dataset_paths = dict(DATASETS)
    current_dataset_configs = build_current_dataset_configs(current_dataset_paths)
    active_dataset_keys = list(current_dataset_paths.keys())
    suite_dataset_keys = list(active_dataset_keys)
    suite_dataset_paths = dict(current_dataset_paths)
    suite_dataset_configs = dict(current_dataset_configs)
    head_types = normalize_head_types(args.head_types)
    pred_lens = normalize_pred_lens(args.pred_lens)
    experiment_presets = select_experiment_presets(
        expanded_presets,
        head_types,
        include_preset_ids=args.preset_ids,
        exclude_preset_ids=args.exclude_preset_ids,
    )

    resume_mode = args.resume_suite is not None
    requested_suite_name = sanitize_suite_name(args.suite_name or BENCHMARK_SUITE_NAME)
    suite_exists_action = normalize_suite_exists_action(args.suite_exists_action)
    append_preset_source = normalize_append_preset_source(args.append_preset_source)
    named_append_mode = False
    if resume_mode:
        suite_dir = resolve_resume_suite_dir(args.resume_suite)
        suite_config_path = suite_dir / 'suite_config.json'
        if not suite_config_path.exists():
            raise FileNotFoundError(f'Could not find suite_config.json in {suite_dir}')
        suite_config = load_suite_config(suite_config_path)
        suite_name = str(suite_config.get('suite_name', suite_dir.name))
        summary_csv = OUTPUT_ROOT / f'{suite_name}.csv'
        existing_suite_dataset_paths = dict(suite_config['dataset_paths'])
        existing_suite_dataset_configs = {
            key: dict(value) for key, value in dict(suite_config['dataset_configs']).items()
        }
        suite_dataset_paths, suite_dataset_configs, suite_dataset_keys = merge_dataset_sources(
            existing_suite_dataset_paths,
            existing_suite_dataset_configs,
            current_dataset_paths,
            current_dataset_configs,
        )
        pred_lens = [int(pred_len) for pred_len in suite_config['pred_lens']]
        existing_suite_presets = list(suite_config['experiment_presets'])
        experiment_presets = resolve_append_experiment_presets(
            existing_suite_presets,
            experiment_presets,
            append_preset_source,
        )
        csv_schema_mode = validate_csv_schema_mode(
            str(suite_config.get('csv_schema_mode', CSV_SCHEMA_MODE_LEGACY))
        )
        attention_storage_mode = validate_attention_storage_mode(
            str(suite_config.get('attention_storage_mode', ATTENTION_STORAGE_MODE_BENCHMARK_REPORTS))
        )
    else:
        if requested_suite_name:
            requested_suite_dir = OUTPUT_ROOT / requested_suite_name
            requested_suite_config = requested_suite_dir / 'suite_config.json'
            if requested_suite_dir.exists() and requested_suite_config.exists():
                if suite_exists_action == SUITE_EXISTS_ACTION_APPEND:
                    suite_dir = requested_suite_dir
                    suite_name = requested_suite_name
                    named_append_mode = True
                    suite_config = load_suite_config(requested_suite_config)
                    summary_csv = OUTPUT_ROOT / f'{suite_name}.csv'
                    existing_suite_dataset_paths = dict(suite_config['dataset_paths'])
                    existing_suite_dataset_configs = {
                        key: dict(value) for key, value in dict(suite_config['dataset_configs']).items()
                    }
                    suite_dataset_paths, suite_dataset_configs, suite_dataset_keys = merge_dataset_sources(
                        existing_suite_dataset_paths,
                        existing_suite_dataset_configs,
                        current_dataset_paths,
                        current_dataset_configs,
                    )
                    pred_lens = [int(pred_len) for pred_len in suite_config['pred_lens']]
                    existing_suite_presets = list(suite_config['experiment_presets'])
                    experiment_presets = resolve_append_experiment_presets(
                        existing_suite_presets,
                        experiment_presets,
                        append_preset_source,
                    )
                    csv_schema_mode = validate_csv_schema_mode(
                        str(suite_config.get('csv_schema_mode', CSV_SCHEMA_MODE_LEGACY))
                    )
                    attention_storage_mode = validate_attention_storage_mode(
                        str(suite_config.get('attention_storage_mode', ATTENTION_STORAGE_MODE_BENCHMARK_REPORTS))
                    )
                else:
                    suite_name = f'{requested_suite_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
                    summary_csv = OUTPUT_ROOT / f'{suite_name}.csv'
                    suite_dir = OUTPUT_ROOT / suite_name
                    csv_schema_mode = DEFAULT_NEW_SUITE_CSV_SCHEMA_MODE
                    attention_storage_mode = DEFAULT_NEW_SUITE_ATTENTION_STORAGE_MODE
            else:
                suite_name = requested_suite_name
                summary_csv = OUTPUT_ROOT / f'{suite_name}.csv'
                suite_dir = OUTPUT_ROOT / suite_name
                csv_schema_mode = DEFAULT_NEW_SUITE_CSV_SCHEMA_MODE
                attention_storage_mode = DEFAULT_NEW_SUITE_ATTENTION_STORAGE_MODE
        else:
            suite_name = build_suite_name(experiment_presets, pred_lens)
            summary_csv = OUTPUT_ROOT / f'{suite_name}.csv'
            suite_dir = OUTPUT_ROOT / suite_name
            csv_schema_mode = DEFAULT_NEW_SUITE_CSV_SCHEMA_MODE
            attention_storage_mode = DEFAULT_NEW_SUITE_ATTENTION_STORAGE_MODE

    print(f'Summary CSV: {summary_csv}')
    print(f'Artifact root: {suite_dir}')
    print(f'Preset ids: {[preset["preset_id"] for preset in experiment_presets]}')
    print(f'Prediction lengths: {pred_lens}')
    print(f'Active datasets: {active_dataset_keys}')
    print(f'Suite datasets: {suite_dataset_keys}')
    print(f'CSV schema mode: {csv_schema_mode}')
    print(f'Attention storage mode: {attention_storage_mode}')
    if resume_mode or named_append_mode:
        print(f'Append preset source: {append_preset_source}')
    if resume_mode:
        print(f'Resume mode: {suite_dir}')
    elif requested_suite_name:
        print(f'Requested suite name: {requested_suite_name}')
        print(f'Suite exists action: {suite_exists_action}')
        if named_append_mode:
            print(f'Append mode: {suite_dir}')

    if args.dry_run:
        for preset in experiment_presets:
            for pred_len in pred_lens:
                for dataset_key in active_dataset_keys:
                    skip_reason = get_preset_skip_reason_for_dataset(preset, dataset_key, suite_dataset_configs)
                    if skip_reason is not None:
                        print(
                            f"[skip] preset={preset['preset_id']} dataset={dataset_key} pred_len={pred_len} "
                            f"reason={skip_reason}"
                        )
                        continue
                    for run_idx in range(RUNS_PER_DATASET):
                        seed = BASE_SEED + run_idx
                        cmd, _, _ = build_command(
                            dataset_key,
                            preset,
                            pred_len,
                            suite_name,
                            seed,
                            attention_storage_mode,
                            suite_dataset_paths,
                            suite_dataset_configs,
                        )
                        print(' '.join(cmd))
        return

    reuse_existing_suite = resume_mode or named_append_mode
    OUTPUT_ROOT.mkdir(exist_ok=True)
    suite_dir.mkdir(exist_ok=True)
    if not resume_mode:
        write_suite_config(
            suite_dir / 'suite_config.json',
            suite_dataset_paths,
            suite_dataset_configs,
            experiment_presets,
            pred_lens,
            suite_name,
            csv_schema_mode,
            attention_storage_mode,
        )

    ensure_training_python()

    summary_fieldnames = build_summary_fieldnames(csv_schema_mode)
    per_run_fieldnames = build_per_run_fieldnames(csv_schema_mode)
    per_run_csv = suite_dir / 'per_run_metrics.csv'
    existing_summary_rows: List[Dict[str, str]] = []
    if reuse_existing_suite:
        existing_summary_rows = read_csv_rows(summary_csv)
        existing_per_run_rows = read_csv_rows(per_run_csv)
        if not summary_csv.exists():
            initialize_csv(summary_csv, summary_fieldnames)
        else:
            sync_csv_header(summary_csv, summary_fieldnames, existing_summary_rows)
            existing_summary_rows = read_csv_rows(summary_csv)
        if not per_run_csv.exists():
            initialize_csv(per_run_csv, per_run_fieldnames)
        else:
            sync_csv_header(per_run_csv, per_run_fieldnames, existing_per_run_rows)
            existing_per_run_rows = read_csv_rows(per_run_csv)
    else:
        initialize_csv(summary_csv, summary_fieldnames)
        initialize_csv(per_run_csv, per_run_fieldnames)
        existing_per_run_rows = []

    completed_run_keys = build_completed_run_keys(existing_per_run_rows)
    existing_metric_map = build_existing_metric_map(existing_per_run_rows)
    summary_row_map, summary_mean_map = restore_summary_state(
        experiment_presets,
        suite_dataset_keys,
        pred_lens,
        existing_metric_map,
        csv_schema_mode,
    )

    target_summary_keys = set()
    for preset in experiment_presets:
        preset_id = preset['preset_id']
        for dataset_key in suite_dataset_keys:
            for pred_len in pred_lens:
                target_summary_keys.add((preset_id, dataset_key, pred_len))
            target_summary_keys.add((preset_id, dataset_key, 'avg'))

    historical_summary_rows: List[Dict[str, object]] = []
    if reuse_existing_suite and append_preset_source == APPEND_PRESET_SOURCE_CURRENT:
        historical_summary_rows = [
            row
            for row in existing_summary_rows
            if build_summary_row_key(row) not in target_summary_keys
        ]

    def rebuild_summary_rows() -> List[Dict[str, object]]:
        ordered_rows: List[Dict[str, object]] = list(historical_summary_rows)
        for preset in experiment_presets:
            preset_id = preset['preset_id']
            for dataset_key in suite_dataset_keys:
                for pred_len in pred_lens:
                    row = summary_row_map.get((preset_id, dataset_key, pred_len))
                    if row is not None:
                        ordered_rows.append(row)
                avg_row = summary_row_map.get((preset_id, dataset_key, 'avg'))
                if avg_row is not None:
                    ordered_rows.append(avg_row)
        return ordered_rows

    total_runs = 0
    for preset in experiment_presets:
        for dataset_key in active_dataset_keys:
            if get_preset_skip_reason_for_dataset(preset, dataset_key, suite_dataset_configs) is not None:
                continue
            total_runs += len(pred_lens) * RUNS_PER_DATASET

    completed_runs = count_completed_target_runs(
        completed_run_keys,
        experiment_presets,
        active_dataset_keys,
        pred_lens,
        suite_dataset_configs,
    )
    if summary_row_map:
        rewrite_summary_csv(summary_csv, summary_fieldnames, rebuild_summary_rows())

    for preset in experiment_presets:
        preset_id = preset['preset_id']
        for pred_len in pred_lens:
            for dataset_key in active_dataset_keys:
                skip_reason = get_preset_skip_reason_for_dataset(preset, dataset_key, suite_dataset_configs)
                if skip_reason is not None:
                    print(
                        f"[skip] preset={preset_id} dataset={dataset_key} pred_len={pred_len} "
                        f"reason={skip_reason}"
                    )
                    continue
                existing_metrics_by_seed = existing_metric_map.get((preset_id, dataset_key, pred_len), {})
                ordered_existing_seeds = sorted(existing_metrics_by_seed)
                mse_values: List[float] = [existing_metrics_by_seed[seed][0] for seed in ordered_existing_seeds]
                mae_values: List[float] = [existing_metrics_by_seed[seed][1] for seed in ordered_existing_seeds]

                for run_idx in range(RUNS_PER_DATASET):
                    seed = BASE_SEED + run_idx
                    run_key = (preset_id, dataset_key, pred_len, seed)
                    if run_key in completed_run_keys:
                        continue
                    cmd, _, setting_hint = build_command(
                        dataset_key,
                        preset,
                        pred_len,
                        suite_name,
                        seed,
                        attention_storage_mode,
                        suite_dataset_paths,
                        suite_dataset_configs,
                    )
                    log_path = build_log_path(suite_dir, preset, dataset_key, pred_len, seed)
                    run_number = completed_runs + 1
                    relative_log_path = log_path.relative_to(suite_dir)

                    print(
                        f'[run {run_number}/{total_runs}] start preset={preset_id} dataset={dataset_key} '
                        f'pred_len={pred_len} seed={seed} log={relative_log_path}'
                    )
                    output = run_one_experiment(cmd, log_path)
                    mse, mae = parse_metrics(output)
                    completed_runs += 1
                    remaining_runs = total_runs - completed_runs

                    print(
                        f'[run {completed_runs}/{total_runs}] done preset={preset_id} dataset={dataset_key} '
                        f'pred_len={pred_len} seed={seed} mse={mse:.6f} mae={mae:.6f} remaining={remaining_runs}'
                    )

                    mse_values.append(mse)
                    mae_values.append(mae)
                    run_row = {
                        'time': datetime.now().isoformat(timespec='seconds'),
                        'dataset': dataset_key,
                        'preset_id': preset_id,
                        **build_common_csv_fields(preset, csv_schema_mode),
                        'pred_len': pred_len,
                        'seed': seed,
                        'setting_hint': setting_hint,
                        'log_file': str(relative_log_path),
                        'mse': f'{mse:.6f}',
                        'mae': f'{mae:.6f}',
                    }
                    append_csv_row(per_run_csv, per_run_fieldnames, run_row)
                    completed_run_keys.add(run_key)
                    existing_metric_map.setdefault((preset_id, dataset_key, pred_len), {})[seed] = (mse, mae)

                if len(mse_values) != RUNS_PER_DATASET or len(mae_values) != RUNS_PER_DATASET:
                    continue

                dataset_mse_mean = statistics.fmean(mse_values)
                dataset_mae_mean = statistics.fmean(mae_values)
                summary_mean_map[(preset_id, dataset_key, pred_len)] = (dataset_mse_mean, dataset_mae_mean)

                dataset_row = {
                    'time': datetime.now().isoformat(timespec='seconds'),
                    'dataset': dataset_key,
                    'preset_id': preset_id,
                    **build_common_csv_fields(preset, csv_schema_mode),
                    'pred_len': pred_len,
                    'MSE': format_mean_std(mse_values),
                    'MAE': format_mean_std(mae_values),
                }
                dataset_row.update(SUMMARY_TAGS)
                summary_row_map[(preset_id, dataset_key, pred_len)] = dataset_row

                completed_pred_lens = [
                    candidate_pred_len
                    for candidate_pred_len in pred_lens
                    if (preset_id, dataset_key, candidate_pred_len) in summary_mean_map
                ]
                avg_row = None
                if len(completed_pred_lens) == len(pred_lens):
                    dataset_avg_mses = [summary_mean_map[(preset_id, dataset_key, candidate_pred_len)][0] for candidate_pred_len in pred_lens]
                    dataset_avg_maes = [summary_mean_map[(preset_id, dataset_key, candidate_pred_len)][1] for candidate_pred_len in pred_lens]
                    avg_row = {
                        'time': datetime.now().isoformat(timespec='seconds'),
                        'dataset': dataset_key,
                        'preset_id': preset_id,
                        **build_common_csv_fields(preset, csv_schema_mode),
                        'pred_len': 'avg',
                        'MSE': format_mean(dataset_avg_mses),
                        'MAE': format_mean(dataset_avg_maes),
                    }
                    avg_row.update(SUMMARY_TAGS)
                    summary_row_map[(preset_id, dataset_key, 'avg')] = avg_row

                summary_rows = rebuild_summary_rows()
                rewrite_summary_csv(summary_csv, summary_fieldnames, summary_rows)

                print(
                    f'[summary] preset={preset_id} dataset={dataset_key} pred_len={pred_len} '
                    f'MSE={dataset_row["MSE"]} MAE={dataset_row["MAE"]}'
                )
                if avg_row is not None:
                    print(
                        f'[summary] preset={preset_id} dataset={dataset_key} pred_len=avg '
                        f'MSE={avg_row["MSE"]} MAE={avg_row["MAE"]}'
                    )

    print('\nSummary written to:', summary_csv)
    print('Per-run metrics written to:', per_run_csv)


if __name__ == '__main__':
    main()
