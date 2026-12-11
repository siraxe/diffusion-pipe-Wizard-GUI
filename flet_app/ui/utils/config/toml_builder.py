"""
TOML configuration builder for generating TOML from UI controls.

Handles extracting values from Flet controls and building TOML output.
"""

import os
import re
from typing import Any, Dict, List, Optional
from pathlib import Path
import flet as ft

from .constants import ALWAYS_INCLUDE_FIELDS, FIELD_TO_TOML_MAPPINGS
from .toml_formatting import quote, to_bool, toml_bool, normalize_slashes, is_absolute_path, expand_model_path

# Import for musubi optimizer type conversion
try:
    from .config.musubi.optimizer import get_musubi_optimizer_type_for_toml
except ImportError:
    # Fallback if musubi module not available
    def get_musubi_optimizer_type_for_toml(ui_value: str) -> str:
        return str(ui_value).strip().lower()


# =============================================================================
# Config Extraction
# =============================================================================

def _control_visible(control: Any) -> bool:
    """Return whether a control is visible.

    Flet (1.x) stores ``visible`` as given at construction, and
    ``create_textfield()`` historically passed ``visible=None`` for fields that
    should be shown. None must be treated as visible; only an explicit False
    hides a control.
    """
    return getattr(control, 'visible', True) is not False


def extract_config_from_controls(control: Any) -> Dict:
    """Recursively extract values from Flet controls into a dictionary."""
    result = {}

    def _extract(child):
        if hasattr(child, 'controls') and child.controls:
            for sub_child in child.controls:
                _extract(sub_child)
        elif hasattr(child, 'content') and child.content:
            _extract(child.content)
        elif isinstance(child, ft.TextField):
            # `data` lets a field have a friendly display label while still
            # writing to the TOML key expected by the trainer. It defaults to
            # the label in create_textfield(), so existing fields are unchanged.
            key = getattr(child, 'data', None) or getattr(child, 'label', None)
            if key in ALWAYS_INCLUDE_FIELDS:
                result[key] = child.value
            elif _control_visible(child):
                result[key] = child.value
        elif isinstance(child, ft.Dropdown):
            label = getattr(child, 'label', None)
            result_key = FIELD_TO_TOML_MAPPINGS.get(label, label)
            current_visible = _control_visible(child)
            # Extract the key from the dropdown Option object or use the string value directly
            # (dropdown.value can be an Option object when set from UI, or a string when loaded from TOML)
            if child.value is None:
                dropdown_value = None
            elif hasattr(child.value, 'key'):
                dropdown_value = child.value.key  # Option object (fresh UI state)
            else:
                dropdown_value = child.value  # Already a string (loaded from TOML)
            if label in ALWAYS_INCLUDE_FIELDS:
                result[result_key] = dropdown_value
            elif current_visible:
                result[result_key] = dropdown_value
        elif isinstance(child, ft.Checkbox):
            if _control_visible(child):
                key = getattr(child, 'data', None) or child.label
                if child.label in ['8_bit_te']:
                    key = child.label
                result[key] = child.value

    if control:
        _extract(control)
    return result


# =============================================================================
# Section Builders
# =============================================================================

def build_training_section(lines: List[str], cfg: Dict, _get: callable) -> None:
    """Write training settings to lines list."""
    lines.append("# training settings")
    for key in ['epochs', 'micro_batch_size_per_gpu', 'pipeline_stages',
                'gradient_accumulation_steps', 'gradient_clipping', 'warmup_steps']:
        val = _get(key, None)
        if val is not None:
            lines.append(f"{key} = {val}")

    # Caption dropout (top-level diffusion-pipe key; musubi ignores it)
    unc = _get('uncond_fraction', None)
    try:
        unc_val = float(str(unc).strip()) if unc is not None and str(unc).strip() != '' else 0.0
    except (TypeError, ValueError):
        unc_val = 0.0
    trainer = str(cfg.get('Trainer', '')).lower() if cfg.get('Trainer') else ''
    if trainer != 'musubi':
        if unc_val > 0:
            lines.append(f"uncond_fraction = {unc_val}")
        else:
            lines.append("#uncond_fraction = 0.1")

    lr_sched = _get('lr_scheduler', 'constant')
    if lr_sched is not None and str(lr_sched).strip() != '':
        lines.append(f"lr_scheduler = {quote(lr_sched)}")

    act_ckpt = _get('activation_checkpointing', 'unsloth')
    act_ckpt_str = str(act_ckpt).lower() if act_ckpt is not None else ''
    if act_ckpt_str in ['off', 'false'] or act_ckpt is False:
        lines.append("activation_checkpointing = false")
    elif act_ckpt_str in ['on', 'true'] or act_ckpt is True:
        lines.append("activation_checkpointing = true")
    else:
        lines.append(f"activation_checkpointing = {quote(act_ckpt)}")


def build_eval_section(lines: List[str], cfg: Dict, _get: callable) -> None:
    """Write eval settings to lines list."""
    lines.append("# eval settings")
    lines.append(f"eval_every_n_epochs = {_get('eval_every_n_epochs', 1)}")
    lines.append(f"eval_before_first_step = {toml_bool(_get('eval_before_first_step', True))}")
    lines.append(f"eval_micro_batch_size_per_gpu = {_get('eval_micro_batch_size_per_gpu', 1)}")
    lines.append(f"eval_gradient_accumulation_steps = {_get('eval_gradient_accumulation_steps', 1)}")


def build_misc_section(lines: List[str], cfg: Dict, _get: callable) -> None:
    """Write misc settings to lines list."""
    lines.append("# misc settings")
    defaults = [
        ('save_every_n_epochs', 5),
        ('checkpoint_every_n_minutes', 10),
        ('partition_method', 'parameters'),
        ('save_dtype', 'bfloat16'),
        ('caching_batch_size', 1),
        ('steps_per_print', 1),
        ('video_clip_mode', 'single_beginning'),
    ]
    for key, dval in defaults:
        val = _get(key, dval)
        if isinstance(dval, str):
            lines.append(f"{key} = {quote(val)}")
        else:
            lines.append(f"{key} = {val}")

    # 8-bit text encoder
    te_8bit = _get('8_bit_te', False)
    if te_8bit is not None:
        lines.append(f"8_bit_te = {toml_bool(te_8bit)}")


def build_model_section(lines: List[str], cfg: Dict, _get: callable) -> None:
    """Write [model] section to lines list."""
    from flet_app.ui.utils.model_settings import append_model_specific_lines

    lines.append("[model]")
    model_source = _get('Model Type', '')
    lines.append(f"type = {quote(model_source)}")

    trainer = _get('Trainer', 'diffusion-pipe')
    if trainer:
        lines.append(f"trainer = {quote(trainer)}")

    # Add name field from output_dir (used by mmh3_run.py / ltx2_run.py for checkpoint naming)
    config_name = cfg.get('config_name') or _get('config_name')
    if config_name:
        lines.append(f"name = {quote(config_name)}")

    mt_lower = model_source.strip().lower()

    # SDXL: checkpoint_path
    if mt_lower == 'sdxl':
        ckpt = _get('checkpoint_path', None)
        if ckpt is not None and str(ckpt).strip() != '':
            lines.append(f"checkpoint_path = {quote(ckpt)}")

    # Base model paths (skip for SDXL and LTX)
    skip_path_models = ('sdxl', 'ltx-video', 'ltx', 'ltx-video-2', 'minimaxh3', 'minimax_h3', 'minimax_h3_image', 'ideogram4')
    if mt_lower not in skip_path_models:
        diff_path = _get('diffusers_path', None)
        if diff_path and str(diff_path).strip():
            lines.append(f"diffusers_path  = {quote(expand_model_path(diff_path))}")
        transf_path = _get('transformer_path', None)
        if transf_path and str(transf_path).strip():
            lines.append(f"transformer_path   = {quote(expand_model_path(transf_path))}")
        if mt_lower == '_wan22':
            ckpt_path = _get('ckpt_path', None)
            if ckpt_path and str(ckpt_path).strip():
                lines.append(f"ckpt_path = {quote(ckpt_path)}")

    lines.append("")
    lines.append(f"dtype = {quote(_get('dtype', 'bfloat16'))}")

    # transformer_dtype (flux2/klein/flux3/fibo2/krea2/minimax_h3/qwen_image_2_1/moss_image/ideogram4 use diffusion_model_dtype instead)
    t_dtype = str(_get('transformer_dtype', 'float8'))
    _diffusion_dtype_models = ('flux2', 'flux2_klein_4b', 'flux2_klein_9b', 'flux3_klein', 'flux3', 'fibo2', 'krea2', 'minimax_h3', 'minimax_h3_image', 'qwen_image_2_1', 'moss_image', 'ideogram4')
    dtype_field = 'diffusion_model_dtype' if mt_lower in _diffusion_dtype_models else 'transformer_dtype'
    if t_dtype.strip().lower() == 'none':
        lines.append(f"#{dtype_field} = 'float8'")
    else:
        lines.append(f"{dtype_field} = {quote(t_dtype)}")

    # timestep_sample_method
    is_musubi_model = mt_lower in ('_wan22', 'ltx-video-2', 'ltx2', 'minimaxh3') and trainer == 'musubi'
    if is_musubi_model:
        _tsm = _get('timestep_sm_m', None)
        if not _tsm or not str(_tsm).strip():
            _tsm = _get('timestep_sample_method', None)
            if _tsm == 'logit_normal':
                _tsm = 'shifted_logit_normal'
        if not _tsm or not str(_tsm).strip():
            _tsm = _get('timestep_sm', 'shifted_logit_normal')
    else:
        _tsm = _get('timestep_sample_method', None)
        if _tsm == 'shifted_logit_normal':
            _tsm = 'logit_normal'
        if not _tsm or not str(_tsm).strip():
            _tsm = _get('timestep_sm', 'logit_normal')

    if str(_tsm).strip().lower() == 'none':
        default = 'shifted_logit_normal' if is_musubi_model else 'logit_normal'
        lines.append(f"#timestep_sample_method = '{default}'")
    else:
        lines.append(f"timestep_sample_method = {quote(_tsm)}")

    # Musubi model section extras
    try:
        from flet_app.ui.utils.config_utils_musubi import append_musubi_model_section
        model_dict = {'type': model_source}
        append_musubi_model_section(lines, model_dict, _get)
    except ImportError:
        pass

    append_model_specific_lines(lines, _get, model_source)


def build_optimizer_section(lines: List[str], cfg: Dict, _get: callable) -> None:
    """Write [optimizer] or [optimization] section to lines list."""
    lines.append("")

    model_type = str(cfg.get('Model Type', '')).lower() if cfg.get('Model Type') else ''
    trainer = str(cfg.get('Trainer', '')).lower() if cfg.get('Trainer') else ''
    is_musubi = trainer == 'musubi'

    if is_musubi:
        lines.append("[optimization]")
        lines.append(f"learning_rate = {_get('learning_rate', _get('lr', 0.0001))}")
        lines.append(f"max_steps = {_get('max_steps', 2000)}")
        lines.append(f"batch_size = {_get('batch_size', 1)}")
        lines.append(f"gradient_accumulation_steps = {_get('grad_accum_steps', _get('gradient_accumulation_steps', 1))}")
        lines.append(f"max_grad_norm = {_get('max_grad_norm', 1.0)}")
        lines.append(f"loraplus_ratio = {_get('loraplus_ratio', 0.0)}")
        lines.append(f"blocks_to_swap = {_get('blocks_to_swap', 0)}")
        caption_dropout_val = _get('caption_dropout_rate', _get('caption_dropout', 0.0))
        if caption_dropout_val and float(caption_dropout_val) > 0:
            lines.append(f"caption_dropout_rate = {caption_dropout_val}")
        gc_val = _get('enable_gradient_checkpointing', _get('activation_checkpointing', 'false'))
        if isinstance(gc_val, bool):
            gc_bool = gc_val
        else:
            gc_str = str(gc_val).lower()
            gc_bool = gc_str in ['on', 'true', 'unsloth', '1', 'yes']
        lines.append(f"enable_gradient_checkpointing = {toml_bool(gc_bool)}")
    else:
        lines.append("[optimizer]")

    # Use optimizer_type_m only for musubi trainer, otherwise use optimizer_type
    if is_musubi:
        opt_type = _get('optimizer_type_m', 'AdamW')
    else:
        opt_type = _get('optimizer_type', 'adamw_optimi')
    opt_type_lower = str(opt_type).lower()

    if is_musubi:
        # Convert UI value (e.g., "Automagic") to TOML format (e.g., "automagic")
        opt_type_toml = get_musubi_optimizer_type_for_toml(opt_type)
        lines.append(f"optimizer_type = {quote(opt_type_toml)}")
    else:
        lines.append(f"type = {quote(opt_type)}")

    if is_musubi:
        lines.append(f"scheduler_type = {quote(_get('scheduler_type', 'constant'))}")

    is_automagic3 = opt_type_lower in ('automagic3', 'automagic_3', 'automagicv3')
    is_automagic = ('automagic' in opt_type_lower) and not is_automagic3
    is_prodigy = 'prodigy' in opt_type_lower

    # Non-musubi, non-automagic: write standard fields
    if not is_musubi and not is_automagic and not is_automagic3:
        lines.append(f"lr = {_get('lr', 2e-5)}")
        lines.append(f"betas = {_get('betas', '[0.9, 0.99]')}")
        lines.append(f"weight_decay = {_get('weight_decay', 0.01)}")
        lines.append(f"eps = {_get('eps', 1e-8)}")

    # Prodigy fields
    if is_prodigy:
        beta3_val = _get('beta3', None)
        if beta3_val is not None and str(beta3_val).strip() not in ('', 'None'):
            lines.append(f"beta3 = {beta3_val}")
        lines.append(f"d0 = {_get('d0', 1e-6)}")
        lines.append(f"d_coef = {_get('d_coef', 1.0)}")
        schedulefree_c_val = _get('schedulefree_c', 0.0)
        if schedulefree_c_val and float(schedulefree_c_val) != 0.0:
            lines.append(f"schedulefree_c = {schedulefree_c_val}")

    # Automagic3 (ostris/ai-toolkit) fields. It only accepts lr, min_lr,
    # max_lr, beta2, eps (float), clip_threshold, weight_decay,
    # polarity_history and fused - writing v1's lr_bump / swapping keys
    # would raise TypeError in its constructor.
    if is_automagic3:
        _write_automagic3_fields(lines, _get)
    # Automagic v1 fields (diffusion-pipe: also write lr for starting lr)
    elif is_automagic:
        if not is_musubi:
            # Write lr as starting lr for automagic
            lr_val = _get('lr', 1e-6)
            lines.append(f"lr = {lr_val}")
        if is_musubi:
            try:
                from flet_app.ui.utils.config_utils_musubi import build_musubi_optimizer_args_line
                optimizer_args_line = build_musubi_optimizer_args_line(opt_type_lower, _get('optimizer_args', None))
                if optimizer_args_line:
                    lines.append(optimizer_args_line)
            except ImportError:
                _write_automagic_fields(lines, _get)
        else:
            _write_automagic_fields(lines, _get)


def _write_automagic3_fields(lines: List[str], _get: callable) -> None:
    """Write Automagic3 optimizer fields (ostris/ai-toolkit automagic3)."""
    lines.append(f"lr = {_get('lr', 1e-4)}")

    ph_val = _get('polarity_history', 8)
    try:
        ph_val = int(float(ph_val))
    except (TypeError, ValueError):
        ph_val = 8

    eps_val = _get('eps', 1e-30)
    # The shared eps field may still hold v1's [min, max] tuple; Automagic3
    # expects a single float.
    if isinstance(eps_val, str) and eps_val.strip().startswith('['):
        try:
            import tomllib
            eps_val = tomllib.loads(f"eps = {eps_val}")["eps"][0]
        except Exception:
            eps_val = 1e-30

    fused_val = _get('fused', False)
    if not isinstance(fused_val, bool):
        fused_val = str(fused_val).strip().lower() in ('true', '1', 'yes', 'on')

    lines.append(f"min_lr = {_get('min_lr', 1e-8)}")
    lines.append(f"max_lr = {_get('max_lr', 1e-3)}")
    lines.append(f"clip_threshold = {_get('clip_threshold', 1.0)}")
    lines.append(f"weight_decay = {_get('weight_decay', 0.0)}")
    lines.append(f"eps = {eps_val}")
    lines.append(f"polarity_history = {ph_val}")
    lines.append(f"fused = {toml_bool(fused_val)}")


def _write_automagic_fields(lines: List[str], _get: callable) -> None:
    """Write automagic optimizer fields."""
    lines.append(f"min_lr = {_get('min_lr', 1e-7)}")
    lines.append(f"max_lr = {_get('max_lr', 1e-3)}")
    lines.append(f"lr_bump = {_get('lr_bump', 1e-6)}")
    lines.append(f"clip_threshold = {_get('clip_threshold', 1.0)}")
    lines.append(f"do_paramiter_swapping = {toml_bool(_get('do_paramiter_swapping', False))}")
    lines.append(f"paramiter_swapping_factor = {_get('paramiter_swapping_factor', 0.1)}")
    lines.append("eps = [1e-30, 1e-3]")


# =============================================================================
# exclude_modules conversion (block spec <-> peft regex)
# =============================================================================

# Module-name prefixes used by the trainers for transformer blocks. The UI's
# friendly "0-10, 15" block spec is converted to a peft exclude_modules regex
# matching these names (peft uses re.fullmatch against each module name).
_EXCLUDE_MODULES_PREFIXES = {
    # MOSS-Image: diffusion_model.layers.0..41.* (42 main blocks).
    'moss_image': 'layers',
    'moss-image': 'layers',
    # Flux-style models: transformer_blocks.0..N.*
    'default': 'transformer_blocks',
}

# Block-container names used across the supported architectures: flux-family
# uses transformer_blocks/double_blocks, Wan/MiniMax use blocks, MOSS/Lumina
# use layers. The generic "Exclude blocks" UI field generates a regex matching
# any of these at the start of a module name (peft fullmatches each name), so
# the same friendly spec works for every model without per-model mapping.
_GENERIC_BLOCK_PREFIXES = ('transformer_blocks', 'blocks', 'double_blocks', 'layers')


def get_exclude_modules_prefix(model_type: Optional[str] = None) -> str:
    """Return the module-name prefix for the model's transformer blocks.

    MOSS-Image names its blocks ``layers.N``. Everything else the UI has
    supported so far uses ``transformer_blocks.N``.
    """
    mt = str(model_type or '').strip().lower()
    return _EXCLUDE_MODULES_PREFIXES.get(mt, _EXCLUDE_MODULES_PREFIXES['default'])


def _exclude_modules_regex_pattern(prefix: str) -> re.Pattern:
    """Regex matching the literal text of an exclude_modules regex we generate.

    For example, for prefix ``layers`` it matches ``layers\\.(0|1)\\..*``.
    """
    return re.compile(re.escape(prefix) + r'\\\.\((\d+(?:\|\d+)*)\)\\\.\.\*')


def parse_block_spec(spec: str) -> List[int]:
    """Parse a block spec like '0-10, 15' into a sorted, unique list of ints.

    Accepts ranges ('0-10'), single numbers ('15'), and comma-separated
    combinations. Whitespace is ignored. Raises ValueError on garbage.
    """
    numbers = set()
    for part in str(spec).replace(' ', '').split(','):
        if not part:
            continue
        if '-' in part:
            lo_hi = part.split('-')
            if len(lo_hi) == 2 and lo_hi[0].isdigit() and lo_hi[1].isdigit():
                lo, hi = int(lo_hi[0]), int(lo_hi[1])
                if lo > hi:
                    lo, hi = hi, lo
                numbers.update(range(lo, hi + 1))
                continue
            raise ValueError(f"Invalid range in exclude spec: '{part}'")
        if part.isdigit():
            numbers.add(int(part))
            continue
        raise ValueError(f"Invalid block number in exclude spec: '{part}'")
    return sorted(numbers)


def block_spec_to_exclude_modules(spec: str, model_type: Optional[str] = None) -> str:
    """Convert a UI block spec ('0-10, 15') into the peft exclude_modules regex
    that skips the matching transformer blocks (peft re.fullmatch per module).

    For MOSS-Image the generated regex targets ``layers.N.*``; all other
    models use ``transformer_blocks.N.*``.
    """
    numbers = parse_block_spec(spec)
    if not numbers:
        raise ValueError('No block numbers found in exclude spec')
    prefix = get_exclude_modules_prefix(model_type)
    return rf'{prefix}\.({"|".join(str(n) for n in numbers)})\..*'


def generic_block_spec_to_exclude_modules(spec: str) -> str:
    """Like block_spec_to_exclude_modules, but the generated regex matches the
    block container of any supported architecture (transformer_blocks, blocks,
    double_blocks, layers), so the generic "Exclude blocks" UI field works for
    every model without knowing its block naming up front.
    """
    numbers = parse_block_spec(spec)
    if not numbers:
        raise ValueError('No block numbers found in exclude spec')
    prefixes = '|'.join(re.escape(p) for p in _GENERIC_BLOCK_PREFIXES)
    return rf'(?:{prefixes})\.({"|".join(str(n) for n in numbers)})\..*'


def _generic_exclude_modules_regex_pattern() -> re.Pattern:
    """Regex matching the literal text of a generic (multi-prefix) regex."""
    # The generated text starts with the whole alternation group literally,
    # e.g. '(?:transformer_blocks|blocks|double_blocks|layers)', so escape and
    # match that entire group as text (not as a regex alternation).
    literal_group = re.escape('(?:' + '|'.join(_GENERIC_BLOCK_PREFIXES) + ')')
    return re.compile(literal_group + r'\\\.\((\d+(?:\|\d+)*)\)\\\.\.\*')


def exclude_modules_to_block_spec(regex: str, model_type: Optional[str] = None) -> Optional[str]:
    """Reverse of block_spec_to_exclude_modules: convert the generated
    exclude_modules regex back into a friendly '0-10, 15' spec.

    Handles both the per-model form and the generic multi-prefix form emitted
    by the "Exclude blocks" field. Returns None if the string isn't a regex
    this UI generated (e.g. a hand-written exclude pattern), so callers can
    fall back to showing it raw.
    """
    raw = str(regex).strip()
    m = _generic_exclude_modules_regex_pattern().fullmatch(raw)
    if not m:
        prefix = get_exclude_modules_prefix(model_type)
        m = _exclude_modules_regex_pattern(prefix).fullmatch(raw)
    if not m:
        return None
    numbers = sorted(int(n) for n in m.group(1).split('|'))
    # Compress consecutive runs into ranges.
    ranges, start, prev = [], numbers[0], numbers[0]
    for n in numbers[1:]:
        if n == prev + 1:
            prev = n
            continue
        ranges.append(f'{start}-{prev}' if prev > start else str(start))
        start = prev = n
    ranges.append(f'{start}-{prev}' if prev > start else str(start))
    return ', '.join(ranges)


def _looks_like_regex(value: str) -> bool:
    return (
        value.startswith(('transformer_blocks', 'layers', 'text_embedder', '^'))
        or '\\' in value
        or '.*' in value
    )


def build_adapter_section(lines: List[str], cfg: Dict, _get: callable) -> None:
    """Write [adapter] section to lines list."""
    lines.append("")
    lines.append("[adapter]")
    adapter_type = _get('adapter', 'lora')
    lines.append(f"type = {quote(adapter_type)}")
    lines.append(f"rank = {_get('a_rank', 32)}")
    lines.append(f"dtype = {quote(_get('a_dtype', 'bfloat16'))}")
    # skip_alternate_blocks: trainer auto-detects block count and trains only
    # every second block (even indices). See diffusion-pipe models/base.py.
    alternate_blocks = to_bool(_get('alternate_blocks', False))
    if alternate_blocks:
        lines.append("skip_alternate_blocks = true")
    init_from_existing = _get('init_from_existing', '')
    if init_from_existing and str(init_from_existing).strip():
        lines.append(f"init_from_existing = {quote(str(init_from_existing).strip())}")
    # exclude_modules: the generic "Exclude blocks" field holds a friendly
    # block spec ('4-10, 7-14') that works for every architecture; MOSS-Image
    # also has its dedicated model-specific field. Convert friendly specs to
    # the regex format peft expects. A raw regex passes through untouched.
    # skip_alternate_blocks takes precedence over a manual exclusion list
    # (the trainer would otherwise OR both regexes together).
    exclude_blocks = _get('exclude_blocks', '')
    exclude_modules = _get('exclude_modules', '')
    generic_field = bool(exclude_blocks and str(exclude_blocks).strip())
    spec = ''
    if generic_field:
        spec = str(exclude_blocks).strip()
    elif exclude_modules and str(exclude_modules).strip():
        spec = str(exclude_modules).strip()
    if spec:
        if not _looks_like_regex(spec):
            try:
                if generic_field:
                    spec = generic_block_spec_to_exclude_modules(spec)
                else:
                    spec = block_spec_to_exclude_modules(spec, cfg.get('Model Type'))
            except ValueError:
                pass  # not a valid block spec either; write as-is and let peft warn
        if alternate_blocks:
            lines.append(f"#exclude_modules = {quote(spec)}  # superseded by skip_alternate_blocks")
        else:
            lines.append(f"exclude_modules = {quote(spec)}")


def build_monitoring_section(lines: List[str], monitor_cfg: Dict) -> None:
    """Write [monitoring] section to lines list."""
    try:
        lines.append("")
        lines.append("[monitoring]")
        mon = monitor_cfg or {}
        en_wandb = mon.get('enable_wandb', False)
        lines.append(f"enable_wandb = {toml_bool(en_wandb)}")
        lines.append(f"wandb_api_key = {quote(mon.get('wandb_api_key', ''))}")
        lines.append(f"wandb_tracker_name = {quote(mon.get('wandb_tracker_name', ''))}")
        lines.append(f"wandb_run_name = {quote(mon.get('wandb_run_name', ''))}")
    except Exception:
        pass


# =============================================================================
# Helper Functions
# =============================================================================

def _get_dataset_path_value(dataset_block: Any) -> str:
    """Extract dataset path value from a UI dataset block."""
    if not dataset_block or not hasattr(dataset_block, 'get_selected_dataset'):
        return ""

    selected_clean = dataset_block.get_selected_dataset()
    if not selected_clean:
        return ""

    from flet_app.ui.dataset_manager.dataset_utils import _get_dataset_base_dir
    base_dir, _dtype = _get_dataset_base_dir(selected_clean)
    ds_full = os.path.join(base_dir, selected_clean)
    return normalize_slashes(ds_full)


def _get_monitor_config(monitor_container: Any) -> Dict:
    """Extract configuration from the monitor page container."""
    cfg = {}
    try:
        monitor_content = getattr(monitor_container, 'monitor_page_content', None)
        if monitor_content:
            cfg = extract_config_from_controls(monitor_content)
    except Exception:
        pass
    return cfg


def _resolve_output_dir(raw_output_dir: str, project_root: Path) -> str:
    """Resolve output directory to absolute path."""
    from .toml_formatting import resolve_output_dir
    return resolve_output_dir(raw_output_dir, project_root)


# =============================================================================
# Main Builder
# =============================================================================

def build_toml_config_from_ui(container: Any) -> str:
    """Build TOML text from current UI controls."""
    from flet_app.project_root import get_project_root

    # Extract configuration
    cfg = extract_config_from_controls(container.config_page_content)
    monitor_cfg = _get_monitor_config(container)
    dataset_path_val = _get_dataset_path_value(
        getattr(container, 'dataset_page_content', None)
    )

    # Resolve paths
    project_root = get_project_root()

    # Resolve output directory
    raw_output_dir = ""
    try:
        bb_field = getattr(container, 'output_dir_field', None)
        if isinstance(bb_field, ft.TextField) and getattr(bb_field, 'value', None):
            raw_output_dir = str(bb_field.value or '').strip()
    except Exception:
        pass

    if not raw_output_dir:
        raw_output_dir = str(cfg.get('output_dir', 'workspace/output/dir') or '').strip()

    resolved_output_dir = _resolve_output_dir(raw_output_dir, project_root)

    # Extract config_name from output_dir (last directory name), same as LTX2 does
    config_name = os.path.basename(os.path.normpath(resolved_output_dir)) or None
    if config_name:
        cfg['config_name'] = config_name.lower()

    # Resolve init_from_existing
    init_from_existing_val = ""
    try:
        bb_field = getattr(container, 'init_from_existing_field', None)
        if isinstance(bb_field, ft.TextField) and getattr(bb_field, 'value', None):
            init_from_existing_val = str(bb_field.value or '').strip()
    except Exception:
        pass

    resolved_init_from_existing = ""
    if init_from_existing_val:
        init_from_existing_val = normalize_slashes(init_from_existing_val)
        if is_absolute_path(init_from_existing_val):
            resolved_init_from_existing = os.path.normpath(init_from_existing_val)
        else:
            resolved_init_from_existing = os.path.normpath(
                os.path.join(str(project_root), *init_from_existing_val.split('/'))
            )
        resolved_init_from_existing = normalize_slashes(resolved_init_from_existing)

    if resolved_init_from_existing:
        cfg['init_from_existing'] = resolved_init_from_existing

    # Build lines
    lines = []
    lines.append("# Output path for training runs. Each training run makes a new directory in here.")
    lines.append(f"output_dir = {quote(resolved_output_dir)}")
    lines.append("")
    lines.append("# Dataset config file. This will be created next.")

    # Dataset path
    if dataset_path_val:
        try:
            from flet_app.ui.dataset_manager.dataset_utils import _get_dataset_base_dir
            base_dir, _dtype = _get_dataset_base_dir(os.path.basename(dataset_path_val))
        except Exception:
            base_dir = os.path.dirname(dataset_path_val)
        ds_name = os.path.basename(dataset_path_val.rstrip('/'))
        dataset_toml_abs = os.path.join(base_dir, f"{ds_name}.toml")
        dataset_path_to_write = normalize_slashes(dataset_toml_abs)
    else:
        dataset_path_to_write = dataset_path_val

    lines.append(f"dataset = {quote(dataset_path_to_write)}")

    # dataset_list
    dataset_names = []
    config_page = getattr(container, 'config_page_content', None)
    if config_page:
        for ds_num in [1, 2, 3]:
            ds_block = getattr(config_page, f'dataset_{ds_num}_block', None)
            if ds_block and hasattr(ds_block, 'get_selected_dataset'):
                selected_name = ds_block.get_selected_dataset()
                if selected_name:
                    dataset_names.append(selected_name)

    if dataset_names:
        lines.append("")
        dataset_list_formatted = "[" + ", ".join(f'"{name}"' for name in dataset_names) + "]"
        lines.append(f"dataset_list = {dataset_list_formatted}")

    # Helper
    def _get(name, default=None):
        return cfg.get(name, default)

    # Extra flags
    extra_flags_val = _get('extra_flags', '')
    if extra_flags_val and str(extra_flags_val).strip():
        lines.append("")
        lines.append(f"extra_flags = {quote(str(extra_flags_val).strip())}")

    lines.append("")

    # Build sections
    build_training_section(lines, cfg, _get)
    build_eval_section(lines, cfg, _get)
    build_misc_section(lines, cfg, _get)

    # Block swap
    lines.append("# BLOCK SWAP (requires pipeline_stages=1)")
    blocks_swap_val = _get('blocks_swap', 0)
    try:
        blocks_swap_val = int(blocks_swap_val)
    except Exception:
        blocks_swap_val = 0
    lines.append(f"blocks_to_swap = {blocks_swap_val}")
    disable_bsfe_val = _get('disable_bsfe', 'true')
    lines.append(f"disable_block_swap_for_eval = {toml_bool(disable_bsfe_val)}")
    lines.append("")

    build_model_section(lines, cfg, _get)
    build_optimizer_section(lines, cfg, _get)

    # Musubi acceleration section
    model_type = str(cfg.get('Model Type', '')).lower() if cfg.get('Model Type') else ''
    trainer = str(cfg.get('Trainer', '')).lower() if cfg.get('Trainer') else ''
    is_musubi = trainer == 'musubi' or model_type in ('ltx-video-2', 'ltx2', 'wan22', 'wan', '_wan22', 'minimaxh3')

    # For musubi trainer, replace diffusion-pipe [adapter] with musubi [lora] + [checkpoints]
    if not is_musubi:
        build_adapter_section(lines, cfg, _get)

    build_monitoring_section(lines, monitor_cfg)

    if is_musubi:
        try:
            from flet_app.ui.utils.config_utils_musubi import append_musubi_acceleration_section
            append_musubi_acceleration_section(lines, _get)
        except ImportError:
            pass

        # [training_strategy] h3_training_mode for MiniMax H3 only
        if is_musubi and 'minimax' in model_type.lower() and 'h3' in model_type.lower():
            lines.append("")
            lines.append("[training_strategy]")
            h3_mode = _get('h3_training_mode', 'fl2va')
            if h3_mode:
                lines.append(f"h3_training_mode = {quote(str(h3_mode))}")
            h3_target = _get('h3_target', 'all')
            if h3_target:
                lines.append(f"h3_target = {quote(str(h3_target))}")
            for key, default in (('target_class', 'cinematic scene'), ('positive', 'a very sunny scene'), ('negative', 'a very foggy scene')):
                val = _get(key, default)
                if val:
                    lines.append(f"{key} = {quote(str(val))}")
            if h3_mode in ('txt_slider', 'visual_slider'):
                latent_fhw = _get('latent_FHW', '2,12,20')
                if latent_fhw:
                    lines.append(f"latent_FHW = {quote(str(latent_fhw))}")
            if h3_mode == 'visual_slider':
                # H3 visual slider conditioning knobs (written unquoted as TOML floats)
                g_strength = _get('g_strength', 2.0)
                try:
                    g_strength = float(g_strength)
                except (TypeError, ValueError):
                    g_strength = 2.0
                cond_extp = _get('cond_extp', 0.0)
                try:
                    cond_extp = float(cond_extp)
                except (TypeError, ValueError):
                    cond_extp = 0.0
                img_dir_scale = _get('img_dir_scale', 4.0)
                try:
                    img_dir_scale = max(1.0, float(img_dir_scale))
                except (TypeError, ValueError):
                    img_dir_scale = 4.0
                lines.append(f"h3_slider_guidance_strength = {g_strength}")
                lines.append(f"h3_conditioning_extrapolation = {cond_extp}")
                lines.append(f"h3_img_dir_scale = {img_dir_scale}")

        # Musubi [lora] section — read rank/alpha from the musubi UI fields
        # (rank/alpha), not the diffusion-pipe a_rank/a_alpha fields.
        lines.append("")
        lines.append("[lora]")
        rank_val = _get('rank', 32)
        try:
            rank_val = int(rank_val)
        except Exception:
            rank_val = 32
        alpha_val = _get('alpha', 32)
        try:
            alpha_val = int(alpha_val)
        except Exception:
            alpha_val = 32
        lines.append(f"rank = {rank_val}")
        lines.append(f"alpha = {alpha_val}")
        factor_val = _get('factor', 4)
        try:
            factor_val = int(factor_val)
            lines.append(f"factor = {factor_val}")
        except Exception:
            pass
        network_dropout_val = _get('network_dropout', 0.0)
        try:
            if float(network_dropout_val) > 0:
                lines.append(f"network_dropout = {network_dropout_val}")
        except (TypeError, ValueError):
            pass
        caption_dropout_val = _get('caption_dropout_rate', 0.0)
        try:
            if float(caption_dropout_val) > 0:
                lines.append(f"caption_dropout_rate = {caption_dropout_val}")
        except (TypeError, ValueError):
            pass
        init_from_existing_lora = _get('init_from_existing', '')
        if init_from_existing_lora and str(init_from_existing_lora).strip():
            lines.append(f"init_from_existing = {quote(str(init_from_existing_lora).strip())}")

        # Musubi [checkpoints] section — the runtime (ltx2_run, mmh3_run) reads
        # mode/interval/save_state/keep_last_n from here.
        lines.append("")
        lines.append("[checkpoints]")
        mode_val = _get('checkpoint_mode', 'steps') or 'steps'
        lines.append(f"mode = {quote(str(mode_val))}")
        save_state_val = _get('save_state', False)
        if not isinstance(save_state_val, bool):
            save_state_val = str(save_state_val).strip().lower() in ('true', '1', 'yes', 'on')
        lines.append(f"save_state = {toml_bool(save_state_val)}")
        interval_val = _get('interval', 50)
        try:
            interval_val = int(float(interval_val))
        except Exception:
            interval_val = 50
        lines.append(f"interval = {interval_val}")
        keep_val = _get('keep_last_n', -1)
        try:
            keep_val = int(float(keep_val))
        except Exception:
            keep_val = -1
        lines.append(f"keep_last_n = {keep_val}")
        precision_val = _get('precision', 'bfloat16') or 'bfloat16'
        lines.append(f"precision = {quote(str(precision_val))}")
        convert_to_comfy_val = _get('convert_to_comfy', True)
        if not isinstance(convert_to_comfy_val, bool):
            convert_to_comfy_val = str(convert_to_comfy_val).strip().lower() in ('true', '1', 'yes', 'on')
        lines.append(f"convert_to_comfy = {toml_bool(convert_to_comfy_val)}")

    return "\n".join(lines) + "\n"
