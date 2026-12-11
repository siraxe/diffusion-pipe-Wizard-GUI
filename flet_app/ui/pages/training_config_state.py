import flet as ft
import flet_charts as fc
import os
from contextlib import contextmanager
# import yaml # Removed as hardcoded config data is reduced
from .._styles import create_textfield, create_dropdown, create_checkbox, add_section_title # Import helper functions
from .training_dataset_block import get_compact_dataset_block
from ..dataset_manager.dataset_utils import get_dataset_folders
from flet_app.ui.utils.utils_top_menu import TopBarUtils
from flet_app.settings import settings
from . import model_field_config as mfc
from . import optimizer_field_config as ofc
from .training_musubi import get_musubi_training_settings

# Global references to access from outside the function
trainer_dropdown_ref = ft.Ref[ft.Dropdown]()
model_type_dropdown_ref = ft.Ref[ft.Dropdown]()
min_t_field_ref = ft.Ref[ft.TextField]()
max_t_field_ref = ft.Ref[ft.TextField]()
max_seq_len_field_ref = ft.Ref[ft.TextField]()
flux_shift_checkbox_ref = ft.Ref[ft.Checkbox]()
bypass_g_emb_checkbox_ref = ft.Ref[ft.Checkbox]()
lumina_shift_checkbox_ref = ft.Ref[ft.Checkbox]()
v_pred_checkbox_ref = ft.Ref[ft.Checkbox]()
d_est_loss_checkbox_ref = ft.Ref[ft.Checkbox]()
min_snr_gamma_field_ref = ft.Ref[ft.TextField]()
unet_lr_field_ref = ft.Ref[ft.TextField]()
te1_lr_field_ref = ft.Ref[ft.TextField]()
te2_lr_field_ref = ft.Ref[ft.TextField]()
llm_adapter_lr_field_ref = ft.Ref[ft.TextField]()
model_path_field_ref = ft.Ref[ft.TextField]()
adapter_path_field_ref = ft.Ref[ft.TextField]()
train_audio_checkbox_ref = ft.Ref[ft.Checkbox]()
rank_field_ref = ft.Ref[ft.TextField]()
alpha_field_ref = ft.Ref[ft.TextField]()
factor_field_ref = ft.Ref[ft.TextField]()
network_dropout_field_ref = ft.Ref[ft.TextField]()
caption_dropout_rate_field_ref = ft.Ref[ft.TextField]()
first_frame_conditioning_p_ltx2_field_ref = ft.Ref[ft.TextField]()
a_rank_field_ref = ft.Ref[ft.TextField]()
a_dtype_field_ref = ft.Ref[ft.TextField]()
blocks_swap_field_ref = ft.Ref[ft.TextField]()
disable_bsfe_field_ref = ft.Ref[ft.TextField]()
diffusers_path_field_ref = ft.Ref[ft.TextField]()
transformer_path_field_ref = ft.Ref[ft.TextField]()
transformer_path_full_ref = ft.Ref[ft.TextField]()
text_encoder_path_field_ref = ft.Ref[ft.TextField]()
vae_path_field_ref = ft.Ref[ft.TextField]()
vae_audio_path_field_ref = ft.Ref[ft.TextField]()
tokenizer_path_field_ref = ft.Ref[ft.TextField]()
ckpt_path_field_ref = ft.Ref[ft.TextField]()
llm_path_field_ref = ft.Ref[ft.TextField]()
float8_e5m2_checkbox_ref = ft.Ref[ft.Checkbox]()
longcat_float8_checkbox_ref = ft.Ref[ft.Checkbox]()
clip_path_field_ref = ft.Ref[ft.TextField]()
llama3_path_field_ref = ft.Ref[ft.TextField]()
max_llama3_seq_len_field_ref = ft.Ref[ft.TextField]()
hidream_4bit_checkbox_ref = ft.Ref[ft.Checkbox]()
hidream_tdtype_checkbox_ref = ft.Ref[ft.Checkbox]()
byt5_path_field_ref = ft.Ref[ft.TextField]()
single_file_path_field_ref = ft.Ref[ft.TextField]()
first_frame_conditioning_p_field_ref = ft.Ref[ft.TextField]()
t5_path_field_ref = ft.Ref[ft.TextField]()
ltx_mode_dropdown_ref = ft.Ref[ft.Dropdown]()
h3_training_mode_dropdown_ref = ft.Ref[ft.Dropdown]()
h3_target_dropdown_ref = ft.Ref[ft.Dropdown]()
target_class_field_ref = ft.Ref[ft.TextField]()
latent_fhw_field_ref = ft.Ref[ft.TextField]()
h3_slider_g_strength_field_ref = ft.Ref[ft.TextField]()
h3_cond_extrapolation_field_ref = ft.Ref[ft.TextField]()
h3_img_dir_scale_field_ref = ft.Ref[ft.TextField]()
positive_field_ref = ft.Ref[ft.TextField]()
negative_field_ref = ft.Ref[ft.TextField]()
target_fps_field_ref = ft.Ref[ft.TextField]()
ltx_2_3_checkbox_ref = ft.Ref[ft.Checkbox]()
wan_mode_dropdown_ref = ft.Ref[ft.Dropdown]()
wan_task_dropdown_ref = ft.Ref[ft.Dropdown]()
separate_audio_buckets_checkbox_ref = ft.Ref[ft.Checkbox]()
gradient_checkpointing_checkbox_ref = ft.Ref[ft.Checkbox]()
t_type_dropdown_ref = ft.Ref[ft.Dropdown]()
flash_attn_checkbox_ref = ft.Ref[ft.Checkbox]()
reference_downscale_field_ref = ft.Ref[ft.TextField]()
use_mask_checkbox_ref = ft.Ref[ft.Checkbox]()
checkpoint_row_ref = ft.Ref[ft.ResponsiveRow]()
ckpt_path_row_ref = ft.Ref[ft.ResponsiveRow]()
diffusers_row_ref = ft.Ref[ft.ResponsiveRow]()
single_file_row_ref = ft.Ref[ft.ResponsiveRow]()
first_frame_conditioning_p_row_ref = ft.Ref[ft.ResponsiveRow]()
transformer_full_row_ref = ft.Ref[ft.ResponsiveRow]()
byt5_row_ref = ft.Ref[ft.ResponsiveRow]()
t5_row_ref = ft.Ref[ft.ResponsiveRow]()
llama3_row_ref = ft.Ref[ft.ResponsiveRow]()
clip_row_ref = ft.Ref[ft.ResponsiveRow]()
text_encoder_row_ref = ft.Ref[ft.ResponsiveRow]()
dtype_dropdown_ref = ft.Ref[ft.Dropdown]()
timestep_sm_dropdown_ref = ft.Ref[ft.Dropdown]()
transformer_dtype_dropdown_ref = ft.Ref[ft.Dropdown]()
network_network_dropout_field_ref = ft.Ref[ft.TextField]()
# Musubi-specific precision fields
mixed_precision_mode_dropdown_ref = ft.Ref[ft.Dropdown]()
fp8_base_checkbox_ref = ft.Ref[ft.Checkbox]()
fp8_scaled_checkbox_ref = ft.Ref[ft.Checkbox]()
load_text_encoder_in_8bit_checkbox_ref = ft.Ref[ft.Checkbox]()
nf4_te_checkbox_ref = ft.Ref[ft.Checkbox]()
attn_chunking_checkbox_ref = ft.Ref[ft.Checkbox]()
# Preservation & regularization fields
blank_preservation_checkbox_ref = ft.Ref[ft.Checkbox]()
blank_preservation_args_field_ref = ft.Ref[ft.TextField]()
dop_checkbox_ref = ft.Ref[ft.Checkbox]()
dop_args_field_ref = ft.Ref[ft.TextField]()
prior_divergence_checkbox_ref = ft.Ref[ft.Checkbox]()
prior_divergence_args_field_ref = ft.Ref[ft.TextField]()
# CREPA fields
crepa_checkbox_ref = ft.Ref[ft.Checkbox]()
crepa_mode_dropdown_ref = ft.Ref[ft.Dropdown]()
crepa_args_field_ref = ft.Ref[ft.TextField]()
# self_flow and cts_lambda fields
self_flow_checkbox_ref = ft.Ref[ft.Checkbox]()
self_flow_args_field_ref = ft.Ref[ft.TextField]()
cts_lambda_checkbox_ref = ft.Ref[ft.Checkbox]()
cts_lambda_args_field_ref = ft.Ref[ft.TextField]()
forward_xm_checkbox_ref = ft.Ref[ft.Checkbox]()
forward_xm_args_field_ref = ft.Ref[ft.TextField]()
extra_flags_field_ref = ft.Ref[ft.TextField]()
audio_lr_rate_ref = ft.Ref[ft.TextField]()
sample_slider_range_field_ref = ft.Ref[ft.TextField]()
i2v_type_dropdown_ref = ft.Ref[ft.Dropdown]()
sample_each_field_ref = ft.Ref[ft.TextField]()
adapter_dropdown_ref = ft.Ref[ft.Dropdown]()
# z_image specific fields
z_image_diffusion_model_field_ref = ft.Ref[ft.TextField]()
z_image_vae_field_ref = ft.Ref[ft.TextField]()
z_image_text_encoders_field_ref = ft.Ref[ft.TextField]()
z_image_merge_adapters_field_ref = ft.Ref[ft.TextField]()
z_image_diffusion_model_dtype_checkbox_ref = ft.Ref[ft.Checkbox]()
z_image_row_ref = ft.Ref[ft.ResponsiveRow]()
# flux2 specific fields
flux2_diffusion_model_field_ref = ft.Ref[ft.TextField]()
flux2_vae_field_ref = ft.Ref[ft.TextField]()
flux2_text_encoders_field_ref = ft.Ref[ft.TextField]()
flux2_shift_field_ref = ft.Ref[ft.TextField]()
# sigmoid_scale field (ideogram4: std of the logit-normal timestep distribution)
sigmoid_scale_field_ref = ft.Ref[ft.TextField]()
# ideogram4 training-scope switches
include_adaln_checkbox_ref = ft.Ref[ft.Checkbox]()
approx_shift_checkbox_ref = ft.Ref[ft.Checkbox]()
ideogram46_row_ref = ft.Ref[ft.ResponsiveRow]()
# text_length field (fibo2: optional cap on the cached text length)
text_length_field_ref = ft.Ref[ft.TextField]()
# image_shift field (MiniMax H3 diffusion-pipe: timestep shift for single-frame/image samples)
image_shift_field_ref = ft.Ref[ft.TextField]()
# control_noise field (flux3: training-only jitter on reference/control latents)
control_noise_field_ref = ft.Ref[ft.TextField]()
# paired_shift field (flux3: training-only paired cyclic shift of target/control latents)
paired_shift_field_ref = ft.Ref[ft.TextField]()
# cfg field (MiniMax H3 diffusion-pipe: CFG-augmented training)
cfg_field_ref = ft.Ref[ft.TextField]()
flux2_row_ref = ft.Ref[ft.ResponsiveRow]()
# MOSS-Image: LoRA target-block selection (saved as [adapter] exclude_modules).
# Friendly display label; `data` maps it to the TOML key.
exclude_modules_field_ref = ft.Ref[ft.TextField]()
moss_blocks_row_ref = ft.Ref[ft.ResponsiveRow]()
# Generic "Exclude blocks" field (all diffusion-pipe models): manual block
# spec ('4-10, 7-14') converted to [adapter] exclude_modules on save.
exclude_blocks_field_ref = ft.Ref[ft.TextField]()
exclude_blocks_row_ref = ft.Ref[ft.ResponsiveRow]()

# Optimizer fields
optimizer_type_dropdown_ref = ft.Ref[ft.Dropdown]()
lr_field_ref = ft.Ref[ft.TextField]()
betas_field_ref = ft.Ref[ft.TextField]()
weight_decay_field_ref = ft.Ref[ft.TextField]()
eps_field_ref = ft.Ref[ft.TextField]()
beta3_field_ref = ft.Ref[ft.TextField]()
d0_field_ref = ft.Ref[ft.TextField]()
d_coef_field_ref = ft.Ref[ft.TextField]()
schedulefree_c_field_ref = ft.Ref[ft.TextField]()
prodigy_row_ref = ft.Ref[ft.ResponsiveRow]()
# Automagic optimizer fields
min_lr_field_ref = ft.Ref[ft.TextField]()
max_lr_field_ref = ft.Ref[ft.TextField]()
lr_bump_field_ref = ft.Ref[ft.TextField]()
clip_threshold_field_ref = ft.Ref[ft.TextField]()
do_paramiter_swapping_field_ref = ft.Ref[ft.Checkbox]()
paramiter_swapping_factor_field_ref = ft.Ref[ft.TextField]()
automagic_row_ref = ft.Ref[ft.ResponsiveRow]()
# Automagic3 (ostris/ai-toolkit) extra fields
polarity_history_field_ref = ft.Ref[ft.TextField]()
fused_checkbox_ref = ft.Ref[ft.Checkbox]()
automagic3_row_ref = ft.Ref[ft.ResponsiveRow]()

# Section visibility refs for conditional UI
standard_training_section_ref = ft.Ref[ft.ResponsiveRow]()
standard_eval_optimizer_section_ref = ft.Ref[ft.ResponsiveRow]()
musubi_custom_section_ref = ft.Ref[ft.Container]()

_suppress_model_defaults = False

def _convert_bool_value(value):
    """Convert various boolean representations to actual bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    sval = str(value).strip().lower()
    return sval in ['1', 'true', 'yes', 'on']

# ===================== Visibility spec system =====================
# flet 1.x mis-renders controls left `visible=False` in place inside a
# ResponsiveRow / wrapping Column (grey stretched boxes). So nothing hides in
# place any more: every row and every container that holds rows caches its
# full child list once (_register_visibility), and apply_visibility() rebuilds
# each `controls` list from a predicate dict computed by _compute_show().
#
# Keys are field names (see _field_ref_map) plus special keys:
#   "__row_model_path__"  checkpoint/model_path row (model_path OR adapter)
#   "__std_training__" / "__std_eval__" / "__musubi_section__"  sections

_VIS_ROWS = []         # [(row, [(child, key_or_None)])]
_VIS_CONTAINERS = []   # [(container, [(child, key_or_None)])]
_VIS_FIELDS = []       # [(leaf_control, key)] - fields nested inside rows' Columns
_VIS_OVERRIDES = {}
_VIS_ROOT = None    # key -> bool; load-path patch-ups, cleared per model change


def _field_ref_map():
    """name -> ref for every named config field (single source for keys)."""
    return {
        # Path fields
        "model_path": model_path_field_ref,
        "adapter_path": adapter_path_field_ref,
        "train_audio": train_audio_checkbox_ref,
        "diffusers_path": diffusers_path_field_ref,
        "transformer_path": transformer_path_field_ref,
        "transformer_path_full": transformer_path_full_ref,
        "text_encoder_path": text_encoder_path_field_ref,
        "vae_path": vae_path_field_ref,
        "vae_audio_path": vae_audio_path_field_ref,
        "tokenizer_path": tokenizer_path_field_ref,
        "llm_path": llm_path_field_ref,
        "ckpt_path": ckpt_path_field_ref,
        "clip_path": clip_path_field_ref,
        "llama3_path": llama3_path_field_ref,
        "byt5_path": byt5_path_field_ref,
        "t5_path": t5_path_field_ref,
        "single_file_path": single_file_path_field_ref,
        "first_frame_conditioning_p": first_frame_conditioning_p_field_ref,
        # Special fields
        "min_t": min_t_field_ref,
        "max_t": max_t_field_ref,
        "max_seq_len": max_seq_len_field_ref,
        "flux_shift": flux_shift_checkbox_ref,
        "bypass_g_emb": bypass_g_emb_checkbox_ref,
        "lumina_shift": lumina_shift_checkbox_ref,
        "float8_e5m2": float8_e5m2_checkbox_ref,
        "longcat_float8": longcat_float8_checkbox_ref,
        "max_llama3_seq_len": max_llama3_seq_len_field_ref,
        "hidream_4bit": hidream_4bit_checkbox_ref,
        "hidream_tdtype": hidream_tdtype_checkbox_ref,
        # SDXL-specific fields
        "v_pred": v_pred_checkbox_ref,
        "d_est_loss": d_est_loss_checkbox_ref,
        "min_snr_gamma": min_snr_gamma_field_ref,
        "unet_lr": unet_lr_field_ref,
        "te1_lr": te1_lr_field_ref,
        "te2_lr": te2_lr_field_ref,
        "llm_adapter_lr": llm_adapter_lr_field_ref,
        # Musubi-specific fields
        "ltx_mode": ltx_mode_dropdown_ref,
        "h3_training_mode": h3_training_mode_dropdown_ref,
        "h3_target": h3_target_dropdown_ref,
        "target_class": target_class_field_ref,
        "latent_FHW": latent_fhw_field_ref,
        "positive": positive_field_ref,
        "negative": negative_field_ref,
        "target_fps": target_fps_field_ref,
        "wan_mode": wan_mode_dropdown_ref,
        "wan_task": wan_task_dropdown_ref,
        "separate_audio_buckets": separate_audio_buckets_checkbox_ref,
        "gradient_checkpointing": gradient_checkpointing_checkbox_ref,
        "ltx_2_3": ltx_2_3_checkbox_ref,
        "8_bit_te": load_text_encoder_in_8bit_checkbox_ref,
        "nf4_te": nf4_te_checkbox_ref,
        "t_type": t_type_dropdown_ref,
        "flash_attn": flash_attn_checkbox_ref,
        "use_mask": use_mask_checkbox_ref,
        "sample_slider_range": sample_slider_range_field_ref,
        "i2v_type": i2v_type_dropdown_ref,
        "sample_each": sample_each_field_ref,
        "ref_downscale": reference_downscale_field_ref,
        # Musubi adapter fields
        "rank": rank_field_ref,
        "alpha": alpha_field_ref,
        "factor": factor_field_ref,
        "network_dropout": network_dropout_field_ref,
        "caption_dropout_rate": caption_dropout_rate_field_ref,
        "first_frame_conditioning_p_ltx2": first_frame_conditioning_p_ltx2_field_ref,
        "a_rank": a_rank_field_ref,
        "a_dtype": a_dtype_field_ref,
        "blocks_swap": blocks_swap_field_ref,
        "disable_bsfe": disable_bsfe_field_ref,
        # dtype / dtypes
        "dtype": dtype_dropdown_ref,
        "transformer_dtype": transformer_dtype_dropdown_ref,
        "timestep_sm": timestep_sm_dropdown_ref,
        # Musubi precision fields
        "mixed_precision_mode": mixed_precision_mode_dropdown_ref,
        "fp8_base": fp8_base_checkbox_ref,
        "fp8_scaled": fp8_scaled_checkbox_ref,
        "load_text_encoder_in_8bit": load_text_encoder_in_8bit_checkbox_ref,
        "attn_chunking": attn_chunking_checkbox_ref,
        # Preservation & regularization
        "blank_preservation": blank_preservation_checkbox_ref,
        "dop": dop_checkbox_ref,
        "prior_divergence": prior_divergence_checkbox_ref,
        "blank_preservation_args": blank_preservation_args_field_ref,
        "dop_args": dop_args_field_ref,
        "prior_divergence_args": prior_divergence_args_field_ref,
        "exclude_blocks": exclude_blocks_field_ref,
        # CREPA / self_flow / cts_lambda / forward_xm
        "crepa": crepa_checkbox_ref,
        "crepa_mode": crepa_mode_dropdown_ref,
        "crepa_args": crepa_args_field_ref,
        "self_flow": self_flow_checkbox_ref,
        "self_flow_args": self_flow_args_field_ref,
        "cts_lambda": cts_lambda_checkbox_ref,
        "cts_lambda_args": cts_lambda_args_field_ref,
        "forward_xm": forward_xm_checkbox_ref,
        "forward_xm_args": forward_xm_args_field_ref,
        # Flux2-specific fields
        "vae": flux2_vae_field_ref,
        "text_encoders": flux2_text_encoders_field_ref,
        "shift": flux2_shift_field_ref,
        "sigmoid_scale": sigmoid_scale_field_ref,
        "include_adaln": include_adaln_checkbox_ref,
        "approx_shift": approx_shift_checkbox_ref,
        "text_length": text_length_field_ref,
        "control_noise": control_noise_field_ref,
        "paired_shift": paired_shift_field_ref,
        "image_shift": image_shift_field_ref,
        "cfg": cfg_field_ref,
        # MOSS-Image LoRA block selection
        "exclude_modules": exclude_modules_field_ref,
        # H3 slider / ltx extras
        "g_strength": h3_slider_g_strength_field_ref,
        "cond_extp": h3_cond_extrapolation_field_ref,
        "img_dir_scale": h3_img_dir_scale_field_ref,
        "audio_lr_rate": audio_lr_rate_ref,
    }


def _row_key_map():
    """row ref -> row key (trigger field name or special section key)."""
    return {
        checkpoint_row_ref: "__row_model_path__",
        ckpt_path_row_ref: "ckpt_path",
        diffusers_row_ref: "diffusers_path",
        single_file_row_ref: "single_file_path",
        first_frame_conditioning_p_row_ref: "first_frame_conditioning_p",
        transformer_full_row_ref: "transformer_path_full",
        byt5_row_ref: "byt5_path",
        t5_row_ref: "t5_path",
        llama3_row_ref: "llama3_path",
        clip_row_ref: "clip_path",
        text_encoder_row_ref: "text_encoder_path",
        flux2_row_ref: "diffusion_model",
        ideogram46_row_ref: "include_adaln",
        z_image_row_ref: "z_image_diffusion_model",
        moss_blocks_row_ref: "exclude_modules",
        exclude_blocks_row_ref: "exclude_blocks",
        standard_training_section_ref: "__std_training__",
        standard_eval_optimizer_section_ref: "__std_eval__",
        musubi_custom_section_ref: "__musubi_section__",
    }


def _child_key(child, ref_to_key):
    k = ref_to_key.get(id(child))
    if k:
        return k
    d = getattr(child, "data", None)
    if d:
        return str(d)
    lbl = getattr(child, "label", None)
    if lbl:
        return str(lbl)
    return None


def _register_visibility(root):
    """Cache full child lists for every row and every container holding rows."""
    _VIS_ROWS.clear()
    _VIS_CONTAINERS.clear()
    _VIS_FIELDS.clear()
    global _VIS_ROOT
    _VIS_ROOT = root
    ref_to_key = {}
    for name, ref in _field_ref_map().items():
        cur = ref.current if ref else None
        if cur is not None:
            ref_to_key[id(cur)] = name
    row_keys = {}
    for rr, key in _row_key_map().items():
        cur = rr.current if rr else None
        if cur is not None:
            row_keys[id(cur)] = key

    seen = set()

    def walk(c, d=0):
        if c is None or d > 8 or id(c) in seen:
            return
        seen.add(id(c))
        kids = list(getattr(c, "controls", None) or [])
        cc = getattr(c, "content", None)
        if isinstance(cc, (list, tuple)):
            kids = kids + list(cc)
        elif cc is not None:
            kids = kids + [cc]
        row_kids = [k for k in kids if isinstance(k, ft.ResponsiveRow)]
        if row_kids:
            via_content = (not getattr(c, "controls", None)) and cc is not None
            _VIS_CONTAINERS.append(
                (c, [(k, row_keys.get(id(k))) for k in kids], via_content))
            for r in row_kids:
                _VIS_ROWS.append(
                    (r, [(ch, _child_key(ch, ref_to_key)) for ch in list(r.controls)]))
                for k in list(r.controls):
                    walk(k, d + 1)
        else:
            for k in kids:
                # Fields nested inside a row's Column/Container are not row
                # children, so _keep never reaches them; register them here so
                # apply_visibility can set their .visible from the predicate.
                key = _child_key(k, ref_to_key)
                if key is not None and not isinstance(k, ft.ResponsiveRow):
                    _VIS_FIELDS.append((k, key))
                walk(k, d + 1)

    walk(root)


def _compute_show():
    """Predicate dict for the current selection state (fields + rows + sections)."""
    show = {}
    model = (model_type_dropdown_ref.current.value
             if model_type_dropdown_ref and model_type_dropdown_ref.current
             else settings.train_def_model)
    sel_norm = mfc.normalize_model_name(model)
    trainer = (trainer_dropdown_ref.current.value
               if trainer_dropdown_ref and trainer_dropdown_ref.current else None)
    uses_musubi = (trainer == "musubi")

    show.update(mfc.get_complete_field_visibility(sel_norm, trainer))
    show["exclude_blocks"] = not bool(show.get("exclude_modules", False))

    if sel_norm == "sdxl" or (uses_musubi and sel_norm != "_wan22"):
        show["model_path"] = True
    if sel_norm == "_wan22" and uses_musubi:
        show["load_text_encoder_in_8bit"] = True
        show["text_encoder_path"] = True
    if sel_norm == "_wan22":
        show["wan_mode"] = True
        show["wan_task"] = True
    if uses_musubi:
        for n in ("dtype", "transformer_dtype", "timestep_sm"):
            show[n] = False
        for n in ("mixed_precision_mode", "fp8_base", "fp8_scaled", "attn_chunking"):
            show[n] = True

    # Dependent-state rules (previously scattered across sync_* helpers)
    def _v(ref, d=None):
        cur = ref.current if ref else None
        return cur.value if cur is not None else d

    t_type = _v(t_type_dropdown_ref, "none")
    h3 = _v(h3_training_mode_dropdown_ref)
    ltx = _v(ltx_mode_dropdown_ref)
    slider_on = t_type == "slider"
    for n in ("sample_slider_range", "i2v_type", "sample_each"):
        show[n] = bool(show.get(n)) and slider_on
    prompt_sliders = h3 in ("txt_slider", "visual_slider") and bool(show.get("target_class"))
    for n in ("target_class", "latent_FHW", "positive", "negative"):
        show[n] = bool(show.get(n)) and prompt_sliders
    vs_slider = h3 == "visual_slider" and bool(show.get("target_class"))
    for n in ("g_strength", "cond_extp", "img_dir_scale"):
        show[n] = vs_slider
    for n, cref in (
        ("blank_preservation_args", blank_preservation_checkbox_ref),
        ("dop_args", dop_checkbox_ref),
        ("prior_divergence_args", prior_divergence_checkbox_ref),
        ("self_flow_args", self_flow_checkbox_ref),
        ("cts_lambda_args", cts_lambda_checkbox_ref),
        ("forward_xm_args", forward_xm_checkbox_ref),
        ("crepa_mode", crepa_checkbox_ref),
        ("crepa_args", crepa_checkbox_ref),
    ):
        show[n] = bool(_v(cref, False))
    show["factor"] = _v(adapter_dropdown_ref) == "lokr"
    show["ref_downscale"] = t_type == "ic_lora"
    show["audio_lr_rate"] = ltx == "av"
    for n in ("rank", "alpha", "network_dropout", "caption_dropout_rate",
              "first_frame_conditioning_p_ltx2"):
        hide = (n in ("network_dropout", "caption_dropout_rate",
                      "first_frame_conditioning_p_ltx2")
                and sel_norm in ("wan", "wan22"))
        show[n] = uses_musubi and not hide
    for n in ("a_rank", "a_dtype", "blocks_swap", "disable_bsfe"):
        show[n] = not uses_musubi
    show["__musubi_section__"] = uses_musubi
    show["__std_training__"] = not uses_musubi
    show["__std_eval__"] = not uses_musubi
    show["__row_model_path__"] = (bool(show.get("model_path"))
                                  or bool(show.get("adapter_path")))

    # Optimizer-dependent fields. Automagic3 shares min_lr/max_lr/
    # clip_threshold with v1 but not the v1-only lr_bump / parameter-swapping
    # knobs, and adds polarity_history/fused.
    opt_sel = (optimizer_type_dropdown_ref.current.value
               if optimizer_type_dropdown_ref and optimizer_type_dropdown_ref.current
               else None)
    if hasattr(opt_sel, 'key'):
        opt_sel = opt_sel.key
    opt_key = ofc.get_optimizer_key(ofc.normalize_optimizer_name(opt_sel))
    is_automagic3 = (opt_key == 'automagic3')
    show["lr_bump"] = not is_automagic3
    show["do_paramiter_swapping"] = not is_automagic3
    show["paramiter_swapping_factor"] = not is_automagic3
    # NOTE: polarity_history/fused must NOT be keyed here. Their row is shown
    # via automagic3_row_ref.visible; keying them False at build makes the row
    # empty, and apply_visibility prunes empty rows from the tree, so the
    # later row.update() would raise "Control must be added to the page first".

    show.update(_VIS_OVERRIDES)
    return show


def apply_visibility(page=None):
    """Rebuild every registered row/container from the current predicate dict."""
    show = _compute_show()
    mp = model_path_field_ref.current if model_path_field_ref else None
    ap = adapter_path_field_ref.current if adapter_path_field_ref else None
    ta = train_audio_checkbox_ref.current if train_audio_checkbox_ref else None
    # adapter shares the model_path row: widen whichever field is alone.
    # train_audio counts when the field is SHOWN (not when it is checked),
    # matching the pre-refactor rule.
    if ap is not None:
        ap.col = 6 if (show.get("model_path")
                       or show.get("train_audio")
                       or bool(ta and ta.value)) else 12
    if mp is not None:
        mp.col = 6 if show.get("adapter_path") else 12
    def _keep(c, k):
        """Keyed children follow the predicate (and shed build-time hidden);
        unkeyed children (Text/Containers toggled in place later) always stay
        in the list so their in-place visible flips still work."""
        if k is None:
            return True
        if not show.get(k, True):
            return False
        c.visible = True
        return True

    # rows first: a row whose fields are all hidden ends up empty, and an
    # empty ResponsiveRow renders as a stretched grey box on the client.
    for row, kids in _VIS_ROWS:
        new = [c for c, k in kids if _keep(c, k)]
        # only reassign when the set actually changed: the 1.x web client
        # leaves grey placeholder runs when a ResponsiveRow's controls
        # list is replaced with identical children.
        if [id(c) for c in new] != [id(c) for c in (row.controls or [])]:
            row.controls = new
    for cont, kids, via in _VIS_CONTAINERS:
        new = [c for c, k in kids
               if _keep(c, k) and not (isinstance(c, ft.ResponsiveRow)
                               and not (c.controls or []))]
        if via:
            cur = cont.content
            nxt = new[0] if len(new) == 1 else None
            if cur is not nxt:
                cont.content = nxt
        elif [id(c) for c in new] != [id(c) for c in (cont.controls or [])]:
            cont.controls = new
    # Fields nested inside a row's Column/Container (the flux2/z_image rows)
    # are not row children, so _keep never reaches them; set their visible
    # straight from the predicate.
    for c, k in _VIS_FIELDS:
        if k in show:
            c.visible = bool(show[k])
    mc = musubi_custom_section_ref.current if musubi_custom_section_ref else None
    if mc is not None:
        mc.expand = bool(show.get("__musubi_section__", True))
    if page is None:
        for row, _kids in _VIS_ROWS:
            try:
                page = row.page
                break
            except Exception:
                pass
    if page is not None:
        try:
            page.update()
        except Exception:
            pass
    return show


def set_field_overrides(mapping):
    """Force field/row keys visible (or hidden) until the next model change."""
    _VIS_OVERRIDES.update(mapping)


def clear_field_overrides():
    _VIS_OVERRIDES.clear()


def _update_field_refs_visibility(field_ref_mapping, is_visible, field_values=None):
    """Generic helper: set values on fields and force their visibility.

    Args:
        field_ref_mapping: Dict mapping field names to Ref objects
        is_visible: Boolean indicating if fields should be visible
        field_values: Optional dict mapping field names to values to set
    """
    field_values = field_values or {}
    page_obj = None
    try:
        for field_name, ref in field_ref_mapping.items():
            _VIS_OVERRIDES[field_name] = bool(is_visible)
            if ref and ref.current:
                if field_name in field_values and field_values[field_name] is not None:
                    value = field_values[field_name]
                    if isinstance(ref.current, ft.Checkbox):
                        ref.current.value = _convert_bool_value(value)
                    else:
                        ref.current.value = value
                if ref.current.page:
                    page_obj = ref.current.page
    except Exception:
        pass
    apply_visibility(page_obj)

@contextmanager
def suppress_model_defaults():
    """Disable auto-default population temporarily (e.g., when loading from existing configs)."""
    global _suppress_model_defaults
    prev = _suppress_model_defaults
    _suppress_model_defaults = True
    try:
        yield
    finally:
        _suppress_model_defaults = prev

def _should_show_field(field_name, model_name=None):
    """Determine if a field should be visible for a given model.

    Uses model_field_config.py as the single source of truth.
    Falls back to settings.train_def_model if model_name not provided.
    """
    if model_name is None:
        model_name = settings.train_def_model
    return mfc.get_field_visibility(model_name, field_name)



def _on_t_type_change(e):
    """Handle t_type dropdown change - show/hide dependent fields."""
    sync_dependent_field_visibility()


def _on_h3_mode_change(e):
    """Handle H3 mode dropdown change - show/hide txt_slider fields."""
    sync_dependent_field_visibility()


def _on_adapter_change(e):
    """Handle adapter dropdown change - show/hide factor field for lokr."""
    sync_dependent_field_visibility()


def _on_ltx_mode_change(e):
    """Handle ltx_mode dropdown change - show/hide audio_lr field for av mode."""
    if audio_lr_rate_ref and audio_lr_rate_ref.current:
        ltx_mode = e.control.value if e.control else None
        # Show audio_lr field only when ltx_mode is "av"
        should_show = ltx_mode == "av"
        audio_lr_rate_ref.current.visible = should_show
        if audio_lr_rate_ref.current.page:
            audio_lr_rate_ref.current.page.update()


def _on_8bit_te_change(e):
    """8_bit_te and nf4_te are mutually exclusive quantization modes for H3."""
    if e.control.value and nf4_te_checkbox_ref and nf4_te_checkbox_ref.current:
        nf4_te_checkbox_ref.current.value = False
        if nf4_te_checkbox_ref.current.page:
            nf4_te_checkbox_ref.current.page.update()


def _on_nf4_te_change(e):
    """8_bit_te and nf4_te are mutually exclusive quantization modes for H3."""
    if e.control.value and load_text_encoder_in_8bit_checkbox_ref and load_text_encoder_in_8bit_checkbox_ref.current:
        load_text_encoder_in_8bit_checkbox_ref.current.value = False
        if load_text_encoder_in_8bit_checkbox_ref.current.page:
            load_text_encoder_in_8bit_checkbox_ref.current.page.update()


def sync_dependent_field_visibility():
    """Stock prompt swap on slider-mode change, then rebuild visibility.

    Called from: on_change handlers, model type changes, and after TOML load.
    Visibility itself lives in _compute_show/apply_visibility.
    """
    try:
        h3_mode = (h3_training_mode_dropdown_ref.current.value
                   if h3_training_mode_dropdown_ref and h3_training_mode_dropdown_ref.current
                   else None)
        # The boxes are prefilled with the txt_slider stock prompts; in
        # visual_slider mode an untouched box must read as "no descriptor"
        # (image-only axis), so the stock texts are swapped for empty on
        # switch and restored when going back to txt_slider.
        for stock_ref, stock_value in ((positive_field_ref, "a very sunny scene"),
                                       (negative_field_ref, "a very foggy scene")):
            if not (stock_ref and stock_ref.current):
                continue
            current_value = str(stock_ref.current.value or "").strip()
            if h3_mode == "visual_slider" and current_value == stock_value:
                stock_ref.current.value = ""
            elif h3_mode == "txt_slider" and not current_value:
                stock_ref.current.value = stock_value
    except Exception:
        pass
    apply_visibility()


def update_wan_fields_visibility(is_wan22: bool, min_t_value=None, max_t_value=None):
    """Update visibility and values of min_t and max_t fields from external calls"""
    field_refs = {
        "min_t": min_t_field_ref,
        "max_t": max_t_field_ref,
    }
    field_values = {}
    if min_t_value is not None:
        field_values["min_t"] = str(min_t_value)
    if max_t_value is not None:
        field_values["max_t"] = str(max_t_value)

    _update_field_refs_visibility(field_refs, is_wan22, field_values)

def update_auraflow_fields_visibility(is_auraflow: bool, max_sequence_length_value=None):
    """Update visibility and value of max_sequence_length for auraflow from external calls"""
    field_refs = {"max_seq_len": max_seq_len_field_ref}
    field_values = {}
    if max_sequence_length_value is not None:
        field_values["max_seq_len"] = str(max_sequence_length_value)

    _update_field_refs_visibility(field_refs, is_auraflow, field_values)

def update_chroma_fields_visibility(is_chroma: bool, flux_shift_value=None):
    """Update visibility and value of flux_shift for chroma from external calls"""
    field_refs = {"flux_shift": flux_shift_checkbox_ref}
    field_values = {}
    if flux_shift_value is not None:
        field_values["flux_shift"] = flux_shift_value

    _update_field_refs_visibility(field_refs, is_chroma, field_values)

def update_flux_fields_visibility(is_flux: bool, flux_shift_value=None, bypass_g_emb_value=None):
    """Update visibility and values of flux-specific fields (flux_shift, bypass_g_emb)."""
    field_refs = {
        "flux_shift": flux_shift_checkbox_ref,
        "bypass_g_emb": bypass_g_emb_checkbox_ref,
    }
    field_values = {}
    if flux_shift_value is not None:
        field_values["flux_shift"] = flux_shift_value
    if bypass_g_emb_value is not None:
        field_values["bypass_g_emb"] = bypass_g_emb_value

    _update_field_refs_visibility(field_refs, is_flux, field_values)

def update_lumina_fields_visibility(is_lumina: bool, lumina_shift_value=None):
    """Update visibility and value of lumina_shift for lumina/lumina_2 from external calls"""
    field_refs = {"lumina_shift": lumina_shift_checkbox_ref}
    field_values = {}
    if lumina_shift_value is not None:
        field_values["lumina_shift"] = lumina_shift_value

    _update_field_refs_visibility(field_refs, is_lumina, field_values)

def update_anima_fields_visibility(is_anima: bool, llm_adapter_lr_value=None):
    """Update visibility and value of llm_adapter_lr for anima from external calls"""
    field_refs = {"llm_adapter_lr": llm_adapter_lr_field_ref}
    field_values = {}
    if llm_adapter_lr_value is not None:
        field_values["llm_adapter_lr"] = str(llm_adapter_lr_value)

    _update_field_refs_visibility(field_refs, is_anima, field_values)

def update_sdxl_fields_visibility(
    is_sdxl: bool,
    v_pred_value=None,
    d_est_loss_value=None,
    min_snr_gamma_value=None,
    unet_lr_value=None,
    te1_lr_value=None,
    te2_lr_value=None,
    model_path_value=None,
    is_ltx2=False,  # For model_path visibility (shared by SDXL and LTX2/Musubi models)
):
    """Update visibility and values for SDXL-specific fields."""
    field_refs = {
        "v_pred": v_pred_checkbox_ref,
        "d_est_loss": d_est_loss_checkbox_ref,
        "min_snr_gamma": min_snr_gamma_field_ref,
        "unet_lr": unet_lr_field_ref,
        "te1_lr": te1_lr_field_ref,
        "te2_lr": te2_lr_field_ref,
        "model_path": model_path_field_ref,
    }
    field_values = {}
    if v_pred_value is not None:
        field_values["v_pred"] = v_pred_value
    if d_est_loss_value is not None:
        field_values["d_est_loss"] = d_est_loss_value
    if min_snr_gamma_value is not None:
        field_values["min_snr_gamma"] = str(min_snr_gamma_value)
    if unet_lr_value is not None:
        field_values["unet_lr"] = str(unet_lr_value)
    if te1_lr_value is not None:
        field_values["te1_lr"] = str(te1_lr_value)
    if te2_lr_value is not None:
        field_values["te2_lr"] = str(te2_lr_value)
    if model_path_value is not None:
        field_values["model_path"] = str(model_path_value)

    # model_path field is used by both SDXL and LTX2/Musubi models, so handle special case
    page_obj = None
    try:
        for field_name, ref in field_refs.items():
            if ref and ref.current:
                if field_name == "model_path":
                    ref.current.visible = (is_sdxl or is_ltx2)
                else:
                    ref.current.visible = is_sdxl

                # Set value if provided
                if field_name in field_values and field_values[field_name] is not None:
                    value = field_values[field_name]
                    # Handle checkboxes
                    if isinstance(ref.current, ft.Checkbox):
                        ref.current.value = _convert_bool_value(value)
                    else:
                        ref.current.value = value
                # Keep track of last valid page for batch update
                if ref.current.page:
                    page_obj = ref.current.page
    except Exception:
        pass

    # Update page once at the end
    if page_obj:
        try:
            page_obj.update()
        except Exception:
            pass

def update_wan22_ckpt_visibility(is_wan22: bool, ckpt_value=None):
    """Update visibility and value for wan22 ckpt_path field."""
    field_refs = {"ckpt_path": ckpt_path_field_ref}
    field_values = {}
    if ckpt_value is not None:
        field_values["ckpt_path"] = str(ckpt_value)

    _update_field_refs_visibility(field_refs, is_wan22, field_values)

def update_longcat_ckpt_visibility(is_longcat: bool, ckpt_value=None):
    """Update visibility and value for longcat ckpt_path field."""
    field_refs = {"ckpt_path": ckpt_path_field_ref}
    field_values = {}
    if ckpt_value is not None:
        field_values["ckpt_path"] = str(ckpt_value)

    _update_field_refs_visibility(field_refs, is_longcat, field_values)

def update_z_image_fields_visibility(is_z_image: bool, diffusion_model_value=None, vae_value=None, text_encoders_value=None, merge_adapters_value=None):
    """Update visibility and values for z_image specific fields."""
    field_refs = {
        "z_image_diffusion_model": z_image_diffusion_model_field_ref,
        "z_image_vae": z_image_vae_field_ref,
        "z_image_text_encoders": z_image_text_encoders_field_ref,
        "z_image_merge_adapters": z_image_merge_adapters_field_ref,
    }
    field_values = {}
    if diffusion_model_value is not None:
        field_values["z_image_diffusion_model"] = str(diffusion_model_value)
    if vae_value is not None:
        field_values["z_image_vae"] = str(vae_value)
    if text_encoders_value is not None:
        field_values["z_image_text_encoders"] = str(text_encoders_value)
    if merge_adapters_value is not None:
        field_values["z_image_merge_adapters"] = str(merge_adapters_value)

    _update_field_refs_visibility(field_refs, is_z_image, field_values)

    # Also update the row visibility
    if z_image_row_ref and z_image_row_ref.current:
        z_image_row_ref.current.visible = is_z_image
        if z_image_row_ref.current.page:
            z_image_row_ref.current.update()

def update_flux2_fields_visibility(is_flux2: bool, diffusion_model_value=None, vae_value=None, text_encoders_value=None, shift_value=None):
    """Update visibility and values for flux2 specific fields."""
    field_refs = {
        "diffusion_model": flux2_diffusion_model_field_ref,
        "vae": flux2_vae_field_ref,
        "text_encoders": flux2_text_encoders_field_ref,
        "shift": flux2_shift_field_ref,
    }
    field_values = {}
    if diffusion_model_value is not None:
        field_values["diffusion_model"] = str(diffusion_model_value)
    if vae_value is not None:
        field_values["vae"] = str(vae_value)
    if text_encoders_value is not None:
        field_values["text_encoders"] = str(text_encoders_value)
    if shift_value is not None:
        field_values["shift"] = str(shift_value)

    _update_field_refs_visibility(field_refs, is_flux2, field_values)

    # Also update the row visibility
    if flux2_row_ref and flux2_row_ref.current:
        flux2_row_ref.current.visible = is_flux2
        if flux2_row_ref.current.page:
            flux2_row_ref.current.update()

def update_musubi_fields_visibility(
    is_musubi: bool,
    ltx_mode_value=None,
    separate_audio_buckets_value=None,
    gradient_checkpointing_value=None,
    t_type_value=None
):
    """Update visibility and values for Musubi-specific fields."""
    field_refs = {
        "ltx_mode": ltx_mode_dropdown_ref,
        "separate_audio_buckets": separate_audio_buckets_checkbox_ref,
        "gradient_checkpointing": gradient_checkpointing_checkbox_ref,
        "8_bit_te": load_text_encoder_in_8bit_checkbox_ref,
        "nf4_te": nf4_te_checkbox_ref,
        "t_type": t_type_dropdown_ref,
        "flash_attn": flash_attn_checkbox_ref,
        "use_mask": use_mask_checkbox_ref,
    }
    field_values = {}
    if ltx_mode_value is not None:
        field_values["ltx_mode"] = ltx_mode_value
    if separate_audio_buckets_value is not None:
        field_values["separate_audio_buckets"] = separate_audio_buckets_value
    if gradient_checkpointing_value is not None:
        field_values["gradient_checkpointing"] = gradient_checkpointing_value
    if t_type_value is not None:
        field_values["t_type"] = t_type_value

    _update_field_refs_visibility(field_refs, is_musubi, field_values)

    # separate_audio_buckets is always visible for musubi (ignored if ltx_mode is not 'av')
    try:
        if separate_audio_buckets_checkbox_ref and separate_audio_buckets_checkbox_ref.current:
            separate_audio_buckets_checkbox_ref.current.visible = is_musubi
            if separate_audio_buckets_checkbox_ref.current.page:
                separate_audio_buckets_checkbox_ref.current.page.update()
    except Exception:
        pass


def on_optimizer_type_change(e, from_toml_load=False):
    """Handle optimizer type dropdown changes.

    Args:
        e: Event object
        from_toml_load: If True, skip value updates (values already loaded from TOML)
    """
    if not e.control or not e.data:
        return

    optimizer_type = e.data

    # Explicitly update the dropdown's value to ensure it's set correctly
    if e.control and hasattr(e.control, 'value'):
        e.control.value = optimizer_type

    show_prodigy = ofc.get_field_visibility(optimizer_type)
    prodigy_row = prodigy_row_ref.current

    if prodigy_row:
        prodigy_row.visible = show_prodigy
        prodigy_row.update()

    show_automagic = ofc.get_automagic_visibility(optimizer_type)
    show_automagic3 = ofc.get_automagic3_visibility(optimizer_type)
    automagic_row = automagic_row_ref.current

    if automagic_row:
        automagic_row.visible = show_automagic
        automagic_row.update()

    automagic3_row = automagic3_row_ref.current
    if automagic3_row:
        automagic3_row.visible = show_automagic3
        try:
            automagic3_row.update()
        except RuntimeError:
            # Row not mounted yet (e.g. handler fired during config load).
            pass

    # Rebuild row/field visibility so Automagic3 hides the v1-only knobs
    # (lr_bump / parameter swapping) and shows polarity_history/fused.
    try:
        apply_visibility()
    except Exception:
        pass

    # Only update field values when user manually changes dropdown,
    # NOT when loading from TOML (values already set correctly)
    if from_toml_load:
        return

    # Update field values based on optimizer config defaults
    # Only update if field is still at initial UI default (not modified by user or TOML)
    def _update_if_at_default(ref, default_val, initial_defaults):
        if ref and ref.current:
            current = ref.current.value
            # Only update if current value is one of the initial UI defaults
            if str(current) in initial_defaults:
                ref.current.value = str(default_val)
                ref.current.update()

    # Initial UI defaults (what the UI shows before any changes)
    initial_lr_defaults = {"2e-5", "1.0", "", "None"}
    initial_betas_defaults = {"[0.9, 0.99]", "", "None"}
    initial_wd_defaults = {"0.01", "0.0", "", "None"}
    initial_eps_defaults = {"1e-8", "[1e-30, 0.001]", "", "None"}

    initial_prodigy_defaults = {"None", "", "1e-6", "1.0", "0.0"}
    initial_automagic_defaults = {"1e-7", "1e-8", "1e-3", "1e-6", "1.0", "False", "0.1", "", "None"}
    initial_automagic3_defaults = {"1e-7", "1e-8", "1e-3", "1.0", "8", "False", "", "None"}

    # Update standard fields only if at initial default
    _update_if_at_default(lr_field_ref, ofc.get_standard_field_default(optimizer_type, "lr"), initial_lr_defaults)
    _update_if_at_default(betas_field_ref, ofc.get_standard_field_default(optimizer_type, "betas"), initial_betas_defaults)
    _update_if_at_default(weight_decay_field_ref, ofc.get_standard_field_default(optimizer_type, "weight_decay"), initial_wd_defaults)
    _update_if_at_default(eps_field_ref, ofc.get_standard_field_default(optimizer_type, "eps"), initial_eps_defaults)

    # Update prodigy fields if prodigy is selected and at initial default
    if show_prodigy:
        _update_if_at_default(beta3_field_ref, ofc.get_prodigy_field_default(optimizer_type, "beta3"), initial_prodigy_defaults)
        _update_if_at_default(d0_field_ref, ofc.get_prodigy_field_default(optimizer_type, "d0"), initial_prodigy_defaults)
        _update_if_at_default(d_coef_field_ref, ofc.get_prodigy_field_default(optimizer_type, "d_coef"), initial_prodigy_defaults)
        _update_if_at_default(schedulefree_c_field_ref, ofc.get_prodigy_field_default(optimizer_type, "schedulefree_c"), initial_prodigy_defaults)

    # Update automagic fields if automagic is selected and at initial default
    if show_automagic:
        _update_if_at_default(min_lr_field_ref, ofc.get_automagic_field_default(optimizer_type, "min_lr"), initial_automagic_defaults)
        _update_if_at_default(max_lr_field_ref, ofc.get_automagic_field_default(optimizer_type, "max_lr"), initial_automagic_defaults)
        _update_if_at_default(lr_bump_field_ref, ofc.get_automagic_field_default(optimizer_type, "lr_bump"), initial_automagic_defaults)
        _update_if_at_default(clip_threshold_field_ref, ofc.get_automagic_field_default(optimizer_type, "clip_threshold"), initial_automagic_defaults)
        # Checkbox needs special handling
        if do_paramiter_swapping_field_ref and do_paramiter_swapping_field_ref.current:
            current = do_paramiter_swapping_field_ref.current.value
            if current in [False, None] or str(current) in initial_automagic_defaults:
                default_val = ofc.get_automagic_field_default(optimizer_type, "do_paramiter_swapping")
                do_paramiter_swapping_field_ref.current.value = _convert_bool_value(default_val)
                do_paramiter_swapping_field_ref.current.update()
        _update_if_at_default(paramiter_swapping_factor_field_ref, ofc.get_automagic_field_default(optimizer_type, "paramiter_swapping_factor"), initial_automagic_defaults)

    # Automagic3-specific fields
    if show_automagic3:
        _update_if_at_default(min_lr_field_ref, ofc.get_automagic3_field_default(optimizer_type, "min_lr"), initial_automagic3_defaults)
        _update_if_at_default(max_lr_field_ref, ofc.get_automagic3_field_default(optimizer_type, "max_lr"), initial_automagic3_defaults)
        _update_if_at_default(clip_threshold_field_ref, ofc.get_automagic3_field_default(optimizer_type, "clip_threshold"), initial_automagic3_defaults)
        _update_if_at_default(polarity_history_field_ref, ofc.get_automagic3_field_default(optimizer_type, "polarity_history"), initial_automagic3_defaults)
        if fused_checkbox_ref and fused_checkbox_ref.current:
            current = fused_checkbox_ref.current.value
            if current in [False, None] or str(current) in initial_automagic3_defaults:
                fused_checkbox_ref.current.value = _convert_bool_value(
                    ofc.get_automagic3_field_default(optimizer_type, "fused"))
                fused_checkbox_ref.current.update()

    page = e.control.page if hasattr(e.control, 'page') else None
    if page:
        page.update()
