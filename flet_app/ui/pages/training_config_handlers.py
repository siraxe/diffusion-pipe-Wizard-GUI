"""Model/trainer change handlers for the training config page."""
import asyncio

from .training_config_state import *  # noqa: F401,F403
from .training_config_state import _convert_bool_value
from . import training_config_state as _st

# Dataset blocks wired by the section builder (used by on_model_type_change).
DATASET_BLOCKS = []


def set_dataset_blocks(blocks):
    global DATASET_BLOCKS
    DATASET_BLOCKS = list(blocks)


# --- Type-to-search on the Model Type dropdown ---
# The client only rewrites the field's text through a value change, so on
# focus we stash the current selection, set value=None (which blanks the
# field), and on blur restore it if no new selection was made. Result: the
# first keystroke after opening starts a fresh search instead of appending
# to the selected label.
_model_type_pre_focus_value = {"v": None}


def on_model_type_focus(e):
    """Blank the field when it gains focus so typing replaces it."""
    ctl = e.control
    if ctl.value is not None:
        _model_type_pre_focus_value["v"] = ctl.value
    ctl.value = None


def on_model_type_blur(e):
    """Restore the previous selection when focus is lost without a pick.

    Deferred a beat: picking a menu item fires blur just before its select
    event, so restoring immediately would overwrite the pick. If the value
    is still None after the delay, nothing was picked and we restore.
    """
    ctl = e.control
    if ctl.value is None:
        pg = e.page or ctl.page
        if pg is not None:
            pg.run_task(_model_type_restore_after_blur, ctl, _model_type_pre_focus_value["v"])


async def _model_type_restore_after_blur(ctl: ft.Dropdown, prev):
    await asyncio.sleep(0.15)
    if ctl.value is None:
        ctl.value = prev
        ctl.update()

def _safe_set_value(ref, value):
    """Helper to safely set a Ref's value with minimal try/except clutter."""
    if ref and ref.current and value is not None:
        try:
            ref.current.value = value
            if ref.current.page:
                ref.current.update()
        except Exception:
            pass

def _apply_model_defaults(model_config):
    """Apply default values from model config to field refs."""
    defaults = model_config.get("defaults", {})

    # Comprehensive mapping of all available field refs
    field_mapping = {
        # Path fields
        "model_path": model_path_field_ref,
        "adapter_path": adapter_path_field_ref,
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
        # Text fields
        "min_t": min_t_field_ref,
        "max_t": max_t_field_ref,
        "max_seq_len": max_seq_len_field_ref,
        "min_snr_gamma": min_snr_gamma_field_ref,
        "unet_lr": unet_lr_field_ref,
        "te1_lr": te1_lr_field_ref,
        "te2_lr": te2_lr_field_ref,
        "llm_adapter_lr": llm_adapter_lr_field_ref,
        "max_llama3_seq_len": max_llama3_seq_len_field_ref,
        # Musubi-specific fields
        "h3_training_mode": h3_training_mode_dropdown_ref,
        "h3_target": h3_target_dropdown_ref,
        "target_class": target_class_field_ref,
        "latent_FHW": latent_fhw_field_ref,
        "positive": positive_field_ref,
        "negative": negative_field_ref,
        "target_fps": target_fps_field_ref,
        "sample_slider_range": sample_slider_range_field_ref,
        "i2v_type": i2v_type_dropdown_ref,
        "sample_each": sample_each_field_ref,
        # Musubi-specific adapter fields
        "rank": rank_field_ref,
        "alpha": alpha_field_ref,
        "factor": factor_field_ref,
        "network_dropout": network_dropout_field_ref,
        "caption_dropout_rate": caption_dropout_rate_field_ref,
        "first_frame_conditioning_p_ltx2": first_frame_conditioning_p_ltx2_field_ref,
        "ref_downscale": reference_downscale_field_ref,
        # Model-specific fields
        "z_image_diffusion_model": z_image_diffusion_model_field_ref,
        "z_image_vae": z_image_vae_field_ref,
        "z_image_text_encoders": z_image_text_encoders_field_ref,
        "z_image_merge_adapters": z_image_merge_adapters_field_ref,
        "diffusion_model": flux2_diffusion_model_field_ref,
        "vae": flux2_vae_field_ref,
        "text_encoders": flux2_text_encoders_field_ref,
        "shift": flux2_shift_field_ref,
        "sigmoid_scale": sigmoid_scale_field_ref,
        "text_length": text_length_field_ref,
        "control_noise": control_noise_field_ref,
        "paired_shift": paired_shift_field_ref,
        "image_shift": image_shift_field_ref,
        "cfg": cfg_field_ref,
    }

    # Boolean field mapping
    bool_field_mapping = {
        "flux_shift": flux_shift_checkbox_ref,
        "lumina_shift": lumina_shift_checkbox_ref,
        "bypass_g_emb": bypass_g_emb_checkbox_ref,
        "v_pred": v_pred_checkbox_ref,
        "d_est_loss": d_est_loss_checkbox_ref,
        "float8_e5m2": float8_e5m2_checkbox_ref,
        "longcat_float8": longcat_float8_checkbox_ref,
        "hidream_4bit": hidream_4bit_checkbox_ref,
        "hidream_tdtype": hidream_tdtype_checkbox_ref,
        # Z-image specific
        "z_image_diffusion_model_dtype_fp8": z_image_diffusion_model_dtype_checkbox_ref,
        "attn_chunking": attn_chunking_checkbox_ref,
        # Ideogram 4.6 training options
        "include_adaln": include_adaln_checkbox_ref,
        "approx_shift": approx_shift_checkbox_ref,
        # LTX2 specific - t_type dropdown handles slider/ic_lora/vace_lora selection
        "flash_attn": flash_attn_checkbox_ref,
        "use_mask": use_mask_checkbox_ref,
        # MiniMax H3 (diffusion-pipe) audio training toggle (bool map only -
        # field_mapping stringifies, which flet 1.x rejects for Checkbox.value)
        "train_audio": train_audio_checkbox_ref,
        # Preservation & regularization args
        "blank_preservation_args": blank_preservation_args_field_ref,
        "dop_args": dop_args_field_ref,
        "prior_divergence_args": prior_divergence_args_field_ref,
        # CREPA
        "crepa_mode": crepa_mode_dropdown_ref,
        "crepa_args": crepa_args_field_ref,
        # self_flow and cts_lambda
        "self_flow_args": self_flow_args_field_ref,
        "cts_lambda_args": cts_lambda_args_field_ref,
        "forward_xm_args": forward_xm_args_field_ref,
    }

    try:
        for field_name, value in defaults.items():
            if field_name in field_mapping:
                ref = field_mapping[field_name]
                if ref and ref.current:
                    # Only set default if field is empty
                    current_val = ref.current.value
                    is_empty = not current_val or (isinstance(current_val, str) and current_val.strip() == '')
                    if is_empty:
                        ref.current.value = str(value) if value is not None else ""
            elif field_name in bool_field_mapping:
                ref = bool_field_mapping[field_name]
                if ref and ref.current:
                    ref.current.value = _convert_bool_value(value)
    except Exception:
        pass

def on_trainer_change(e):
    """Handle trainer dropdown change to filter model type options"""
    trainer = trainer_dropdown_ref.current.value if trainer_dropdown_ref.current else None
    if not trainer or not model_type_dropdown_ref.current:
        return

    if trainer == "musubi":
        # Show ltx-video-2 and _wan22 models for musubi trainer
        musubi_models = {k: v for k, v in settings.dpipe_model_dict.items()
                      if "ltx-video-2" in k.lower()}
        # Add _wan22 as a separate entry for musubi trainer
        musubi_models["_wan22"] = "_wan22"
        # Add minimaxH3 as a separate entry for musubi trainer
        musubi_models["minimaxH3"] = "minimaxH3"
        if musubi_models:
            # Update options to show only musubi models
            model_type_dropdown_ref.current.options = [
                ft.dropdown.Option(key=k, text=v) for k, v in musubi_models.items()
            ]
            # Preserve current value if valid for musubi, otherwise select first
            current_model = model_type_dropdown_ref.current.value
            if current_model and current_model in musubi_models:
                model_type_dropdown_ref.current.value = current_model
            else:
                model_type_dropdown_ref.current.value = list(musubi_models.keys())[0]
            # Trigger model type change to update UI
            if getattr(model_type_dropdown_ref.current, "on_select", None) or getattr(model_type_dropdown_ref.current, "on_change", None):
                (getattr(model_type_dropdown_ref.current, "on_select", None) or model_type_dropdown_ref.current.on_change)(e)
    else:  # diffusion-pipe
        # Show all models except ltx-video-2, _wan22, and minimaxH3 (those are musubi-only)
        dpipe_models = {k: v for k, v in settings.dpipe_model_dict.items()
                      if "ltx-video-2" not in k.lower() and k != "_wan22" and k != "minimaxH3"}
        # Update options to show diffusion-pipe models
        model_type_dropdown_ref.current.options = [
            ft.dropdown.Option(key=k, text=v) for k, v in dpipe_models.items()
        ]
        # Preserve current value if valid for diffusion-pipe, otherwise select first
        current_model = model_type_dropdown_ref.current.value
        if current_model and current_model in dpipe_models:
            model_type_dropdown_ref.current.value = current_model
        else:
            model_type_dropdown_ref.current.value = list(dpipe_models.keys())[0]
        # Trigger model type change to update UI
        if getattr(model_type_dropdown_ref.current, "on_select", None) or getattr(model_type_dropdown_ref.current, "on_change", None):
            (getattr(model_type_dropdown_ref.current, "on_select", None) or model_type_dropdown_ref.current.on_change)(e)

    if model_type_dropdown_ref.current.page:
        model_type_dropdown_ref.current.update()

def on_model_type_change(e, from_toml_load=False):
    """Handle model type dropdown change to show/hide model-specific fields

    Args:
        e: Event object
        from_toml_load: If True, skip value updates (values already loaded from TOML)
    """
    sel = model_type_dropdown_ref.current.value if model_type_dropdown_ref.current else None
    if not sel:
        return
    clear_field_overrides()

    # Determine UI mode based on trainer (trainer takes precedence).
    # Needed early: MiniMax H3 exists for both trainers (musubi "minimaxH3"
    # vs diffusion-pipe "minimax_h3") and the trainer picks the right config.
    trainer = trainer_dropdown_ref.current.value if trainer_dropdown_ref.current else None
    uses_musubi_ui = (trainer == "musubi")

    # 1. Normalize and Prep
    sel_norm = mfc.normalize_model_name(sel)
    model_key = mfc.get_model_key(sel_norm, trainer)
    skip_defaults = _st._suppress_model_defaults or from_toml_load

    # 2-3. Visibility (fields, rows, sections) is rebuilt by
    # apply_visibility() at the end of this handler.

    # 4. Reset Paths and Fields (Clears incompatible fields) - MUST happen BEFORE applying defaults
    if not skip_defaults:
        field_refs_to_reset = {
            "diffusers_path": diffusers_path_field_ref,
            "transformer_path": transformer_path_field_ref,
            "transformer_path_full": transformer_path_full_ref,
            "llm_path": llm_path_field_ref,
            "text_encoder_path": text_encoder_path_field_ref,
            "vae_path": vae_path_field_ref,
        "vae_audio_path": vae_audio_path_field_ref,
        "tokenizer_path": tokenizer_path_field_ref,
            "ckpt_path": ckpt_path_field_ref,
            "clip_path": clip_path_field_ref,
            "llama3_path": llama3_path_field_ref,
            "max_llama3_seq_len": max_llama3_seq_len_field_ref,
            "byt5_path": byt5_path_field_ref,
            "single_file_path": single_file_path_field_ref,
            "first_frame_conditioning_p": first_frame_conditioning_p_field_ref,
            "t5_path": t5_path_field_ref,
            "model_path": model_path_field_ref,
            "adapter_path": adapter_path_field_ref,
            "exclude_blocks": exclude_blocks_field_ref,
            "llm_adapter_lr": llm_adapter_lr_field_ref,
            "hidream_4bit": hidream_4bit_checkbox_ref,
            "hidream_tdtype": hidream_tdtype_checkbox_ref,
            # Musubi-specific adapter fields
            "rank": rank_field_ref,
            "alpha": alpha_field_ref,
            "network_dropout": network_dropout_field_ref,
            "first_frame_conditioning_p_ltx2": first_frame_conditioning_p_ltx2_field_ref,
            # Flux2-specific fields
            "diffusion_model": flux2_diffusion_model_field_ref,
            "vae": flux2_vae_field_ref,
            "text_encoders": flux2_text_encoders_field_ref,
            "shift": flux2_shift_field_ref,
            "text_length": text_length_field_ref,
            "control_noise": control_noise_field_ref,
            "paired_shift": paired_shift_field_ref,
            "image_shift": image_shift_field_ref,
            "cfg": cfg_field_ref,
            # Z_image-specific fields
            "z_image_diffusion_model": z_image_diffusion_model_field_ref,
            "z_image_vae": z_image_vae_field_ref,
            "z_image_text_encoders": z_image_text_encoders_field_ref,
            "z_image_merge_adapters": z_image_merge_adapters_field_ref,
            # Ideogram 4.6 training options
            "include_adaln": include_adaln_checkbox_ref,
            "approx_shift": approx_shift_checkbox_ref,
        }
        mfc.reset_all_model_fields(field_refs_to_reset)

    # 5. Apply Defaults (Values)
    if model_key and mfc.MODEL_CONFIG.get(model_key) and not skip_defaults:
        _apply_model_defaults(mfc.MODEL_CONFIG[model_key])

    # 6. Apply Dropdown Defaults (Timestep / Dtype)
    if not skip_defaults:
        _safe_set_value(timestep_sm_dropdown_ref, mfc.get_timestep_sm_default(sel_norm, trainer))
        _safe_set_value(transformer_dtype_dropdown_ref, mfc.get_transformer_dtype_default(sel_norm, trainer))

    # 6.5. Apply Musubi-specific precision defaults (for all musubi trainer types)
    if uses_musubi_ui and not skip_defaults:
        _safe_set_value(mixed_precision_mode_dropdown_ref, "bf16")
        _safe_set_value(fp8_base_checkbox_ref, True)
        _safe_set_value(fp8_scaled_checkbox_ref, True)
        _safe_set_value(attn_chunking_checkbox_ref, False)

    # 7. Handle model-specific defaults not yet in config (model-specific field overrides)
    # Note: Most defaults are now in model_field_config.py and applied in step 5

    # 8. Dynamic Row Visibility (handled earlier)

    # 9-10. Section and adapter-field visibility is rebuilt by
    # apply_visibility() at the end of this handler.

    # 11. Show/hide frame_extraction dropdowns for dataset blocks (only for Musubi trainer)
    try:
        for ds_block in DATASET_BLOCKS:
            if hasattr(ds_block, 'set_frame_extraction_visible'):
                ds_block.set_frame_extraction_visible(uses_musubi_ui)
    except Exception:
        pass

    # 11.5. Update adapter dropdown options based on trainer type
    # For Musubi: show both "lora" and "lokr"
    # For other trainers: show only "lora"
    try:
        if adapter_dropdown_ref and adapter_dropdown_ref.current:
            if uses_musubi_ui:
                # Musubi supports both lora and lokr
                adapter_dropdown_ref.current.options = [
                    ft.DropdownOption("lora"),
                    ft.DropdownOption("lokr"),
                ]
            else:
                # diffusion-pipe models support lora and full
                adapter_dropdown_ref.current.options = [
                    ft.DropdownOption("lora"),
                    ft.DropdownOption("full"),
                ]
                # Reset to lora if currently on a musubi-only option
                if adapter_dropdown_ref.current.value == "lokr":
                    adapter_dropdown_ref.current.value = "lora"
            if adapter_dropdown_ref.current.page:
                adapter_dropdown_ref.current.update()
    except Exception:
        pass

    # 12. Sync dependent field visibility (sample_slider_range, preservation args)
    sync_dependent_field_visibility()

    # 13. Update page
    if e and getattr(e, 'page', None):
        e.page.update()

