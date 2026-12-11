import flet as ft


def _split_adapter_paths(value):
    """Split a comma-separated adapter_path UI field value into individual paths."""
    return [p.strip() for p in str(value).split(',') if p.strip()]


def append_model_specific_lines(lines, get_value, model_type: str):
    """Append model-specific [model] lines to TOML output.
    Includes optional paths and per-model parameters.
    - get_value: callable(name, default) -> value
    - model_type: normalized string value of Model Type
    """
    mt = (str(model_type) if model_type is not None else '').strip().lower()

    # Import the path expansion function
    try:
        from .config_utils import expand_model_path
    except ImportError:
        # Fallback if import fails
        def expand_model_path(path): return path

    # Optional additional model paths (expand to absolute paths)
    te_path = get_value('text_encoder_path', None)
    if te_path and str(te_path).strip():
        expanded_te_path = expand_model_path(str(te_path))
        lines.append(f"text_encoder_path   = '{expanded_te_path}'")
    vae_path = get_value('vae_path', None)
    if vae_path and str(vae_path).strip():
        expanded_vae_path = expand_model_path(str(vae_path))
        lines.append(f"vae_path   = '{expanded_vae_path}'")
    llm_path = get_value('llm_path', None)
    if llm_path and str(llm_path).strip():
        expanded_llm_path = expand_model_path(str(llm_path))
        lines.append(f"llm_path   = '{expanded_llm_path}'")
    byt5_path = get_value('byt5_path', None)
    if byt5_path and str(byt5_path).strip():
        expanded_byt5_path = expand_model_path(str(byt5_path))
        lines.append(f"byt5_path   = '{expanded_byt5_path}'")
    llama3_path = get_value('llama3_path', None)
    if llama3_path and str(llama3_path).strip():
        expanded_llama3_path = expand_model_path(str(llama3_path))
        lines.append(f"llama3_path   = '{expanded_llama3_path}'")
    clip_path = get_value('clip_path', None)
    if clip_path and str(clip_path).strip():
        expanded_clip_path = expand_model_path(str(clip_path))
        lines.append(f"clip_path   = '{expanded_clip_path}'")

    def _has(v):
        return v is not None and str(v).strip() != ''

    # wan22: save as wan in TOML, but include extras only if provided
    if mt == 'wan22':
        min_t_val = get_value('min_t', None)
        max_t_val = get_value('max_t', None)
        if _has(min_t_val):
            lines.append(f"min_t = {min_t_val}")
        if _has(max_t_val):
            lines.append(f"max_t = {max_t_val}")
        ckpt = get_value('ckpt_path', None)
        if _has(ckpt):
            expanded_ckpt_path = expand_model_path(str(ckpt))
            lines.append(f"ckpt_path = '{expanded_ckpt_path}'")
    # hunyuan-video: include ckpt_path when provided
    if mt == 'hunyuan-video':
        ckpt = get_value('ckpt_path', None)
        if _has(ckpt):
            expanded_ckpt_path = expand_model_path(str(ckpt))
            lines.append(f"ckpt_path = '{expanded_ckpt_path}'")
    # longcat: include ckpt_path when provided
    if mt == 'longcat':
        ckpt = get_value('ckpt_path', None)
        if _has(ckpt):
            expanded_ckpt_path = expand_model_path(str(ckpt))
            lines.append(f"ckpt_path = '{expanded_ckpt_path}'")

    # auraflow
    if mt == 'auraflow':
        msl = get_value('max_sequence_length', None)
        if _has(msl):
            lines.append(f"max_sequence_length = {msl}")

    # ltx-video (but not ltx-video-2 which uses the new format)
    if mt in ('ltx-video', 'ltx'):
        ffc = get_value('first_frame_conditioning_p', None)
        if _has(ffc):
            lines.append(f"first_frame_conditioning_p = {ffc}")

    # Also add checkpoint_path, diffusers_path, and single_file_path for LTX models
    if mt in ('ltx-video', 'ltx', 'ltx-video-2'):
        checkpoint_path = get_value('checkpoint_path', None)
        if checkpoint_path and str(checkpoint_path).strip():
            expanded_checkpoint_path = expand_model_path(str(checkpoint_path))
            lines.append(f"checkpoint_path = '{expanded_checkpoint_path}'")

        diffusers_path = get_value('diffusers_path', None)
        if diffusers_path and str(diffusers_path).strip():
            expanded_diffusers_path = expand_model_path(str(diffusers_path))
            lines.append(f"diffusers_path = '{expanded_diffusers_path}'")

        single_file_path = get_value('single_file_path', None)
        if single_file_path and str(single_file_path).strip():
            expanded_single_file_path = expand_model_path(str(single_file_path))
            lines.append(f"single_file_path = '{expanded_single_file_path}'")

        # Add LTX2-specific adapter targets for LoRA
        def _to_bool(val):
            if isinstance(val, bool):
                return val
            s = str(val).strip().lower()
            return s in ('1', 'true', 'yes', 'on')

        if mt == 'ltx-video-2':
            # LTX2 uses ltx_mode instead of adapter.lora_targets checkboxes
            pass

    # chroma
    if mt == 'chroma':
        fs = get_value('flux_shift', True)
        fs_bool = str(fs).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(fs, bool) else fs
        lines.append(f"flux_shift = {'true' if fs_bool else 'false'}")

    # flux
    if mt == 'flux':
        fs = get_value('flux_shift', True)
        fs_bool = str(fs).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(fs, bool) else fs
        lines.append(f"flux_shift = {'true' if fs_bool else 'false'}")
        bge = get_value('bypass_g_emb', True)
        bge_bool = str(bge).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(bge, bool) else bge
        lines.append(f"bypass_guidance_embedding = {'true' if bge_bool else 'false'}")

    # flux2 and klein variants (flux3_klein/fibo2 share the same TOML field layout)
    if mt in ('flux2', 'flux2_klein_4b', 'flux2_klein_9b', 'flux3_klein', 'flux3', 'fibo2'):
        # diffusion_model, vae, text_encoders, shift
        diffusion_model = get_value('diffusion_model', None)
        if diffusion_model and str(diffusion_model).strip():
            expanded_dm_path = expand_model_path(str(diffusion_model))
            lines.append(f"diffusion_model = '{expanded_dm_path}'")
        vae = get_value('vae', None)
        if vae and str(vae).strip():
            expanded_vae = expand_model_path(str(vae))
            lines.append(f"vae = '{expanded_vae}'")
        text_encoders = get_value('text_encoders', None)
        if text_encoders and str(text_encoders).strip():
            expanded_te = expand_model_path(str(text_encoders))
            # Save text_encoders as a list with path and type, like z_image does.
            # Flux3 uses the Qwen3-VL-4B text encoder, loaded with type = 'flux3'.
            # Fibo2 uses the same Qwen3-VL-4B file, loaded with type = 'fibo2'.
            if mt.startswith('flux3'):
                te_type = 'flux3'
            elif mt == 'fibo2':
                te_type = 'fibo2'
            else:
                te_type = 'flux2'
            lines.append(f"text_encoders = [")
            lines.append(f"    {{path = '{expanded_te}', type = '{te_type}'}}")
            lines.append(f"]")
        shift = get_value('shift', None)
        if _has(shift):
            lines.append(f"shift = {shift}")
        # Fibo2 only: optional cap on the cached text length (unset = natural length).
        if mt == 'fibo2':
            text_length = get_value('text_length', None)
            if _has(text_length):
                lines.append(f"text_length = {text_length}")

    # flux3 only: training-time conditioning jitter and paired shift of control/reference latents
    if mt in ('flux3_klein', 'flux3'):
        control_noise = get_value('control_noise', None)
        if _has(control_noise):
            lines.append(f"control_noise = {control_noise}")
        paired_shift = get_value('paired_shift', None)
        if _has(paired_shift):
            lines.append(f"paired_shift = {paired_shift}")

    # krea2
    if mt == 'krea2':
        diffusion_model = get_value('diffusion_model', None)
        if diffusion_model and str(diffusion_model).strip():
            expanded_dm_path = expand_model_path(str(diffusion_model))
            lines.append(f"diffusion_model = '{expanded_dm_path}'")
        vae = get_value('vae', None)
        if vae and str(vae).strip():
            expanded_vae = expand_model_path(str(vae))
            lines.append(f"vae = '{expanded_vae}'")
        text_encoders = get_value('text_encoders', None)
        if text_encoders and str(text_encoders).strip():
            expanded_te = expand_model_path(str(text_encoders))
            lines.append(f"text_encoders = [")
            lines.append(f"    {{path = '{expanded_te}', type = 'krea2'}}")
            lines.append(f"]")

    # qwen_image_2_1 (diffusion-pipe): ComfyUI-format files like z_image/flux2
    if mt == 'qwen_image_2_1':
        diffusion_model = get_value('diffusion_model', None)
        if diffusion_model and str(diffusion_model).strip():
            expanded_dm_path = expand_model_path(str(diffusion_model))
            lines.append(f"diffusion_model = '{expanded_dm_path}'")
        vae = get_value('vae', None)
        if vae and str(vae).strip():
            expanded_vae = expand_model_path(str(vae))
            lines.append(f"vae = '{expanded_vae}'")
        text_encoders = get_value('text_encoders', None)
        if text_encoders and str(text_encoders).strip():
            expanded_te = expand_model_path(str(text_encoders))
            lines.append(f"text_encoders = [")
            lines.append(f"    {{path = '{expanded_te}', type = 'qwen_image'}}")
            lines.append(f"]")
        # Optional training adapter (Comfy-format LoRA) merged into the base
        # weights before training. diffusion-pipe's key is merge_adapters.
        adapter_path = get_value('adapter_path', None)
        if _has(adapter_path):
            # Comma-separated value: each entry becomes its own merge_adapters
            # entry, expanded to an absolute path.
            adapters = _split_adapter_paths(adapter_path)
            if adapters:
                lines.append("merge_adapters = [" + ", ".join(
                    f"'{expand_model_path(p)}'" for p in adapters
                ) + "]")

    # moss_image (diffusion-pipe): ComfyUI-format files. The text encoder is
    # Qwen3.5-9B loaded with type = 'moss_image'.
    if mt == 'moss_image':
        diffusion_model = get_value('diffusion_model', None)
        if diffusion_model and str(diffusion_model).strip():
            expanded_dm_path = expand_model_path(str(diffusion_model))
            lines.append(f"diffusion_model = '{expanded_dm_path}'")
        vae = get_value('vae', None)
        if vae and str(vae).strip():
            expanded_vae = expand_model_path(str(vae))
            lines.append(f"vae = '{expanded_vae}'")
        text_encoders = get_value('text_encoders', None)
        if text_encoders and str(text_encoders).strip():
            expanded_te = expand_model_path(str(text_encoders))
            lines.append(f"text_encoders = [")
            lines.append(f"    {{path = '{expanded_te}', type = 'moss_image'}}")
            lines.append(f"]")
        shift = get_value('shift', None)
        if _has(shift):
            lines.append(f"shift = {shift}")

    # minimax_h3 (diffusion-pipe): ComfyUI-format files + audio VAE + cfg.
    # The audio VAE lives in the vae_audio_path UI field but is written as
    # `audio_vae` (the diffusion-pipe key). (The musubi variant is 'minimaxh3'.)
    if mt == 'minimax_h3':
        diffusion_model = get_value('diffusion_model', None)
        if diffusion_model and str(diffusion_model).strip():
            expanded_dm_path = expand_model_path(str(diffusion_model))
            lines.append(f"diffusion_model = '{expanded_dm_path}'")
        vae = get_value('vae', None)
        if vae and str(vae).strip():
            expanded_vae = expand_model_path(str(vae))
            lines.append(f"vae = '{expanded_vae}'")
        audio_vae = get_value('vae_audio_path', None)
        if _has(audio_vae):
            lines.append(f"audio_vae = '{expand_model_path(str(audio_vae))}'")
        text_encoders = get_value('text_encoders', None)
        if text_encoders and str(text_encoders).strip():
            expanded_te = expand_model_path(str(text_encoders))
            lines.append(f"text_encoders = [")
            lines.append(f"    {{path = '{expanded_te}', type = 'minimax'}}")
            lines.append(f"]")
        # Optional training adapter (Comfy-format LoRA) merged into the base
        # weights before training. diffusion-pipe's key is merge_adapters.
        adapter_path = get_value('adapter_path', None)
        if _has(adapter_path):
            # Comma-separated value: each entry becomes its own merge_adapters
            # entry, expanded to an absolute path.
            adapters = _split_adapter_paths(adapter_path)
            if adapters:
                lines.append("merge_adapters = [" + ", ".join(
                    f"'{expand_model_path(p)}'" for p in adapters
                ) + "]")
        # train_audio checkbox: when unchecked, write train_audio = false for
        # video-only training (the trainer defaults to true, so the key is
        # only written when audio training is disabled).
        train_audio = get_value('train_audio', True)
        ta_bool = train_audio if isinstance(train_audio, bool) else str(train_audio).strip().lower() in ('1', 'true', 'yes', 'on')
        if not ta_bool:
            lines.append("train_audio = false")
        shift = get_value('shift', None)
        if _has(shift):
            lines.append(f"shift = {shift}")
        image_shift = get_value('image_shift', None)
        if _has(image_shift):
            lines.append(f"image_shift = {image_shift}")
        cfg_val = get_value('cfg', None)
        if _has(cfg_val):
            if _has(adapter_path):
                # A training adapter already restores CFG-free guidance, so
                # CFG-augmented training is disabled (docs: use either this or
                # a training adapter, not both). Without the key the trainer
                # defaults cfg to 1.0.
                lines.append(f"# Training adapter in use: CFG-augmented training disabled (was cfg = {cfg_val}).")
                lines.append(f"#cfg = {cfg_val}")
            else:
                lines.append(f"# CFG-augmented training to preserve distillation. Use either this or a training adapter (not both).")
                lines.append(f"cfg = {cfg_val}")

    # minimax_h3_image (diffusion-pipe): stills-only sibling of minimax_h3.
    # ComfyUI-format files, no audio VAE, no shift/cfg (training/sampling
    # timesteps come from the checkpoint's own 6-sigma PDD grid). Optional
    # Comfy-format training adapter like qwen_image_2_1.
    if mt == 'minimax_h3_image':
        diffusion_model = get_value('diffusion_model', None)
        if diffusion_model and str(diffusion_model).strip():
            expanded_dm_path = expand_model_path(str(diffusion_model))
            lines.append(f"diffusion_model = '{expanded_dm_path}'")
        vae = get_value('vae', None)
        if vae and str(vae).strip():
            expanded_vae = expand_model_path(str(vae))
            lines.append(f"vae = '{expanded_vae}'")
        text_encoders = get_value('text_encoders', None)
        if text_encoders and str(text_encoders).strip():
            expanded_te = expand_model_path(str(text_encoders))
            lines.append(f"text_encoders = [")
            lines.append(f"    {{path = '{expanded_te}', type = 'minimax'}}")
            lines.append(f"]")
        # Optional training adapter (Comfy-format LoRA) merged into the base
        # weights before training. diffusion-pipe's key is merge_adapters.
        adapter_path = get_value('adapter_path', None)
        if _has(adapter_path):
            # Comma-separated value: each entry becomes its own merge_adapters
            # entry, expanded to an absolute path.
            adapters = _split_adapter_paths(adapter_path)
            if adapters:
                lines.append("merge_adapters = [" + ", ".join(
                    f"'{expand_model_path(p)}'" for p in adapters
                ) + "]")

    # ideogram4 (diffusion-pipe): Ideogram 4 / 4.6. ComfyUI-format files; the
    # text encoder is Qwen3-VL-8B loaded with type = 'ideogram4'. The trainer
    # detects 4.6 checkpoints (ref_latent_proj) on its own, so both versions
    # share this layout.
    if mt == 'ideogram4':
        diffusion_model = get_value('diffusion_model', None)
        if diffusion_model and str(diffusion_model).strip():
            expanded_dm_path = expand_model_path(str(diffusion_model))
            lines.append(f"diffusion_model = '{expanded_dm_path}'")
        vae = get_value('vae', None)
        if vae and str(vae).strip():
            expanded_vae = expand_model_path(str(vae))
            lines.append(f"vae = '{expanded_vae}'")
        text_encoders = get_value('text_encoders', None)
        if text_encoders and str(text_encoders).strip():
            expanded_te = expand_model_path(str(text_encoders))
            lines.append(f"text_encoders = [")
            lines.append(f"    {{path = '{expanded_te}', type = 'ideogram4'}}")
            lines.append(f"]")
        shift = get_value('shift', None)
        if _has(shift):
            lines.append(f"shift = {shift}")
        # Std of the logit-normal timestep distribution (official Ideogram 4.6
        # preset uses 2.25). Only affects timestep_sample_method = 'logit_normal'.
        sigmoid_scale = get_value('sigmoid_scale', None)
        if _has(sigmoid_scale):
            lines.append(f"sigmoid_scale = {sigmoid_scale}")
        # Whether the per-block AdaLN modulation is in the LoRA (default true),
        # and whether the official logit-normal timesteps replace shift/sigmoid_scale.
        include_adaln = get_value('include_adaln', True)
        if include_adaln is not None:
            adaln_bool = str(include_adaln).strip().lower() in ('1', 'true', 'yes', 'on') \
                if not isinstance(include_adaln, bool) else include_adaln
            lines.append(f"include_adaln = {'true' if adaln_bool else 'false'}")
        approx_shift = get_value('approx_shift', False)
        if approx_shift is not None:
            approx_bool = str(approx_shift).strip().lower() in ('1', 'true', 'yes', 'on') \
                if not isinstance(approx_shift, bool) else approx_shift
            lines.append(f"approx_shift = {'true' if approx_bool else 'false'}")
        # Optional training adapter (Comfy-format LoRA) merged into the base
        # weights before training. diffusion-pipe's key is merge_adapters.
        adapter_path = get_value('adapter_path', None)
        if _has(adapter_path):
            adapters = _split_adapter_paths(adapter_path)
            if adapters:
                lines.append("merge_adapters = [" + ", ".join(
                    f"'{expand_model_path(p)}'" for p in adapters
                ) + "]")

    # hidream
    if mt == 'hidream':
        fs = get_value('flux_shift', True)
        fs_bool = str(fs).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(fs, bool) else fs
        lines.append(f"flux_shift = {'true' if fs_bool else 'false'}")
        l4b = get_value('llama3_4bit', True)
        l4b_bool = str(l4b).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(l4b, bool) else l4b
        lines.append(f"llama3_4bit = {'true' if l4b_bool else 'false'}")
        mlsl = get_value('max_llama3_sequence_length', None)
        if _has(mlsl):
            lines.append(f"max_llama3_sequence_length = {mlsl}")

    # sd3
    if mt == 'sd3':
        fs = get_value('flux_shift', True)
        fs_bool = str(fs).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(fs, bool) else fs
        lines.append(f"flux_shift = {'true' if fs_bool else 'false'}")

    # lumina / lumina_2
    if mt in ('lumina', 'lumina_2'):
        ls = get_value('lumina_shift', True)
        ls_bool = str(ls).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(ls, bool) else ls
        lines.append(f"lumina_shift = {'true' if ls_bool else 'false'}")

    # z_image - uses custom field names
    if mt == 'z_image':
        diffusion_model = get_value('diffusion_model', None)
        if diffusion_model and str(diffusion_model).strip():
            expanded_dm_path = expand_model_path(str(diffusion_model))
            lines.append(f"diffusion_model = '{expanded_dm_path}'")
        # diffusion_model_dtype checkbox - always add the line, comment if unchecked
        dm_dtype = get_value('diffusion_model_dtype', False)
        dm_dtype_bool = str(dm_dtype).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(dm_dtype, bool) else dm_dtype
        if dm_dtype_bool:
            lines.append(f"diffusion_model_dtype = 'float8'")
        else:
            lines.append(f"#diffusion_model_dtype = 'float8'")
        vae = get_value('vae', None)
        if vae and str(vae).strip():
            expanded_vae = expand_model_path(str(vae))
            lines.append(f"vae = '{expanded_vae}'")
        text_encoders = get_value('text_encoders', None)
        if text_encoders and str(text_encoders).strip():
            expanded_te = expand_model_path(str(text_encoders))
            # Save text_encoders as a list with path and type
            lines.append(f"text_encoders = [")
            lines.append(f"    {{path = '{expanded_te}', type = 'lumina2'}}")
            lines.append(f"]")
        merge_adapters = get_value('merge_adapters', None)
        if merge_adapters and str(merge_adapters).strip():
            expanded_ma = expand_model_path(str(merge_adapters))
            # Save merge_adapters as a list in TOML
            lines.append(f"merge_adapters = ['{expanded_ma}']")

    # sdxl
    if mt == 'sdxl':
        vp = get_value('v_pred', None)
        vp_bool = str(vp).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(vp, bool) else vp
        if vp is not None:
            lines.append(f"v_pred = {'true' if vp_bool else 'false'}")
        deloss = get_value('d_est_loss', None)
        deloss_bool = str(deloss).strip().lower() in ('1', 'true', 'yes', 'on') if not isinstance(deloss, bool) else deloss
        if deloss is not None:
            lines.append(f"debiased_estimation_loss = {'true' if deloss_bool else 'false'}")
        mng = get_value('min_snr_gamma', None)
        if _has(mng):
            lines.append(f"min_snr_gamma = {mng}")
        ulr = get_value('unet_lr', None)
        if _has(ulr):
            lines.append(f"unet_lr = {ulr}")
        te1 = get_value('text_encoder_1_lr', None)
        if _has(te1):
            lines.append(f"text_encoder_1_lr = {te1}")
        te2 = get_value('text_encoder_2_lr', None)
        if _has(te2):
            lines.append(f"text_encoder_2_lr = {te2}")

    # anima
    if mt == 'anima':
        llm_adapter_lr = get_value('llm_adapter_lr', None)
        if _has(llm_adapter_lr):
            lines.append(f"llm_adapter_lr = {llm_adapter_lr}")

    # minimaxh3: dit checkpoint, audio VAE, and tokenizer/processor directory
    if mt == 'minimaxh3':
        model_path = get_value('model_path', None)
        if _has(model_path):
            lines.append(f"model_path = '{expand_model_path(str(model_path))}'")
        # Optional base-weights adapter for H3 training (mmh3_run maps it to
        # the --base_weights flag when the file exists).
        adapter_path = get_value('adapter_path', None)
        if _has(adapter_path):
            lines.append(f"adapter = '{expand_model_path(str(adapter_path))}'")
        vae_audio_path = get_value('vae_audio_path', None)
        if _has(vae_audio_path):
            lines.append(f"vae_audio_path = '{expand_model_path(str(vae_audio_path))}'")
        tokenizer_path = get_value('tokenizer_path', None)
        if _has(tokenizer_path):
            lines.append(f"tokenizer_path = '{expand_model_path(str(tokenizer_path))}'")



def populate_label_vals_from_model(model_dict: dict, label_vals: dict) -> str:
    """Populate label_vals from [model] dict and return normalized model_type string.
    Handles conversion wan->wan22 when min/max present and propagates model-specific fields.
    """
    model_type = model_dict.get('type') if isinstance(model_dict, dict) else None
    mt = (str(model_type) if model_type is not None else '').strip()
    mt_lower = mt.lower()

    # Import the path collapse function
    try:
        from .config_utils import collapse_model_path
    except ImportError:
        # Fallback if import fails
        def collapse_model_path(path): return path

    # Handle wan22 detection for both legacy and new configs
    # For _wan22, preserve the underscore for UI dropdown matching
    if mt_lower == '_wan22':
        # Keep _wan22 as-is for UI, but use wan22 for internal loading logic
        mt_lower = 'wan22'  # For internal field loading
    elif mt_lower == 'wan22':
        # New configs with explicit type = 'wan22'
        mt_lower = 'wan22'
    elif mt_lower == 'wan' and isinstance(model_dict, dict) and ('min_t' in model_dict or 'max_t' in model_dict):
        # Legacy configs: convert 'wan' to 'wan22' when min/max_t present
        mt = 'wan22'
        mt_lower = 'wan22'

    # Copy common optional paths (collapse to relative paths for UI)
    if isinstance(model_dict, dict):
        if 'diffusers_path' in model_dict:
            label_vals['diffusers_path'] = collapse_model_path(model_dict.get('diffusers_path'))
        if 'transformer_path' in model_dict:
            label_vals['transformer_path'] = collapse_model_path(model_dict.get('transformer_path'))
        if 'text_encoder_path' in model_dict:
            label_vals['text_encoder_path'] = collapse_model_path(model_dict.get('text_encoder_path'))
        if 'vae_path' in model_dict:
            label_vals['vae_path'] = collapse_model_path(model_dict.get('vae_path'))
        if 'llm_path' in model_dict:
            label_vals['llm_path'] = collapse_model_path(model_dict.get('llm_path'))

    # Per-model specifics
    if mt_lower == 'wan22':
        if 'min_t' in model_dict:
            label_vals['min_t'] = model_dict.get('min_t')
        if 'max_t' in model_dict:
            label_vals['max_t'] = model_dict.get('max_t')
        if 'ckpt_path' in model_dict:
            label_vals['ckpt_path'] = collapse_model_path(model_dict.get('ckpt_path'))
    elif mt_lower in ('minimaxh3', 'minimax_h3'):
        # 'minimax_h3' (diffusion-pipe) and 'minimaxH3' (musubi) both land here.
        # Disambiguate by TOML keys: diffusion-pipe uses
        # diffusion_model / vae / audio_vae / text_encoders, musubi uses
        # model_path / vae_audio_path / tokenizer_path.
        if 'diffusion_model' in model_dict or 'audio_vae' in model_dict:
            # diffusion-pipe minimax_h3
            if 'diffusion_model' in model_dict:
                label_vals['diffusion_model'] = collapse_model_path(model_dict.get('diffusion_model'))
            if 'vae' in model_dict:
                label_vals['vae'] = collapse_model_path(model_dict.get('vae'))
            if 'audio_vae' in model_dict:
                # audio_vae TOML key -> vae_audio_path UI field
                label_vals['vae_audio_path'] = collapse_model_path(model_dict.get('audio_vae'))
            if 'text_encoders' in model_dict:
                text_encoders_val = model_dict.get('text_encoders')
                if isinstance(text_encoders_val, list) and len(text_encoders_val) > 0:
                    first_encoder = text_encoders_val[0]
                    if isinstance(first_encoder, dict) and 'path' in first_encoder:
                        label_vals['text_encoders'] = collapse_model_path(first_encoder['path'])
                    elif isinstance(first_encoder, str):
                        label_vals['text_encoders'] = collapse_model_path(first_encoder)
                elif isinstance(text_encoders_val, str):
                    label_vals['text_encoders'] = collapse_model_path(text_encoders_val)
            # [model] merge_adapters -> adapter_path UI field (optional
            # Comfy-format training adapter(s) merged into the base weights;
            # multiple entries are comma-joined for the single UI field).
            merge_adapters = model_dict.get('merge_adapters')
            if isinstance(merge_adapters, list) and len(merge_adapters) > 0:
                label_vals['adapter_path'] = ', '.join(collapse_model_path(str(m)) for m in merge_adapters)
            elif isinstance(merge_adapters, str) and merge_adapters.strip():
                label_vals['adapter_path'] = collapse_model_path(merge_adapters)
            if 'shift' in model_dict:
                label_vals['shift'] = model_dict.get('shift')
            if 'image_shift' in model_dict:
                label_vals['image_shift'] = model_dict.get('image_shift')
            if 'cfg' in model_dict:
                label_vals['cfg'] = model_dict.get('cfg')
            # train_audio TOML key -> train_audio checkbox (default true when absent)
            if 'train_audio' in model_dict:
                label_vals['train_audio'] = bool(model_dict.get('train_audio', True))
        else:
            # musubi minimaxH3
            if 'model_path' in model_dict:
                label_vals['model_path'] = collapse_model_path(model_dict.get('model_path'))
            if 'adapter' in model_dict:
                # [model] adapter -> adapter_path UI field (base weights for --base_weights)
                label_vals['adapter_path'] = collapse_model_path(model_dict.get('adapter'))
            if 'vae_audio_path' in model_dict:
                label_vals['vae_audio_path'] = collapse_model_path(model_dict.get('vae_audio_path'))
            if 'tokenizer_path' in model_dict:
                label_vals['tokenizer_path'] = collapse_model_path(model_dict.get('tokenizer_path'))
    elif mt_lower == 'auraflow':
        if 'max_sequence_length' in model_dict:
            label_vals['max_sequence_length'] = model_dict.get('max_sequence_length')
    elif mt_lower == 'chroma':
        if 'flux_shift' in model_dict:
            label_vals['flux_shift'] = model_dict.get('flux_shift')
    elif mt_lower == 'flux':
        if 'flux_shift' in model_dict:
            label_vals['flux_shift'] = model_dict.get('flux_shift')
        if 'bypass_guidance_embedding' in model_dict:
            label_vals['bypass_g_emb'] = model_dict.get('bypass_guidance_embedding')
    elif mt_lower in ('flux2', 'flux2_klein_4b', 'flux2_klein_9b', 'flux3_klein', 'flux3', 'fibo2'):
        # flux2/flux3/fibo2 use custom field names similar to z_image
        if 'diffusion_model' in model_dict:
            label_vals['diffusion_model'] = collapse_model_path(model_dict.get('diffusion_model'))
        if 'vae' in model_dict:
            label_vals['vae'] = collapse_model_path(model_dict.get('vae'))
        if 'text_encoders' in model_dict:
            # text_encoders is stored as a list with {path, type}, extract path for UI (like z_image)
            text_encoders_val = model_dict.get('text_encoders')
            if isinstance(text_encoders_val, list) and len(text_encoders_val) > 0:
                first_encoder = text_encoders_val[0]
                if isinstance(first_encoder, dict) and 'path' in first_encoder:
                    label_vals['text_encoders'] = collapse_model_path(first_encoder['path'])
                elif isinstance(first_encoder, str):
                    # Fallback if it's a simple string in the list
                    label_vals['text_encoders'] = collapse_model_path(first_encoder)
            elif isinstance(text_encoders_val, str):
                # Fallback if it's a string (for backwards compatibility)
                label_vals['text_encoders'] = collapse_model_path(text_encoders_val)
        if 'shift' in model_dict:
            label_vals['shift'] = model_dict.get('shift')
        # text_length is fibo2-only
        if mt_lower == 'fibo2' and 'text_length' in model_dict:
            label_vals['text_length'] = model_dict.get('text_length')
        # control_noise/paired_shift are flux3-only
        if mt_lower in ('flux3_klein', 'flux3') and 'control_noise' in model_dict:
            label_vals['control_noise'] = model_dict.get('control_noise')
        if mt_lower in ('flux3_klein', 'flux3') and 'paired_shift' in model_dict:
            label_vals['paired_shift'] = model_dict.get('paired_shift')
    elif mt_lower == 'krea2':
        # krea2 uses same field pattern as flux2 (diffusion_model, vae, text_encoders)
        if 'diffusion_model' in model_dict:
            label_vals['diffusion_model'] = collapse_model_path(model_dict.get('diffusion_model'))
        if 'vae' in model_dict:
            label_vals['vae'] = collapse_model_path(model_dict.get('vae'))
        if 'text_encoders' in model_dict:
            text_encoders_val = model_dict.get('text_encoders')
            if isinstance(text_encoders_val, list) and len(text_encoders_val) > 0:
                first_encoder = text_encoders_val[0]
                if isinstance(first_encoder, dict) and 'path' in first_encoder:
                    label_vals['text_encoders'] = collapse_model_path(first_encoder['path'])
                elif isinstance(first_encoder, str):
                    label_vals['text_encoders'] = collapse_model_path(first_encoder)
            elif isinstance(text_encoders_val, str):
                label_vals['text_encoders'] = collapse_model_path(text_encoders_val)
    elif mt_lower == 'minimax_h3_image':
        # minimax_h3_image uses same field pattern as qwen_image_2_1
        # (diffusion_model, vae, text_encoders + optional training adapter)
        if 'diffusion_model' in model_dict:
            label_vals['diffusion_model'] = collapse_model_path(model_dict.get('diffusion_model'))
        if 'vae' in model_dict:
            label_vals['vae'] = collapse_model_path(model_dict.get('vae'))
        if 'text_encoders' in model_dict:
            text_encoders_val = model_dict.get('text_encoders')
            if isinstance(text_encoders_val, list) and len(text_encoders_val) > 0:
                first_encoder = text_encoders_val[0]
                if isinstance(first_encoder, dict) and 'path' in first_encoder:
                    label_vals['text_encoders'] = collapse_model_path(first_encoder['path'])
                elif isinstance(first_encoder, str):
                    label_vals['text_encoders'] = collapse_model_path(first_encoder)
            elif isinstance(text_encoders_val, str):
                label_vals['text_encoders'] = collapse_model_path(text_encoders_val)
        # [model] merge_adapters (or legacy 'adapter') -> adapter_path UI field
        merge_adapters = model_dict.get('merge_adapters')
        if isinstance(merge_adapters, list) and len(merge_adapters) > 0:
            label_vals['adapter_path'] = ', '.join(collapse_model_path(str(m)) for m in merge_adapters)
        elif isinstance(merge_adapters, str) and merge_adapters.strip():
            label_vals['adapter_path'] = collapse_model_path(merge_adapters)
        elif 'adapter' in model_dict:
            label_vals['adapter_path'] = collapse_model_path(model_dict.get('adapter'))
    elif mt_lower in ('qwen_image_2_1', 'qwen_image_2.1'):
        # qwen_image_2_1 uses same field pattern as flux2 (diffusion_model, vae, text_encoders)
        if 'diffusion_model' in model_dict:
            label_vals['diffusion_model'] = collapse_model_path(model_dict.get('diffusion_model'))
        if 'vae' in model_dict:
            label_vals['vae'] = collapse_model_path(model_dict.get('vae'))
        if 'text_encoders' in model_dict:
            text_encoders_val = model_dict.get('text_encoders')
            if isinstance(text_encoders_val, list) and len(text_encoders_val) > 0:
                first_encoder = text_encoders_val[0]
                if isinstance(first_encoder, dict) and 'path' in first_encoder:
                    label_vals['text_encoders'] = collapse_model_path(first_encoder['path'])
                elif isinstance(first_encoder, str):
                    label_vals['text_encoders'] = collapse_model_path(first_encoder)
            elif isinstance(text_encoders_val, str):
                label_vals['text_encoders'] = collapse_model_path(text_encoders_val)
        # [model] merge_adapters (or legacy 'adapter') -> adapter_path UI field
        merge_adapters = model_dict.get('merge_adapters')
        if isinstance(merge_adapters, list) and len(merge_adapters) > 0:
            label_vals['adapter_path'] = ', '.join(collapse_model_path(str(m)) for m in merge_adapters)
        elif isinstance(merge_adapters, str) and merge_adapters.strip():
            label_vals['adapter_path'] = collapse_model_path(merge_adapters)
        elif 'adapter' in model_dict:
            label_vals['adapter_path'] = collapse_model_path(model_dict.get('adapter'))
    elif mt_lower == 'moss_image':
        # moss_image uses the same field pattern as flux2/qwen_image_2_1
        if 'diffusion_model' in model_dict:
            label_vals['diffusion_model'] = collapse_model_path(model_dict.get('diffusion_model'))
        if 'vae' in model_dict:
            label_vals['vae'] = collapse_model_path(model_dict.get('vae'))
        if 'text_encoders' in model_dict:
            text_encoders_val = model_dict.get('text_encoders')
            if isinstance(text_encoders_val, list) and len(text_encoders_val) > 0:
                first_encoder = text_encoders_val[0]
                if isinstance(first_encoder, dict) and 'path' in first_encoder:
                    label_vals['text_encoders'] = collapse_model_path(first_encoder['path'])
                elif isinstance(first_encoder, str):
                    label_vals['text_encoders'] = collapse_model_path(first_encoder)
            elif isinstance(text_encoders_val, str):
                label_vals['text_encoders'] = collapse_model_path(text_encoders_val)
        if 'shift' in model_dict:
            label_vals['shift'] = model_dict.get('shift')
    elif mt_lower in ('ideogram4', 'ideogram46', 'ideogram_4'):
        # ideogram4 uses the same field pattern as qwen_image_2_1/moss_image
        # (diffusion_model, vae, text_encoders, shift + optional training adapter).
        # The trainer type is 'ideogram4' for 4.0 and 4.6 alike.
        mt = 'ideogram4'
        if 'diffusion_model' in model_dict:
            label_vals['diffusion_model'] = collapse_model_path(model_dict.get('diffusion_model'))
        if 'vae' in model_dict:
            label_vals['vae'] = collapse_model_path(model_dict.get('vae'))
        if 'text_encoders' in model_dict:
            text_encoders_val = model_dict.get('text_encoders')
            if isinstance(text_encoders_val, list) and len(text_encoders_val) > 0:
                first_encoder = text_encoders_val[0]
                if isinstance(first_encoder, dict) and 'path' in first_encoder:
                    label_vals['text_encoders'] = collapse_model_path(first_encoder['path'])
                elif isinstance(first_encoder, str):
                    label_vals['text_encoders'] = collapse_model_path(first_encoder)
            elif isinstance(text_encoders_val, str):
                label_vals['text_encoders'] = collapse_model_path(text_encoders_val)
        if 'shift' in model_dict:
            label_vals['shift'] = model_dict.get('shift')
        if 'sigmoid_scale' in model_dict:
            label_vals['sigmoid_scale'] = model_dict.get('sigmoid_scale')
        # Training options with defaults (so a TOML without the keys resets
        # the checkboxes to the trainer's defaults on load).
        label_vals['include_adaln'] = model_dict.get('include_adaln', True)
        label_vals['approx_shift'] = model_dict.get('approx_shift', False)
        # [model] merge_adapters -> adapter_path UI field
        merge_adapters = model_dict.get('merge_adapters')
        if isinstance(merge_adapters, list) and len(merge_adapters) > 0:
            label_vals['adapter_path'] = ', '.join(collapse_model_path(str(m)) for m in merge_adapters)
        elif isinstance(merge_adapters, str) and merge_adapters.strip():
            label_vals['adapter_path'] = collapse_model_path(merge_adapters)
    elif mt_lower == 'sd3':
        if 'flux_shift' in model_dict:
            label_vals['flux_shift'] = model_dict.get('flux_shift')
    elif mt_lower in ('ltx-video', 'ltx', 'ltx-video-2'):
        # Skip old first_frame_conditioning_p for LTX2 (uses new format)
        if mt_lower != 'ltx-video-2' and 'first_frame_conditioning_p' in model_dict:
            label_vals['first_frame_conditioning_p'] = model_dict.get('first_frame_conditioning_p')
        if 'checkpoint_path' in model_dict:
            label_vals['checkpoint_path'] = collapse_model_path(model_dict.get('checkpoint_path'))
        if 'diffusers_path' in model_dict:
            label_vals['diffusers_path'] = collapse_model_path(model_dict.get('diffusers_path'))
        if 'single_file_path' in model_dict:
            label_vals['single_file_path'] = collapse_model_path(model_dict.get('single_file_path'))

        # Handle LTX2-specific ltx_mode and separate_audio_buckets from training_strategy
        if mt_lower == 'ltx-video-2' and 'training_strategy' in model_dict:
            training_strategy = model_dict['training_strategy']
            if isinstance(training_strategy, dict):
                if 'ltx_mode' in training_strategy:
                    label_vals['ltx_mode'] = training_strategy['ltx_mode']
                if 'separate_audio_buckets' in training_strategy:
                    label_vals['separate_audio_buckets'] = training_strategy['separate_audio_buckets']
    elif mt_lower in ('lumina', 'lumina_2'):
        if 'lumina_shift' in model_dict:
            label_vals['lumina_shift'] = model_dict.get('lumina_shift')
    elif mt_lower == 'z_image':
        # z_image uses custom field names
        if 'diffusion_model' in model_dict:
            label_vals['diffusion_model'] = collapse_model_path(model_dict.get('diffusion_model'))
        if 'diffusion_model_dtype' in model_dict:
            # Check if diffusion_model_dtype is set to 'float8'
            dm_dtype_val = model_dict.get('diffusion_model_dtype')
            label_vals['diffusion_model_dtype'] = (str(dm_dtype_val).strip().lower() == 'float8')
        if 'vae' in model_dict:
            label_vals['vae'] = collapse_model_path(model_dict.get('vae'))
        if 'text_encoders' in model_dict:
            # text_encoders is stored as a list with {path, type}, extract path for UI
            text_encoders_val = model_dict.get('text_encoders')
            if isinstance(text_encoders_val, list) and len(text_encoders_val) > 0:
                first_encoder = text_encoders_val[0]
                if isinstance(first_encoder, dict) and 'path' in first_encoder:
                    label_vals['text_encoders'] = collapse_model_path(first_encoder['path'])
                elif isinstance(first_encoder, str):
                    # Fallback if it's a simple string in the list
                    label_vals['text_encoders'] = collapse_model_path(first_encoder)
            elif isinstance(text_encoders_val, str):
                # Fallback if it's a string (for backwards compatibility)
                label_vals['text_encoders'] = collapse_model_path(text_encoders_val)
        if 'merge_adapters' in model_dict:
            # merge_adapters is stored as a list in TOML, extract first item for UI
            merge_adapters_val = model_dict.get('merge_adapters')
            if isinstance(merge_adapters_val, list) and len(merge_adapters_val) > 0:
                label_vals['merge_adapters'] = collapse_model_path(merge_adapters_val[0])
            elif isinstance(merge_adapters_val, str):
                # Fallback if it's a string (for backwards compatibility)
                label_vals['merge_adapters'] = collapse_model_path(merge_adapters_val)
    elif mt_lower in ('sdxl', 'ltx-video-2'):
        if 'v_pred' in model_dict:
            label_vals['v_pred'] = model_dict.get('v_pred')
        if 'debiased_estimation_loss' in model_dict:
            label_vals['d_est_loss'] = model_dict.get('debiased_estimation_loss')
        if 'checkpoint_path' in model_dict:
            label_vals['checkpoint_path'] = collapse_model_path(model_dict.get('checkpoint_path'))
        for k in ('min_snr_gamma', 'unet_lr', 'text_encoder_1_lr', 'text_encoder_2_lr'):
            if k in model_dict:
                label_vals[k] = model_dict.get(k)
    elif mt_lower == 'longcat':
        if 'ckpt_path' in model_dict:
            label_vals['ckpt_path'] = collapse_model_path(model_dict.get('ckpt_path'))
    elif mt_lower == 'anima':
        if 'llm_adapter_lr' in model_dict:
            label_vals['llm_adapter_lr'] = model_dict.get('llm_adapter_lr')

    return mt


def postprocess_visibility_after_apply(label_vals: dict, page: ft.Page, model_type_dropdown_ref):
    """After values are applied to controls, ensure visibility for model-specific fields
    and set values where provided.
    """
    try:
        from flet_app.ui.pages.training_config import (
            update_wan_fields_visibility,
            update_auraflow_fields_visibility,
            update_chroma_fields_visibility,
            update_flux_fields_visibility,
            update_anima_fields_visibility,
        )
    except Exception:
        return

    def _bool(v):
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ('1', 'true', 'yes', 'on')

    # Resolve the trainer (TOML value takes precedence; fall back to the
    # dropdown's current value). MiniMax H3 exists for both trainers, so the
    # visibility handling below needs to know which variant is loading.
    trainer_val = str(label_vals.get('Trainer', '') or '').strip().lower()
    if not trainer_val:
        try:
            from flet_app.ui.pages.training_config import trainer_dropdown_ref
            if getattr(trainer_dropdown_ref, 'current', None) and getattr(trainer_dropdown_ref.current, 'value', None):
                trainer_val = str(trainer_dropdown_ref.current.value).strip().lower()
        except Exception:
            pass
    is_musubi_trainer = (trainer_val == 'musubi')

    is_wan22 = is_auraflow = is_chroma = is_flux = is_flux2 = is_flux3 = is_fibo2 = is_sd3 = is_ltx = is_ltx2 = is_lumina = is_sdxl = is_longcat = is_hunyuan_video = is_wan = is_z_image = is_anima = is_krea2 = is_minimax_h3 = is_qwen_image_2_1 = is_moss_image = is_ideogram4 = False
    try:
        mt = str(label_vals.get('Model Type', '')).strip().lower()
        is_wan22 = (mt == 'wan22')
        is_auraflow = (mt == 'auraflow')
        is_chroma = (mt == 'chroma')
        is_flux = (mt == 'flux')
        is_flux2 = (mt in ('flux2', 'flux2_klein_4b', 'flux2_klein_9b'))
        is_flux3 = (mt in ('flux3_klein', 'flux3'))
        is_fibo2 = (mt == 'fibo2')
        is_krea2 = (mt == 'krea2')
        is_ideogram4 = (mt in ('ideogram4', 'ideogram46', 'ideogram_4'))
        # minimax_h3_image shares qwen_image_2_1's visibility behavior:
        # flux2-row paths + optional adapter at full width, no shift field.
        is_qwen_image_2_1 = (mt in ('qwen_image_2_1', 'qwen_image_2.1', 'minimax_h3_image'))
        is_moss_image = (mt in ('moss_image', 'moss-image'))
        is_sd3 = (mt == 'sd3')
        is_ltx = (mt in ('ltx-video', 'ltx', 'ltx-video-2'))
        is_ltx2 = (mt == 'ltx-video-2')
        is_lumina = (mt in ('lumina', 'lumina_2'))
        is_z_image = (mt == 'z_image')
        is_sdxl = (mt == 'sdxl')
        is_longcat = (mt == 'longcat')
        is_hunyuan_video = (mt == 'hunyuan-video')
        is_wan = (mt == 'wan')
        is_anima = (mt == 'anima')
        is_minimax_h3 = (mt in ('minimaxh3', 'minimax-h3', 'minimax_h3', 'mmh3', 'minimaxh'))
    except Exception:
        pass

    is_minimax_h3_musubi = is_minimax_h3 and is_musubi_trainer
    is_minimax_h3_dpipe = is_minimax_h3 and not is_musubi_trainer

    try:
        # Only fall back to the dropdown's CURRENT value when the TOML didn't
        # provide a Model Type. Otherwise the stale dropdown value (the model
        # selected before the load) gets OR-ed in and forces the OLD model's
        # fields visible (e.g. LTX fields when loading a minimaxH3 config).
        if 'Model Type' not in label_vals and getattr(model_type_dropdown_ref, 'current', None) and getattr(model_type_dropdown_ref.current, 'value', None):
            curv = str(model_type_dropdown_ref.current.value).strip().lower()
            is_wan22 = is_wan22 or (curv == 'wan22')
            is_auraflow = is_auraflow or (curv == 'auraflow')
            is_chroma = is_chroma or (curv == 'chroma')
            is_flux = is_flux or (curv == 'flux')
            is_flux2 = is_flux2 or (curv in ('flux2', 'flux2_klein_4b', 'flux2_klein_9b'))
            is_flux3 = is_flux3 or (curv in ('flux3_klein', 'flux3'))
            is_fibo2 = is_fibo2 or (curv == 'fibo2')
            is_krea2 = is_krea2 or (curv == 'krea2')
            is_ideogram4 = is_ideogram4 or (curv in ('ideogram4', 'ideogram46', 'ideogram_4'))
            is_qwen_image_2_1 = is_qwen_image_2_1 or (curv in ('qwen_image_2_1', 'qwen_image_2.1', 'minimax_h3_image'))
            is_moss_image = is_moss_image or (curv in ('moss_image', 'moss-image'))
            is_sd3 = is_sd3 or (curv == 'sd3')
            is_ltx = is_ltx or (curv in ('ltx-video', 'ltx', 'ltx-video-2'))
            is_ltx2 = is_ltx2 or (curv == 'ltx-video-2')
            is_lumina = is_lumina or (curv in ('lumina', 'lumina_2'))
            is_z_image = is_z_image or (curv == 'z_image')
            is_sdxl = is_sdxl or (curv == 'sdxl')
            is_longcat = is_longcat or (curv == 'longcat')
            is_anima = is_anima or (curv == 'anima')
            is_minimax_h3 = is_minimax_h3 or (curv in ('minimaxh3', 'minimax-h3', 'minimax_h3', 'mmh3', 'minimaxh'))
    except Exception:
        pass

    is_minimax_h3_musubi = is_minimax_h3 and is_musubi_trainer
    is_minimax_h3_dpipe = is_minimax_h3 and not is_musubi_trainer

    # MinimaxH3 (musubi) field visibility on load (tokenizer_path, vae_path,
    # vae_audio_path, adapter_path). The generic _apply_field_visibility
    # triggered via on_model_type_change sometimes loses these because the
    # trainer dropdown filter reuses the previous model's vis_config; force
    # them visible here.
    if is_minimax_h3_musubi:
        try:
            from flet_app.ui.pages.training_config import set_field_overrides
            set_field_overrides({
                "tokenizer_path": True, "vae_path": True, "vae_audio_path": True,
                "model_path": True, "adapter_path": True, "text_encoder_path": True,
            })
        except Exception:
            pass

    # Apply visibility + any provided values
    update_wan_fields_visibility(is_wan22, label_vals.get('min_t'), label_vals.get('max_t'))
    try:
        from flet_app.ui.pages.training_config import (
            update_wan22_ckpt_visibility, update_longcat_ckpt_visibility,
            set_field_overrides)
        update_wan22_ckpt_visibility(is_wan22, label_vals.get('ckpt_path'))
        update_longcat_ckpt_visibility(is_longcat, label_vals.get('ckpt_path'))
        # row and field share the "ckpt_path" key
        set_field_overrides(
            {"ckpt_path": bool(is_wan22 or is_longcat or is_wan or is_hunyuan_video)})
    except Exception:
        pass
    update_auraflow_fields_visibility(is_auraflow, label_vals.get('max_sequence_length'))
    update_chroma_fields_visibility(is_chroma or is_sd3, label_vals.get('flux_shift'))
    update_flux_fields_visibility(is_flux, label_vals.get('flux_shift'), label_vals.get('bypass_g_emb'))
    try:
        from flet_app.ui.pages.training_config import update_musubi_fields_visibility
        update_musubi_fields_visibility(
            is_ltx2,
            label_vals.get('ltx_mode'),
            label_vals.get('separate_audio_buckets'),
            label_vals.get('gradient_checkpointing')
        )
    except Exception:
        pass
    try:
        from flet_app.ui.pages.training_config import update_lumina_fields_visibility
        update_lumina_fields_visibility(is_lumina, label_vals.get('lumina_shift'))
    except Exception:
        pass
    try:
        from flet_app.ui.pages.training_config import update_anima_fields_visibility
        update_anima_fields_visibility(is_anima, label_vals.get('llm_adapter_lr'))
    except Exception:
        pass
    try:
        from flet_app.ui.pages.training_config import update_sdxl_fields_visibility
        update_sdxl_fields_visibility(
            is_sdxl,
            label_vals.get('v_pred'),
            label_vals.get('d_est_loss'),
            label_vals.get('min_snr_gamma'),
            label_vals.get('unet_lr'),
            label_vals.get('text_encoder_1_lr'),
            label_vals.get('text_encoder_2_lr'),
            label_vals.get('checkpoint_path'),
            is_ltx2=is_ltx2,  # Pass the LTX2 flag to handle checkpoint_path visibility
        )
    except Exception:
        pass

    try:
        from flet_app.ui.pages.training_config import update_z_image_fields_visibility
        update_z_image_fields_visibility(
            is_z_image,
            label_vals.get('diffusion_model'),
            label_vals.get('vae'),
            label_vals.get('text_encoders'),
            label_vals.get('merge_adapters'),
        )
    except Exception:
        pass
    try:
        from flet_app.ui.pages.training_config import update_flux2_fields_visibility
        update_flux2_fields_visibility(
            is_flux2 or is_krea2 or is_flux3 or is_fibo2 or is_minimax_h3_dpipe or is_qwen_image_2_1 or is_moss_image or is_ideogram4,
            label_vals.get('diffusion_model'),
            label_vals.get('vae'),
            label_vals.get('text_encoders'),
            label_vals.get('shift') if not is_qwen_image_2_1 else None,
        )
    except Exception:
        pass

    # flux3 (diffusion-pipe): control_noise/paired_shift sit in the shared flux2
    # row but are not among the fields the helper above force-shows; show them
    # explicitly so they appear on first load (same reason as the minimax
    # image_shift/cfg block).
    if is_flux3:
        try:
            from flet_app.ui.pages.training_config import (
                control_noise_field_ref, paired_shift_field_ref, set_field_overrides)
            set_field_overrides({"control_noise": True, "paired_shift": True})
            for ref, key in ((control_noise_field_ref, 'control_noise'), (paired_shift_field_ref, 'paired_shift')):
                if ref and ref.current:
                    val = label_vals.get(key)
                    if val is not None:
                        ref.current.value = str(val)
        except Exception:
            pass

    # fibo2: text_length sits in the shared flux2 row but is not among the
    # fields update_flux2_fields_visibility force-shows; show it explicitly so
    # it appears on first load and apply the value from the TOML.
    if is_fibo2:
        try:
            from flet_app.ui.pages.training_config import (
                text_length_field_ref, set_field_overrides)
            set_field_overrides({"text_length": True})
            if text_length_field_ref and text_length_field_ref.current:
                val = label_vals.get('text_length')
                if val is not None:
                    text_length_field_ref.current.value = str(val)
        except Exception:
            pass

    # qwen_image_2_1 doesn't use the shared shift field; hide it after the
    # shared flux2-row visibility pass above (which force-shows it).
    if is_qwen_image_2_1:
        try:
            from flet_app.ui.pages.training_config import set_field_overrides
            # shift hidden; adapter alone on the (hidden) model_path row at col 12
            set_field_overrides({"flux2_shift": False, "adapter_path": True,
                                 "__row_model_path__": True})
        except Exception:
            pass

    # MiniMax H3 (diffusion-pipe): audio VAE (vae_audio_path field), image_shift
    # and cfg live outside the shared flux2 row fields, force them visible + valued.
    if is_minimax_h3_dpipe:
        try:
            from flet_app.ui.pages.training_config import (
                vae_audio_path_field_ref, image_shift_field_ref, cfg_field_ref,
                adapter_path_field_ref, set_field_overrides)
            set_field_overrides({"vae_audio_path": True, "image_shift": True,
                                 "cfg": True, "adapter_path": True,
                                 "__row_model_path__": True})
            for ref, val in (
                (vae_audio_path_field_ref, label_vals.get('vae_audio_path')),
                (image_shift_field_ref, label_vals.get('image_shift')),
                (cfg_field_ref, label_vals.get('cfg')),
                (adapter_path_field_ref, label_vals.get('adapter_path')),
            ):
                if ref and ref.current and val is not None:
                    ref.current.value = str(val)
        except Exception:
            pass

    try:
        from flet_app.ui.pages.training_config import apply_visibility
        apply_visibility(page)
    except Exception:
        pass