"""Section builders for the training config page."""
from .training_config_state import *  # noqa: F401,F403
from .training_config_state import (
    _convert_bool_value, _on_8bit_te_change, _on_adapter_change, _on_h3_mode_change,
    _on_ltx_mode_change, _on_nf4_te_change, _on_t_type_change, _register_visibility,
    _should_show_field,
)
from .training_config_handlers import (
    _apply_model_defaults, _safe_set_value, on_model_type_blur, on_model_type_change,
    on_model_type_focus, on_trainer_change, set_dataset_blocks,
)
def get_training_config_page_content():
    """Generates Flet controls with hardcoded configuration values, grouped by section."""
    page_controls = []

    # --- Model Configuration & Dataset Selection (Side by Side) ---

    # Create 3 independent dataset blocks for Dataset 1, Dataset 2, Dataset 3
    dataset_1_block = get_compact_dataset_block("Dataset 1")
    dataset_2_block = get_compact_dataset_block("Dataset 2")
    dataset_3_block = get_compact_dataset_block("Dataset 3")
    set_dataset_blocks([dataset_1_block, dataset_2_block, dataset_3_block])

    # Single with_dataset_suffix field shared above the 3 dataset blocks (empty by default)
    dataset_suffix_value = {"value": ""}
    dataset_suffix_field_ref = ft.Ref[ft.TextField]()

    # "Check" button result text (below the dataset blocks, aligned to bottom)
    dataset_check_text_ref = ft.Ref[ft.Text]()

    def _count_dataset_images(dataset_name):
        """Count image files inside a dataset folder."""
        path = os.path.join(settings.DATASETS_DIR, dataset_name)
        img_exts = {e.lower().lstrip('.') for e in settings.IMAGE_EXTENSIONS}
        try:
            return sum(
                1 for f in os.listdir(path)
                if os.path.isfile(os.path.join(path, f))
                and os.path.splitext(f)[1].lower().lstrip('.') in img_exts
            )
        except Exception:
            return 0

    def on_check_click(e):
        # Find all datasets whose folder name ends with the dataset_suffix value
        field = dataset_suffix_field_ref.current
        suffix = (field.value if field and field.value else dataset_suffix_value.get("value", "") or "").strip()

        text = dataset_check_text_ref.current
        if not text:
            return

        matched = sorted(name for name in get_dataset_folders() if name.endswith(suffix)) if suffix else []

        if not matched:
            text.value = "None found"
        else:
            lines = [f"Found:"]
            for name in matched:
                lines.append(f"{name}: {_count_dataset_images(name)} images")
            text.value = "\n".join(lines)

        text.visible = True
        try:
            text.update()
        except Exception:
            pass

    # Refresh button for all datasets
    def refresh_all_datasets(e):
        for ds_block in [dataset_1_block, dataset_2_block, dataset_3_block]:
            if hasattr(ds_block, 'reload_datasets'):
                try:
                    ds_block.reload_datasets()
                except Exception:
                    pass

    refresh_button = ft.IconButton(
        icon=ft.Icons.REFRESH,
        tooltip="Refresh dataset lists",
        on_click=refresh_all_datasets,
        style=ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=0, vertical=0)),
        icon_size=20
    )

    page_controls.append(
        ft.ResponsiveRow([
            ft.Column([
                *add_section_title("Model Configuration"),
                ft.Container(
                    content=ft.Column([
                    ft.ResponsiveRow(controls=[
                        create_dropdown(
                            "Trainer",
                            "diffusion-pipe",
                            {"diffusion-pipe": "diffusion-pipe", "musubi": "musubi"},
                            col=3, expand=True,fill_color=ft.Colors.with_opacity(0.18, ft.Colors.AMBER_900),
                            on_change=on_trainer_change, ref=trainer_dropdown_ref
                        ),
                        create_dropdown(
                            "Model Type",
                            settings.train_def_model,
                            settings.dpipe_model_dict,
                            hint_text="Select model or specify path below", col=3, expand=True,
                            fill_color=ft.Colors.with_opacity(0.18, ft.Colors.AMBER_900),
                            on_change=on_model_type_change, ref=model_type_dropdown_ref,
                            on_focus=on_model_type_focus, on_blur=on_model_type_blur,
                            # Type-to-filter: typeable field, menu narrows to matching models.
                            editable=True,
                            enable_filter=True,
                            # Cap the menu height at ~14 visible rows (40px each
                            # + 16px menu padding); the rest scrolls inside.
                            menu_height=576,
                        ),
                        # Non-Musubi fields
                        create_dropdown(
                            "dtype",
                            "bfloat16",
                            {"bfloat16": "bfloat16", "float16": "float16", "float32": "float32"},
                            col=2, expand=True, scale=0.8, ref=dtype_dropdown_ref,
                            visible=_should_show_field("dtype")
                        ),
                        create_dropdown(
                            "transformer_dtype",
                            "float8",
                            {"float8": "float8", "None": "None"},
                            col=2, expand=True, scale=0.8, ref=transformer_dtype_dropdown_ref,
                            visible=_should_show_field("transformer_dtype")
                        ),
                        create_dropdown(
                            "timestep_sm",
                            "logit_normal",
                            {"logit_normal": "logit_normal", "uniform": "uniform", "cosine_mix": "cosine_mix", "None": "None"},
                            col=2, expand=True, scale=0.8, ref=timestep_sm_dropdown_ref,
                            visible=_should_show_field("timestep_sm")
                        ),
                        # Musubi-specific precision fields
                        create_dropdown(
                            "mixed_precision_mode",
                            "bf16",
                            {"no": "no", "fp16": "fp16", "bf16": "bf16"},
                            col=2, expand=True, scale=0.8, ref=mixed_precision_mode_dropdown_ref,
                            visible=_should_show_field("mixed_precision_mode")
                        ),
                        ft.Checkbox(
                            label="fp8_base",
                            value=True,
                            scale=0.8,
                            ref=fp8_base_checkbox_ref,
                            visible=_should_show_field("fp8_base"),
                            data="fp8_base",
                            col=2,
                        ),
                        ft.Checkbox(
                            label="fp8_scaled",
                            value=True,
                            scale=0.8,
                            ref=fp8_scaled_checkbox_ref,
                            visible=_should_show_field("fp8_scaled"),
                            data="fp8_scaled",
                            col=2,
                        ),
                    ], spacing=2),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield(
                                "model_path",
                                "",
                                col=6, expand=True, ref=model_path_field_ref,
                                visible=_should_show_field("model_path")
                            ),
                            # MiniMax H3 / qwen_image_2_1 / minimax_h3_image:
                            # optional adapter(s) merged into the base weights
                            # (diffusion-pipe `merge_adapters`; musubi H3 maps
                            # the single path to --base_weights). Comma-separate
                            # multiple paths; each is expanded to an absolute path.
                            create_textfield(
                                "adapter_path",
                                "",
                                col=6, expand=True, ref=adapter_path_field_ref,
                                visible=_should_show_field("adapter_path"),
                                tooltip="Adapter path(s) merged into the base weights; comma-separate multiple paths"
                            ),
                            # MiniMax H3 (diffusion-pipe) only: train audio
                            # stream alongside video. Unchecked writes
                            # train_audio = false to the TOML (video-only).
                            ft.Checkbox(
                                label="train_audio",
                                value=True,
                                scale=0.8,
                                tooltip="Train the audio stream (uncheck for video-only training)",
                                ref=train_audio_checkbox_ref,
                                visible=_should_show_field("train_audio"),
                                data="train_audio",
                                col=6,
                            ),
                        ],
                        ref=checkpoint_row_ref,
                        visible=_should_show_field("model_path")
                    ),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield(
                                "ckpt_path",
                                "models/Wan2.2-T2V-A14B",
                                col=12, expand=True, ref=ckpt_path_field_ref,
                                visible=_should_show_field("ckpt_path")
                            ),
                        ],
                        ref=ckpt_path_row_ref,
                        visible=_should_show_field("ckpt_path")
                    ),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield("text_encoder_path", "", col=6, expand=True, ref=text_encoder_path_field_ref, visible=_should_show_field("text_encoder_path")),
                            create_textfield("tokenizer_path", "", col=6, expand=True, ref=tokenizer_path_field_ref, visible=_should_show_field("tokenizer_path")),
                        ], spacing=2,
                        ref=text_encoder_row_ref,
                        visible=True
                    ),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield(
                                "diffusers_path", "models/Qwen-Image", col=12, expand=True,
                                ref=diffusers_path_field_ref, visible=_should_show_field("diffusers_path")
                            ),
                        ], spacing=2,
                        ref=diffusers_row_ref,
                        visible=_should_show_field("diffusers_path")
                    ),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield(
                                "single_file_path", "", col=12, expand=True,
                                ref=single_file_path_field_ref, visible=_should_show_field("single_file_path")
                            ),
                        ], spacing=2,
                        ref=single_file_row_ref,
                        visible=_should_show_field("single_file_path")
                    ),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield(
                                "first_frame_conditioning_p", "0.0", col=12, expand=True,
                                ref=first_frame_conditioning_p_field_ref, visible=_should_show_field("first_frame_conditioning_p")
                            ),
                        ], spacing=2,
                        ref=first_frame_conditioning_p_row_ref,
                        visible=_should_show_field("first_frame_conditioning_p")
                    ),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield(
                                "transformer_path", "", col=12, expand=True,
                                ref=transformer_path_full_ref, visible=_should_show_field("transformer_path_full")
                            ),
                        ], spacing=2,
                        ref=transformer_full_row_ref,
                        visible=_should_show_field("transformer_path_full")
                    ),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield(
                                "byt5_path", "", col=12, expand=True,
                                ref=byt5_path_field_ref, visible=_should_show_field("byt5_path")
                            ),
                        ], spacing=2,
                        ref=byt5_row_ref,
                        visible=_should_show_field("byt5_path")
                    ),
                    ft.ResponsiveRow(
                        controls=[
                            create_textfield(
                                "t5_path", "", col=12, expand=True,
                                ref=t5_path_field_ref, visible=_should_show_field("t5_path")
                            ),
                        ], spacing=2,
                        ref=t5_row_ref,
                        visible=_should_show_field("t5_path")
                    ),
                    ft.ResponsiveRow(controls=[
                        create_textfield(
                            "llama3_path", "", col=12, expand=True,
                            ref=llama3_path_field_ref, visible=_should_show_field("llama3_path")
                        ),
                    ], spacing=2, ref=llama3_row_ref, visible=_should_show_field("llama3_path")),
                    ft.ResponsiveRow(controls=[
                        create_textfield(
                            "clip_path", "", col=12, expand=True,
                            ref=clip_path_field_ref, visible=_should_show_field("clip_path")
                        ),
                    ], spacing=2, ref=clip_row_ref, visible=_should_show_field("clip_path")),
                    # z_image specific fields
                    ft.ResponsiveRow(
                        controls=[
                            ft.Column([
                                create_textfield(
                                    "diffusion_model", "models/z_image_turbo/split_files/diffusion_models/z_image_turbo_bf16.safetensors",
                                    col=12, expand=True, ref=z_image_diffusion_model_field_ref
                                ),
                                create_textfield(
                                    "vae", "models/z_image_turbo/split_files/vae/ae.safetensors",
                                    col=12, expand=True, ref=z_image_vae_field_ref
                                ),
                            ], col=6, spacing=2),
                            ft.Column([
                                create_textfield(
                                    "text_encoders", "models/z_image_turbo/split_files/text_encoders/qwen_3_4b.safetensors",
                                    col=12, expand=True, ref=z_image_text_encoders_field_ref
                                ),
                                create_textfield(
                                    "merge_adapters", "models/z_image_turbo/zimage_turbo_training_adapter_v2.safetensors",
                                    col=12, expand=True, ref=z_image_merge_adapters_field_ref
                                ),
                                ft.Checkbox(
                                    label="diffusion_model_dtype_fp8",
                                    value=False,
                                    scale=0.8,
                                    ref=z_image_diffusion_model_dtype_checkbox_ref,
                                    data="diffusion_model_dtype",  # actual key for config
                                ),
                            ], col=6, spacing=2),
                        ],
                        spacing=2,
                        ref=z_image_row_ref,
                        visible=_should_show_field("z_image_diffusion_model")
                    ),
                    # flux2 specific fields
                    ft.ResponsiveRow(
                        controls=[
                            ft.Column([
                                create_textfield(
                                    "diffusion_model", "",
                                    col=12, expand=True, ref=flux2_diffusion_model_field_ref
                                ),
                                create_textfield(
                                    "vae", "models/vae/flux2-vae.safetensors",
                                    col=12, expand=True, ref=flux2_vae_field_ref
                                ),
                            ], col=6, spacing=2),
                            ft.Column([
                                create_textfield(
                                    "text_encoders", "models/text_encoders/mistral_3_small_flux2_fp8.safetensors",
                                    col=12, expand=True, ref=flux2_text_encoders_field_ref
                                ),
                                create_textfield(
                                    "shift", "3",
                                    col=12, expand=True, ref=flux2_shift_field_ref
                                ),
                                create_textfield(
                                    "sigmoid_scale", "2.25",
                                    col=12, expand=True, ref=sigmoid_scale_field_ref,
                                    visible=_should_show_field("sigmoid_scale"),
                                    tooltip="Ideogram 4.6: std of the logit-normal timestep "
                                            "distribution. The official V4_6_TURBO_12 preset "
                                            "uses 2.25. Only used when timestep_sm is "
                                            "logit_normal.",
                                ),
                                create_textfield(
                                    "text_length", "",
                                    col=12, expand=True, ref=text_length_field_ref,
                                    visible=_should_show_field("text_length"),
                                    hint_text="e.g. 512 (empty = natural length)",
                                    tooltip="Fibo 2.0 only. Optional cap on the cached text length in tokens. "
                                            "Empty caches each caption at its natural length (recommended); "
                                            "set e.g. 512 to truncate long captions and bound the cache size. "
                                            "The model's gist token count follows the real text length.",
                                ),
                                create_textfield(
                                    "control_noise", "0.05",
                                    col=12, expand=True, ref=control_noise_field_ref,
                                    visible=_should_show_field("control_noise"),
                                    tooltip="Training-only Gaussian noise added to the reference/control latents (std in latent space). Prevents memorizing exact pairs; 0 disables. Try 0.02-0.1. Skipped during eval pulls.",
                                ),
                                create_textfield(
                                    "paired_shift", "",
                                    col=12, expand=True, ref=paired_shift_field_ref,
                                    visible=_should_show_field("paired_shift"),
                                    tooltip="Max random paired shift in latent cells (1 cell = 8 px) applied identically to the target and the reference each step (cyclic, so no border artifacts). Off by default; try 1-4 to fight pair memorization. Skipped during eval pulls.",
                                ),
                                create_textfield(
                                    "image_shift", "",
                                    col=12, expand=True, ref=image_shift_field_ref,
                                    visible=_should_show_field("image_shift"),
                                    tooltip="Timestep shift for single-frame (image) samples. Videos use 'shift' (MiniMax H3).",
                                ),
                                create_textfield(
                                    "cfg", "",
                                    col=12, expand=True, ref=cfg_field_ref,
                                    visible=_should_show_field("cfg"),
                                    tooltip="CFG-augmented training to preserve distillation (MiniMax H3). Use either this or a training adapter, not both.",
                                ),
                            ], col=6, spacing=2),
                        ],
                        spacing=2,
                        ref=flux2_row_ref,
                        visible=_should_show_field("diffusion_model")
                    ),
                    # Ideogram 4.6 training options (diffusion-pipe): whether the
                    # per-block AdaLN modulation is in the LoRA, and whether the
                    # official logit-normal timesteps replace shift/sigmoid_scale.
                    ft.ResponsiveRow(controls=[
                        ft.Checkbox(
                            label="include AdaLN in LoRA",
                            value=True,
                            scale=0.8,
                            ref=include_adaln_checkbox_ref,
                            data="include_adaln",
                            visible=_should_show_field("include_adaln"),
                            col=6,
                            tooltip="Ideogram 4.6 only. The per-block AdaLN modulation is a Linear "
                                    "inside each transformer block and is adapted by default. "
                                    "Uncheck to train attention + MLP only, as Ideogram's official "
                                    "recipe does.",
                        ),
                        ft.Checkbox(
                            label="approx. reference timesteps",
                            value=False,
                            scale=0.8,
                            ref=approx_shift_checkbox_ref,
                            data="approx_shift",
                            visible=_should_show_field("approx_shift"),
                            col=6,
                            tooltip="Ideogram 4.6 only. Sample the official logit-normal timesteps "
                                    "(mean 1, std 1) instead of applying shift and sigmoid_scale "
                                    "above. Those two fields are ignored when this is on.",
                        ),
                    ], spacing=2, ref=ideogram46_row_ref,
                       visible=_should_show_field("include_adaln")),
                    # MOSS-Image: choose which main transformer blocks get the
                    # LoRA adapter. Friendly ranges are converted to the peft
                    # exclude_modules regex (layers.N.*) when the TOML is saved.
                    ft.ResponsiveRow(controls=[
                        create_textfield(
                            "LoRA exclude blocks", "",
                            col=12, expand=True, ref=exclude_modules_field_ref,
                            data="exclude_modules",
                            visible=_should_show_field("exclude_modules"),
                            hint_text="e.g. 0-29 or 10-19, 30   (blocks 0-41; empty = train all)",
                            tooltip="MOSS-Image only. Main transformer blocks (layers.0-41) "
                                    "to SKIP when training the LoRA. Accepts ranges and comma "
                                    "lists, e.g. '0-29' skips blocks 0..29. Leave empty to "
                                    "train all 42 main blocks. The 2 text-embedder blocks "
                                    "are separate and still train unless you enter a raw regex. "
                                    "Saved to [adapter] exclude_modules; a raw regex is also "
                                    "accepted as-is.",
                        ),
                    ], spacing=2, ref=moss_blocks_row_ref,
                       visible=_should_show_field("exclude_modules")),
                    ft.ResponsiveRow(controls=[
                        create_textfield(
                            "transformer_path", "", col=6, expand=True,
                            ref=transformer_path_field_ref, visible=_should_show_field("transformer_path")
                        ),
                        ft.Checkbox(
                            label="float8_e5m2",
                            value=False,
                            scale=0.8,
                            ref=float8_e5m2_checkbox_ref,
                            visible=_should_show_field("float8_e5m2"),
                            col=6,
                        ),
                        ft.Checkbox(
                            label="float8 t_dtype",
                            value=False,
                            scale=0.8,
                            ref=longcat_float8_checkbox_ref,
                            visible=_should_show_field("longcat_float8"),
                            col=6,
                        ),
                        create_textfield(
                            "llm_path", "", col=6, expand=True,
                            ref=llm_path_field_ref, visible=_should_show_field("llm_path")
                        ),
                    ], spacing=2),
                    ft.ResponsiveRow(controls=[
                        create_textfield("vae_path", "", col=6, expand=True, ref=vae_path_field_ref, visible=_should_show_field("vae_path")),
                        create_textfield("vae_audio_path", "", col=6, expand=True, ref=vae_audio_path_field_ref, visible=_should_show_field("vae_audio_path")),
                ], spacing=2),
                    ft.ResponsiveRow(controls=[
                        create_textfield("llm_adapter_lr", "", col=12, expand=True, ref=llm_adapter_lr_field_ref, visible=_should_show_field("llm_adapter_lr")),
                ], spacing=2),
                    ft.ResponsiveRow(controls=[
                        create_textfield(
                            "max_llama3_sequence_length", 128, col=6, expand=True,
                            ref=max_llama3_seq_len_field_ref, visible=_should_show_field("max_llama3_seq_len")
                        ),
                        ft.Checkbox(
                            label="llama3_4bit",
                            value=True,
                            scale=0.8,
                            ref=hidream_4bit_checkbox_ref,
                            visible=_should_show_field("hidream_4bit"),
                            col=3,
                        ),
                        ft.Checkbox(
                            label="t_dtype_nf4",
                            value=False,
                            scale=0.8,
                            ref=hidream_tdtype_checkbox_ref,
                            visible=_should_show_field("hidream_tdtype"),
                            col=3,
                        ),
                    ], spacing=2),
                    # Musubi checkboxes row 1: ltx_2_3, sab, gradient_checkpointing, 8_bit_te
                    ft.ResponsiveRow(controls=[
                        ft.Checkbox(
                            label="ltx_2_3",
                            value=False,
                            scale=0.8,
                            adaptive=True,
                            data="ltx_2_3",
                            ref=ltx_2_3_checkbox_ref,
                            visible=_should_show_field("ltx_2_3"),
                            col=2,
                        ),
                        ft.Checkbox(
                            label="separate_audio_buckets",
                            value=True,
                            scale=0.8,
                            tooltip="Separate audio buckets",
                            ref=separate_audio_buckets_checkbox_ref,
                            visible=_should_show_field("separate_audio_buckets"),
                            data="separate_audio_buckets",
                            col=3.5,
                        ),
                        ft.Checkbox(
                            label="gradient_checkpointing",
                            value=True,
                            scale=0.8,
                            ref=gradient_checkpointing_checkbox_ref,
                            visible=_should_show_field("gradient_checkpointing"),
                            data="gradient_checkpointing",
                            col=3.5,
                        ),
                        ft.Checkbox(
                            label="8_bit_te",
                            value=True,
                            scale=0.8,
                            ref=load_text_encoder_in_8bit_checkbox_ref,
                            visible=True,
                            data="8_bit_te",
                            on_change=_on_8bit_te_change,
                            col=3,
                        ),
                        ft.Checkbox(
                            label="nf4_te",
                            value=False,
                            scale=0.8,
                            ref=nf4_te_checkbox_ref,
                            visible=_should_show_field("nf4_te"),
                            data="nf4_te",
                            on_change=_on_nf4_te_change,
                            col=3,
                        ),
                    ], spacing=2),
                    # Musubi row: t_type dropdown, flash_attn checkbox, use_mask checkbox
                    ft.ResponsiveRow(controls=[
                        create_dropdown(
                            "t_type",
                            "none",
                            {"none": "none", "slider": "slider", "ic_lora": "ic_lora", "vace_lora": "vace_lora"},
                            col=2.5,
                            expand=False,
                            scale=0.8,
                            ref=t_type_dropdown_ref,
                            visible=_should_show_field("t_type"),
                            on_change=_on_t_type_change
                        ),
                        ft.Checkbox(
                            label="flash_attn",
                            value=True,
                            scale=0.8,
                            ref=flash_attn_checkbox_ref,
                            visible=_should_show_field("flash_attn"),
                            data="flash_attn",
                            col=3,
                        ),
                        ft.Checkbox(
                            label="use_mask",
                            value=False,
                            scale=0.8,
                            ref=use_mask_checkbox_ref,
                            visible=_should_show_field("use_mask"),
                            data="use_mask",
                            col=3,
                        ),
                    ], spacing=2),
                    # Adapter row with sample_slider_range
                    ft.ResponsiveRow(controls=[
                        create_dropdown(
                            "adapter",
                            "lora",
                            {
                                "lora": "lora",
                                "lokr": "lokr",
                                "full": "full"
                            }, col=1.8, expand=False, scale=0.8, ref=adapter_dropdown_ref, on_change=_on_adapter_change,
                        ),
                        create_dropdown(
                            "ltx_mode",
                            "video",
                            {"video": "video", "av": "av", "audio": "audio"},
                            col=1.7, expand=True, scale=0.8, ref=ltx_mode_dropdown_ref,
                            visible=_should_show_field("ltx_mode"),
                            on_change=_on_ltx_mode_change
                        ),
                        create_dropdown(
                            "H3 mode",
                            "fl2va",
                            {"t2va": "t2va", "i2va": "i2va", "fl2va": "fl2va", "l2va": "l2va", "ref2va": "ref2va", "txt_slider": "txt slider", "img_slider": "img slider", "visual_slider": "visual slider"},
                            col=2.5, expand=True, scale=0.8, ref=h3_training_mode_dropdown_ref,
                            visible=_should_show_field("h3_training_mode"),
                            on_change=_on_h3_mode_change
                        ),
                        create_dropdown(
                            "H3 target",
                            "all",
                            {"all": "all", "video": "video", "audio": "audio"},
                            col=1.7, expand=True, scale=0.8, ref=h3_target_dropdown_ref,
                            visible=_should_show_field("h3_target")
                        ),
                        create_textfield(
                            "target_class", "cinematic scene",
                            hint_text="Target class / shared slider prompt",
                            expand=True, col=3.5 ,
                            ref=target_class_field_ref,
                            visible=False  # Only visible when H3 mode is txt_slider or visual_slider
                        ),
                        create_textfield(
                            "latent_FHW", "2,12,20",
                            hint_text="Latent F,H,W; frames auto-round up to 5n+2 (2,7,12..), H/W to even",
                            tooltip=(
                                "Latent grid for txt/visual slider training: frames,height,width\n"
                                "Latents are synthetic zeros, so this only sets the DiT token grid size.\n"
                                "\n"
                                "Pixels = H/W x 16 (24x40 = 384x640)\n"
                                "Valid frame counts are 5n+2 latents = 5,22,39,56... real frames @24fps\n"
                                "Typed values are auto-rounded UP: frames 5 -> 7, odd H/W -> even\n"
                                "\n"
                                "Bigger grid = trains at your generation resolution, better GPU use, slower steps.\n"
                                "Examples:\n"
                                "  2,12,20 = 5 frames @ 192x320 (fast default)\n"
                                "  7,24,40 = 22 frames @ 384x640\n"
                                "  12,24,40 = 39 frames @ 384x640"
                            ),
                            expand=True, col=2, scale=0.8,
                            ref=latent_fhw_field_ref,
                            visible=False  # Only visible when H3 mode is txt_slider or visual_slider
                        ),
                        create_textfield(
                            "target_fps", "25",
                            hint_text="Fps to cache and train at",
                            expand=True,
                            col=1.5,
                            scale=0.8,
                            ref=target_fps_field_ref,
                            visible=_should_show_field("target_fps"),
                        ),
                        # Wan2.2 mode dropdown
                        create_dropdown(
                            "wan_mode",
                            "high",
                            {"high": "high", "low": "low", "both": "both"},
                            col=2.0, expand=True, scale=0.8, ref=wan_mode_dropdown_ref,
                            visible=_should_show_field("wan_mode")
                        ),
                        create_dropdown(
                            "wan_task",
                            "i2v-A14B",
                            {"i2v-A14B": "i2v-A14B","t2v-A14B": "t2v-A14B", },
                            col=2.5, expand=True, scale=0.8, ref=wan_task_dropdown_ref,
                            visible=_should_show_field("wan_task")
                        ),
                        #slider
                        create_textfield(
                            "sample_slider_range", "0.0, 1.0, 2.0",
                            hint_text="Slider sample range",
                            expand=True, col=2, scale=0.8,
                            ref=sample_slider_range_field_ref,
                            visible=False  # Invisible by default (only visible when slider checkbox is checked)
                        ),
                        create_dropdown(
                            "i2v_type",
                            "jump",
                            {"jump": "jump", "freeze": "freeze", "fade": "fade", "reverse": "reverse"},
                            col=1.5, expand=True, scale=0.8, ref=i2v_type_dropdown_ref,
                            visible=False  # Invisible by default (only visible when slider checkbox is checked)
                        ),
                        create_textfield(
                            "sample_each", "3",
                            hint_text="Sample each",
                            expand=True, col=1.5, scale=0.8,
                            ref=sample_each_field_ref,
                            visible=False  # Invisible by default (only visible when slider checkbox is checked)
                        ),
                        create_textfield(
                            "ref_downscale", 1,
                            hint_text="1=same, 2=half res",
                            tooltip="Spatial downscale factor for IC-LoRA references: 1=same resolution, 2=half resolution",
                            expand=True, col=1.5, scale=0.8,
                            ref=reference_downscale_field_ref,
                            visible=False  # Only visible when ic_lora is checked
                        ),
                    ], spacing=2),
                    # H3 visual_slider conditioning row: endpoint scale vs extrapolated teacher
                    ft.ResponsiveRow(controls=[
                        create_textfield(
                            "g_strength", "2.0",
                            hint_text="Endpoint direction scale (forced to 1.0 when cond_extp > 0)",
                            tooltip=(
                                "H3 visual slider guidance_strength (endpoint mode only)\n"
                                "Scales how far the +1 endpoint target extends past the\n"
                                "positive image's own conditioning direction.\n"
                                "\n"
                                "Ignored when cond_extp > 0: extrapolation mode requires\n"
                                "guidance_strength = 1.0 (the trainer enforces this)."
                            ),
                            expand=True, col=2, scale=0.8,
                            ref=h3_slider_g_strength_field_ref,
                            visible=False  # Only visible when H3 mode is visual_slider
                        ),
                        create_textfield(
                            "cond_extp", "0.0",
                            hint_text="0 = endpoints only; >0 trains m in [-x, +x] via teacher (needs g_strength 1.0)",
                            tooltip=(
                                "H3 visual slider conditioning_extrapolation\n"
                                "0.0: distill only the two image endpoints (+1/-1).\n"
                                "\n"
                                "> 0: each step draws m in [-x, +x], queries the frozen\n"
                                "teacher at the extrapolated sunny<->foggy conditioning\n"
                                "blend for that m, and calibrates the LoRA multiplier axis\n"
                                "continuously. Values > 1 also train beyond the endpoints\n"
                                "(e.g. 2.0 = 'extra foggy' at weight -2). Keeps sample_slider\n"
                                "_range within [-x, +x] for validation sampling.\n"
                                "Requires guidance_strength = 1.0 (auto-forced on save)."
                            ),
                            expand=True, col=2, scale=0.8,
                            ref=h3_cond_extrapolation_field_ref,
                            visible=False  # Only visible when H3 mode is visual_slider
                        ),
                        create_textfield(
                            "img_dir_scale", "4.0",
                            hint_text="Conditioning-axis rescale; 1.0 = raw pair difference (needs cond_extp > 0)",
                            tooltip=(
                                "H3 visual slider direction_scale\n"
                                "Same-scene image pairs sit only a few percent apart in\n"
                                "Qwen conditioning space, so the raw pair difference needs\n"
                                "|m| ~ 10+ for visible change. This rescales the axis so one\n"
                                "multiplier unit is a human-sized step: the endpoint images\n"
                                "sit at m = ±1/img_dir_scale (4.0 -> ±0.25).\n"
                                "\n"
                                "Applies to the whole direction: image rows AND per-side\n"
                                "text rows when positive/negative descriptors are filled.\n"
                                "Only used when cond_extp > 0 (musubi requires it)."
                            ),
                            expand=True, col=2, scale=0.8,
                            ref=h3_img_dir_scale_field_ref,
                            visible=False  # Only visible when H3 mode is visual_slider
                        ),
                    ], spacing=2),
                    # slider prompts row: positive (full width)
                    ft.ResponsiveRow(controls=[
                        create_textfield(
                            "positive", "a very sunny scene",
                            hint_text="Positive prompt (txt) / positive-side descriptor (visual)",
                            tooltip=(
                                "txt_slider: the full positive prompt.\n"
                                "\n"
                                "visual_slider: descriptor appended to the shared class\n"
                                "prompt for the POSITIVE image only, e.g.\n"
                                "  target_class: 'cinematic scene'\n"
                                "  positive:     'warm golden-hour grade'\n"
                                "-> Qwen sees 'cinematic scene, warm golden-hour grade'\n"
                                "next to the positive image, so the slider direction\n"
                                "spans the instruction rows as well as the image rows.\n"
                                "Leave empty for an image-only axis. The negative side\n"
                                "must be filled (or emptied) together with this one."
                            ),
                            expand=True, col=12 ,
                            ref=positive_field_ref,
                            visible=False  # Only visible when H3 mode is txt_slider or visual_slider
                        ),
                    ], spacing=2),
                    # slider prompts row: negative (full width)
                    ft.ResponsiveRow(controls=[
                        create_textfield(
                            "negative", "a very foggy scene",
                            hint_text="Negative prompt (txt) / negative-side descriptor (visual)",
                            tooltip=(
                                "txt_slider: the full negative prompt.\n"
                                "\n"
                                "visual_slider: descriptor appended to the shared class\n"
                                "prompt for the NEGATIVE image only; pairs with the\n"
                                "positive-side descriptor (both filled or both empty)."
                            ),
                            expand=True, col=12 ,
                            ref=negative_field_ref,
                            visible=False  # Only visible when H3 mode is txt_slider or visual_slider
                        ),
                    ], spacing=2),
                    ft.ResponsiveRow(controls=[
                        ft.Column([
                            ft.ResponsiveRow(controls=[
                                create_textfield("min_t", 0.9, hint_text="HIGH = 0.9 , LOW t2v = 0.0 ,i2v = 0.0", expand=True, col=6, scale=0.8, ref=min_t_field_ref, visible=_should_show_field("min_t")),
                                create_textfield("max_t", 1.000, hint_text="HIGH = 1.0 , LOW t2v = 0.875 ,i2v = 0.900 ,", expand=True, col=6, scale=0.8, ref=max_t_field_ref, visible=_should_show_field("max_t")),
                            ], spacing=2),
                            ft.ResponsiveRow(controls=[
                                create_textfield(
                                    "max_sequence_length", 768, expand=True, col=12, scale=0.8,
                                    ref=max_seq_len_field_ref, visible=_should_show_field("max_seq_len")
                                ),
                            ], spacing=2),
                            ft.ResponsiveRow(controls=[
                                ft.Checkbox(
                                    label="flux_shift",
                                    value=True,
                                    scale=0.8,
                                    ref=flux_shift_checkbox_ref,
                                    visible=_should_show_field("flux_shift"),
                                    col=6,
                                ),
                                ft.Checkbox(
                                    label="bypass_g_emb",
                                    value=True,
                                    scale=0.8,
                                    ref=bypass_g_emb_checkbox_ref,
                                    visible=_should_show_field("bypass_g_emb"),
                                    col=6,
                                ),
                            ], spacing=2),
                            ft.ResponsiveRow(controls=[
                                ft.Checkbox(
                                    label="lumina_shift",
                                    value=True,
                                    scale=0.8,
                                    ref=lumina_shift_checkbox_ref,
                                    visible=_should_show_field("lumina_shift"),
                                    col=12,
                                ),
                            ], spacing=2),
                            # SDXL rows
                            ft.ResponsiveRow(controls=[
                                ft.Checkbox(
                                    label="v_pred",
                                    value=True,
                                    scale=0.8,
                                    ref=v_pred_checkbox_ref,
                                    visible=_should_show_field("v_pred"),
                                    col=6,
                                ),
                                ft.Checkbox(
                                    label="d_est_loss",
                                    value=True,
                                    scale=0.8,
                                    ref=d_est_loss_checkbox_ref,
                                    visible=_should_show_field("d_est_loss"),
                                    col=6,
                                ),
                            ], spacing=2),
                            ft.ResponsiveRow(controls=[
                                create_textfield(
                                    "min_snr_gamma", 5, expand=True, col=6, scale=0.8,
                                    ref=min_snr_gamma_field_ref, visible=_should_show_field("min_snr_gamma")
                                ),
                                create_textfield(
                                    "unet_lr", 4e-5, expand=True, col=6, scale=0.8,
                                    ref=unet_lr_field_ref, visible=_should_show_field("unet_lr")
                                ),
                            ], spacing=2),
                            ft.ResponsiveRow(controls=[
                                create_textfield(
                                    "text_encoder_1_lr", 2e-5, expand=True, col=6, scale=0.8,
                                    ref=te1_lr_field_ref, visible=_should_show_field("te1_lr")
                                ),
                                create_textfield(
                                    "text_encoder_2_lr", 2e-5, expand=True, col=6, scale=0.8,
                                    ref=te2_lr_field_ref, visible=_should_show_field("te2_lr")
                                ),
                            ], spacing=2),
                        ], col=9, spacing=2, alignment=ft.MainAxisAlignment.START),
                    ], spacing=2, vertical_alignment=ft.CrossAxisAlignment.START),
                    # Adapter details row
                    ft.ResponsiveRow(controls=[
                        create_textfield("a_rank", 32, col=3, expand=True, ref=a_rank_field_ref, visible=not _should_show_field("rank")),
                        create_textfield("a_dtype", "bfloat16", col=3, expand=True, ref=a_dtype_field_ref, visible=not _should_show_field("rank")),
                        create_textfield("blocks_swap", 0, col=3, expand=True, ref=blocks_swap_field_ref, visible=not _should_show_field("rank")),
                        create_textfield("disable_bsfe", "true", col=3, expand=True, ref=disable_bsfe_field_ref, visible=not _should_show_field("rank")),
                    ], spacing=2),
                    # Musubi-specific adapter row
                    ft.ResponsiveRow(controls=[
                        create_textfield("rank", 32, col=1.5, expand=True, ref=rank_field_ref, visible=_should_show_field("rank")),
                        create_textfield("alpha", 32, col=1.5, expand=True, ref=alpha_field_ref, visible=_should_show_field("alpha")),
                        create_textfield("factor", 4, col=2, expand=True, ref=factor_field_ref, visible=False),  # lokr-only; handled by visibility spec
                        create_textfield("network_dropout", 0.0, col=2, expand=True, ref=network_dropout_field_ref, visible=_should_show_field("network_dropout")),
                        create_textfield("caption_dropout_rate", 0.0, col=2, expand=True, ref=caption_dropout_rate_field_ref, visible=_should_show_field("caption_dropout_rate")),
                        create_textfield("first_frame_conditioning_p", 0.5, col=3, expand=True, ref=first_frame_conditioning_p_ltx2_field_ref, visible=_should_show_field("first_frame_conditioning_p_ltx2")),
                    ], spacing=2),
                ]),
                    padding=ft.Padding.all(10),
                    border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                    border_radius=ft.BorderRadius.all(10),
                    bgcolor=ft.Colors.with_opacity(0.06, ft.Colors.WHITE),
                )
            ], col=6), # Model Configuration column set to 6
            ft.Column([
                # Dataset Selection title with refresh button
                ft.Row(
                    [
                        ft.Text("Dataset Selection", size=16, weight=ft.FontWeight.BOLD),
                        refresh_button,
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                ft.Divider(height=5, thickness=1),
                # with_dataset_suffix input field (shared, above the 3 dataset blocks) + Check button on the right
                ft.Row(
                    [
                        create_textfield(
                            "with_dataset_suffix", "",
                            expand=True,
                            ref=dataset_suffix_field_ref,
                        ),
                        ft.TextButton(
                            "Check",
                            on_click=on_check_click,
                            tooltip="Check datasets",
                        ),
                    ],
                    expand=True,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                # 3 dataset columns side by side
                ft.Row(
                    [
                        ft.Container(
                            content=dataset_1_block,
                            expand=True,
                            padding=ft.Padding.all(5),
                            border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                            border_radius=ft.BorderRadius.all(10),
                        ),
                        ft.Container(
                            content=dataset_2_block,
                            expand=True,
                            padding=ft.Padding.all(5),
                            border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                            border_radius=ft.BorderRadius.all(10),
                        ),
                        ft.Container(
                            content=dataset_3_block,
                            expand=True,
                            padding=ft.Padding.all(5),
                            border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                            border_radius=ft.BorderRadius.all(10),
                        ),
                    ],
                    spacing=10,
                    expand=True,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
                # Check text below the dataset blocks
                ft.Text(
                    ref=dataset_check_text_ref,
                    value="",
                    size=12,
                    color=ft.Colors.GREY_400,
                    visible=False,  # Shown once Check is pressed
                ),
            ], col=6),
        ], spacing=20, vertical_alignment=ft.CrossAxisAlignment.START)
    )
    page_controls.append(ft.Divider(height=5, color=ft.Colors.TRANSPARENT))

    # --- Training & Misc Settings (Two Columns) ---
    standard_training_section = ft.ResponsiveRow([
            ft.Column([
                *add_section_title("Training settings"),
                # Two sub-columns within Training settings
                ft.Container(
                    content=ft.ResponsiveRow(controls=[
                        ft.Column([
                            create_textfield("epochs", 1000, expand=True),
                            create_textfield("pipeline_stages", 1, expand=True),
                            create_textfield("gradient_clipping", 1.0, expand=True),
                            create_textfield(
                                "caption_drop", 0, expand=True,
                                data="uncond_fraction",
                                keyboard_type=ft.KeyboardType.NUMBER,
                                tooltip="Caption dropout (diffusion-pipe): fraction of training samples that "
                                        "use the empty-caption (unconditional) text embeddings. 0 disables. "
                                        "Typical: 0.05-0.15. Saved as uncond_fraction.",
                            ),
                        ], col=6, spacing=6),
                        ft.Column([
                            create_textfield("warmup_steps", 0, expand=True),
                            create_textfield("micro_batch_size_per_gpu", 1, expand=True, fill_color="#232A2C"),
                            create_textfield("gradient_accumulation_steps", 1, expand=True, fill_color="#232A2C"),
                            # alternate_blocks + manual block-exclusion spec in
                            # one row. The spec ('4-10, 7-14') is converted to
                            # [adapter] exclude_modules on save; checking the
                            # box (skip_alternate_blocks) supersedes it.
                            ft.ResponsiveRow(controls=[
                                create_checkbox(
                                    "alternate_blocks", False, "alternate_blocks",
                                    col=5, scale=0.8, align="left",
                                    margin=ft.Margin.only(left=-6)
                                ),
                                create_textfield(
                                    "Exclude blocks", "",
                                    col=7, expand=True,
                                    ref=exclude_blocks_field_ref,
                                    data="exclude_blocks",
                                    hint_text="e.g. 4-10, 7-14",
                                    tooltip="Manually exclude transformer blocks from LoRA "
                                            "training. Accepts ranges and comma lists, e.g. "
                                            "'4-10, 7-14'. Saved as [adapter] exclude_modules. "
                                            "Ignored when alternate_blocks is checked. A raw "
                                            "regex is also accepted.",
                                ),
                            ], spacing=2, ref=exclude_blocks_row_ref,
                               visible=not _should_show_field("exclude_modules")),
                            ft.ResponsiveRow(controls=[
                                create_dropdown(
                                    "lr_scheduler",
                                    "constant",
                                    {"constant": "constant", "linear": "linear", "cosine": "cosine"},
                                    expand=True, col=6, scale=0.8
                                ),
                                create_dropdown(
                                    "activation_checkpointing",
                                    "unsloth",
                                    {"unsloth": "unsloth", "false": "off"},
                                    expand=True, col=6, scale=0.8
                                ),
                            ], spacing=2),
                        ], col=6, spacing=6),
                    ], spacing=6),
                    padding=ft.Padding.all(10),
                    border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                    border_radius=ft.BorderRadius.all(10),
                ),
            ], col=6),

            ft.Column([
                *add_section_title("Misc settings"),
                ft.Container(
                    content=ft.Column([
                        ft.ResponsiveRow(controls=[
                            create_textfield("save_every_n_epochs", 5, col=4, expand=True),
                            create_textfield("checkpoint_every_n_minutes", 10, col=4, expand=True),
                            create_textfield("caching_batch_size", 1, col=4, expand=True),
                        ], spacing=4),
                        ft.ResponsiveRow(controls=[
                            create_dropdown(
                                "save_dtype",
                                "bfloat16",
                                {"bfloat16": "bfloat16", "float16": "float16", "float32": "float32"},
                                col=4, expand=True, scale=0.8
                            ),
                            create_dropdown(
                                "partition_method",
                                "parameters",
                                {"parameters": "parameters", "uniform": "uniform", "manual": "manual"},
                                col=4, expand=True, scale=0.8
                            ),
                            create_dropdown(
                                "video_clip_mode",
                                "single_beginning",
                                {"single_beginning": "single_beginning", "single_middle": "single_middle", "multiple_overlapping": "multiple_overlapping"},
                                col=4, expand=True, scale=0.8
                            ),
                        ], spacing=4),
                        ft.ResponsiveRow(controls=[
                            create_textfield("steps_per_print", 1, col=4, expand=True),
                        ], spacing=4),
                    ], spacing=6),
                    padding=ft.Padding.all(10),
                    border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                    border_radius=ft.BorderRadius.all(10),
                ),
            ], col=6),
        ], spacing=12, vertical_alignment=ft.CrossAxisAlignment.START, ref=standard_training_section_ref)

    # Determine initial visibility based on default trainer (not model)
    default_trainer = trainer_dropdown_ref.current.value if trainer_dropdown_ref.current else None
    uses_musubi_ui = (default_trainer == "musubi")
    standard_training_section.visible = not uses_musubi_ui
    page_controls.append(standard_training_section)

    # --- Eval & Optimizer Settings (Two Columns) ---
    standard_eval_optimizer_section = ft.ResponsiveRow([
            # Eval settings column
            ft.Column([
                *add_section_title("Eval settings"),
                ft.Container(
                    content=ft.ResponsiveRow(controls=[
                        ft.Column([
                            create_textfield("eval_every_n_epochs", 1, expand=True),
                            ft.Checkbox(label="eval_before_first_step", value=True, scale=0.8),

                        ], col=6, spacing=6),
                        ft.Column([
                            create_textfield("eval_micro_batch_size_per_gpu", 1, expand=True, fill_color="#232A2C"),
                            create_textfield("eval_gradient_accumulation_steps", 1, expand=True, fill_color="#232A2C"),
                        ], col=6, spacing=6),
                    ], spacing=6),
                    padding=ft.Padding.all(10),
                    border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                    border_radius=ft.BorderRadius.all(10),
                ),
            ], col=6),

            # Optimizer settings column
            ft.Column([
                *add_section_title("Optimizer"),
                ft.Container(
                    content=ft.Column([
                        ft.ResponsiveRow(controls=[
                            create_dropdown(
                                "optimizer_type",
                                "adamw_optimi",
                                ofc.OPTIMIZER_OPTIONS,
                                col=12,
                                expand=True,
                                ref=optimizer_type_dropdown_ref,
                                on_change=lambda e: on_optimizer_type_change(e),
                            ),
                        ], spacing=4),
                        ft.ResponsiveRow(controls=[
                            create_textfield("lr", 2e-5, col=3, expand=True, ref=lr_field_ref),
                            create_textfield("betas", "[0.9, 0.99]", col=3, expand=True, ref=betas_field_ref),
                            create_textfield("weight_decay", 0.01, col=3, expand=True, ref=weight_decay_field_ref),
                            create_textfield("eps", 1e-8, col=3, expand=True, ref=eps_field_ref),
                        ], spacing=4),
                        # Prodigy-specific row (hidden by default)
                        ft.ResponsiveRow(controls=[
                            create_textfield("beta3", "None", col=3, expand=True, ref=beta3_field_ref),
                            create_textfield("d0", "1e-6", col=3, expand=True, ref=d0_field_ref),
                            create_textfield("d_coef", "1.0", col=3, expand=True, ref=d_coef_field_ref),
                            create_textfield("schedulefree_c", "0.0", col=3, expand=True, ref=schedulefree_c_field_ref),
                        ], spacing=4, ref=prodigy_row_ref, visible=False),
                        # Automagic-specific row (hidden by default)
                        ft.ResponsiveRow(controls=[
                            create_textfield("min_lr", "1e-7", col=2, expand=True, ref=min_lr_field_ref),
                            create_textfield("max_lr", "1e-3", col=2, expand=True, ref=max_lr_field_ref),
                            create_textfield("lr_bump", "1e-6", col=2, expand=True, ref=lr_bump_field_ref),
                            create_textfield("clip_threshold", "1.0", col=2, expand=True, ref=clip_threshold_field_ref),
                            ft.Checkbox(label="do_paramiter_swapping", value=False, col=2, ref=do_paramiter_swapping_field_ref),
                            create_textfield("paramiter_swapping_factor", "0.1", col=2, expand=True, ref=paramiter_swapping_factor_field_ref),
                        ], spacing=4, ref=automagic_row_ref, visible=False),
                        # Automagic3-specific row (ostris/ai-toolkit automagic3)
                        ft.ResponsiveRow(controls=[
                            create_textfield(
                                "polarity_history", "8", col=3, expand=True,
                                ref=polarity_history_field_ref,
                                tooltip="Automagic3: sign-history window H (2-64). Longer "
                                        "windows react more slowly but with more decisive votes.",
                            ),
                            ft.Checkbox(
                                label="fused", value=False, col=3,
                                ref=fused_checkbox_ref,
                                tooltip="Automagic3: update each parameter inside the backward "
                                        "pass (upstream default: on). Bypasses gradient clipping "
                                        "and the NaN guard; use only with "
                                        "gradient_accumulation_steps = 1.",
                            ),
                        ], spacing=4, ref=automagic3_row_ref, visible=False),
                    ], spacing=6),
                    padding=ft.Padding.all(10),
                    border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                    border_radius=ft.BorderRadius.all(10),
                ),
                # Monitoring (WandB) section under Optimizer
                *add_section_title("Monitoring"),
                ft.Container(
                    content=ft.Column([
                        ft.ResponsiveRow(controls=[
                            ft.Checkbox(label="enable_wandb", value=False, scale=0.85),
                        ], spacing=4),
                        ft.ResponsiveRow(controls=[
                            create_textfield("wandb_api_key", "", col=12, expand=True),
                        ], spacing=4),
                        ft.ResponsiveRow(controls=[
                            create_textfield("wandb_tracker_name", "", col=12, expand=True),
                        ], spacing=4),
                        ft.ResponsiveRow(controls=[
                            create_textfield("wandb_run_name", "", col=12, expand=True),
                        ], spacing=4),
                    ], spacing=6),
                    padding=ft.Padding.all(10),
                    border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.GREY_600)),
                    border_radius=ft.BorderRadius.all(10),
                ),
            ], col=6),
        ], spacing=12, vertical_alignment=ft.CrossAxisAlignment.START, ref=standard_eval_optimizer_section_ref)

    standard_eval_optimizer_section.visible = not uses_musubi_ui
    page_controls.append(standard_eval_optimizer_section)

    # --- Musubi Custom Training Settings ---
    musubi_custom_section = get_musubi_training_settings(
        ref=musubi_custom_section_ref,
        attn_chunking_ref=attn_chunking_checkbox_ref,
        blank_preservation_ref=blank_preservation_checkbox_ref,
        blank_preservation_args_ref=blank_preservation_args_field_ref,
        dop_ref=dop_checkbox_ref,
        dop_args_ref=dop_args_field_ref,
        prior_divergence_ref=prior_divergence_checkbox_ref,
        prior_divergence_args_ref=prior_divergence_args_field_ref,
        crepa_ref=crepa_checkbox_ref,
        crepa_mode_ref=crepa_mode_dropdown_ref,
        crepa_args_ref=crepa_args_field_ref,
        self_flow_ref=self_flow_checkbox_ref,
        self_flow_args_ref=self_flow_args_field_ref,
        cts_lambda_ref=cts_lambda_checkbox_ref,
        cts_lambda_args_ref=cts_lambda_args_field_ref,
        forward_xm_ref=forward_xm_checkbox_ref,
        forward_xm_args_ref=forward_xm_args_field_ref,
        extra_flags_ref=extra_flags_field_ref,
        audio_lr_rate_ref=audio_lr_rate_ref,
        sync_visibility_func=sync_dependent_field_visibility,
    )
    musubi_custom_section.visible = uses_musubi_ui
    # hidden + expand=True renders as a stretched grey box on flet 1.x
    musubi_custom_section.expand = uses_musubi_ui
    page_controls.append(musubi_custom_section)

    container = ft.Container(
        content=ft.Column(
            controls=page_controls,
            spacing=8, # Slightly reduced spacing between controls/sections
            scroll=ft.ScrollMode.AUTO,
        ),
        expand=True, # Allow container to take full height
        padding=ft.Padding.all(5)
    )
    # Expose the 3 independent dataset blocks (only Dataset 1 is checked for selected dataset)
    container.dataset_1_block = dataset_1_block
    container.dataset_2_block = dataset_2_block
    container.dataset_3_block = dataset_3_block
    # Expose the shared dataset_suffix field for later use
    container.dataset_suffix_field_ref = dataset_suffix_field_ref
    container.dataset_suffix_value = dataset_suffix_value
    container.dataset_check_text_ref = dataset_check_text_ref
    # For backward compatibility, also expose as dataset_block (points to dataset_1)
    container.dataset_block = dataset_1_block

    # Initialize model type options based on default trainer (diffusion-pipe)
    # Filter out ltx-video-2 and wan22 from initial options since default trainer is diffusion-pipe
    if trainer_dropdown_ref and trainer_dropdown_ref.current and model_type_dropdown_ref and model_type_dropdown_ref.current:
        default_trainer = trainer_dropdown_ref.current.value
        if default_trainer == "musubi":
            # Show ltx-video-2, wan22, and minimaxH3 models
            musubi_models = {k: v for k, v in settings.dpipe_model_dict.items()
                          if "ltx-video-2" in k.lower() or "wan22" in k.lower()}
            musubi_models["minimaxH3"] = "minimaxH3"
            if musubi_models:
                model_type_dropdown_ref.current.options = [
                    ft.dropdown.Option(key=k, text=v) for k, v in musubi_models.items()
                ]
                first_model = list(musubi_models.keys())[0]
                model_type_dropdown_ref.current.value = first_model
        else:
            # Show all models except ltx-video-2 (wan22 works with both trainers)
            dpipe_models = {k: v for k, v in settings.dpipe_model_dict.items()
                          if "ltx-video-2" not in k.lower()}
            if dpipe_models:
                model_type_dropdown_ref.current.options = [
                    ft.dropdown.Option(key=k, text=v) for k, v in dpipe_models.items()
                ]
                # Keep the default model from settings if it's in the filtered list
                default_model = settings.train_def_model
                if default_model in dpipe_models:
                    model_type_dropdown_ref.current.value = default_model
                else:
                    model_type_dropdown_ref.current.value = list(dpipe_models.keys())[0]

    _register_visibility(container)
    apply_visibility()

    return container
