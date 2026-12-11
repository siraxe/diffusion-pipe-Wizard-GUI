"""
Centralized model field configuration for training UI.
Maps model names to their field visibility and default values.
"""

# Centralized model configuration: defines visibility, aliases, and defaults for each model
MODEL_CONFIG = {
    "anima": {
        "aliases": ["anima"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": True,
            "llm_path": True,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "llm_adapter_lr": True,
        },
        "defaults": {
            "transformer_path": "models/anima/anima-preview.safetensors",
            "vae_path": "models/vae/qwen_image_vae.safetensors",
            "llm_path": "models/text_encoders/qwen_3_06b_base.safetensors",
            "llm_adapter_lr": "0",
        },
        "transformer_dtype": "None",
    },
    "sdxl": {
        "aliases": ["sdxl"],
        "show_fields": {
            "model_path": True,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "min_t": False,
            "max_t": False,
            "max_seq_len": False,
            "flux_shift": False,
            "bypass_g_emb": False,
            "lumina_shift": False,
            "float8_e5m2": False,
            "longcat_float8": False,
            "max_llama3_seq_len": False,
            "hidream_4bit": False,
            "hidream_tdtype": False,
            "v_pred": True,
            "d_est_loss": True,
            "min_snr_gamma": True,
            "unet_lr": True,
            "te1_lr": True,
            "te2_lr": True,
        },
        "defaults": {
            "model_path": "models/sdxl/sd_xl_base_1.0_0.9vae.safetensors",
            "v_pred": True,
            "d_est_loss": True,
            "min_snr_gamma": "5",
            "unet_lr": "4e-5",
            "te1_lr": "2e-5",
            "te2_lr": "2e-5",
        },
        "timestep_sm": "None",
        "transformer_dtype": "None",
    },
    "ltx-video-2": {
        "aliases": ["ltx-video-2", "ltx2"],
        "show_fields": {
            "model_path": True,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": True,
            "vae_path": False,
            "vae_audio_path": False,
            "tokenizer_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "min_t": False,
            "max_t": False,
            "max_seq_len": False,
            "flux_shift": False,
            "bypass_g_emb": False,
            "lumina_shift": False,
            "float8_e5m2": False,
            "longcat_float8": False,
            "llama3_path_field": False,
            "max_llama3_seq_len": False,
            "hidream_4bit": False,
            "hidream_tdtype": False,
            "v_pred": False,
            "d_est_loss": False,
            "min_snr_gamma": False,
            "unet_lr": False,
            "te1_lr": False,
            "te2_lr": False,
            "ltx_mode": True,
            "target_fps": True,
            "frame_extraction": True,
            "separate_audio_buckets": True,
            "flash_attn": True,
            "use_mask": True,
            "gradient_checkpointing": True,
            "t_type": True,
            "ltx_2_3": True,
            "sample_slider_range": True,
            "rank": True,
            "alpha": True,
            "dropout": True,
            "network_dropout": True,
            "caption_dropout_rate": True,
            "first_frame_conditioning_p_ltx2": True,
            "dtype": False,
            "transformer_dtype": False,
            "timestep_sm": False,
            "load_text_encoder_in_8bit": True,
        },
        "defaults": {
            "model_path": "models/ltx2/ltx-2.3-22b-dev.safetensors",
            "text_encoder_path": "models/text_encoders/gemma3",
            "ltx_mode": "video",
            "target_fps": "25",
            "frame_extraction": "head",
            "gradient_checkpointing": True,
            "slider": False,
            "sample_slider_range": "-2.0, -1.0, 0.0, 1.0, 2.0",
            "rank": "32",
            "alpha": "32",
            "dropout": "0.0",
            "network_dropout": "0.0",
            "caption_dropout_rate": "0.0",
            "first_frame_conditioning_p_ltx2": "0.1",
            "load_text_encoder_in_8bit": True,
        },
        "timestep_sm": "logit_normal",
        "transformer_dtype": "float8",
    },
    "minimaxH3": {
        "aliases": ["minimaxh3", "minimax-h3", "minimax_h3", "mmh3"],
        "show_fields": {
            "model_path": True,
            "adapter_path": True,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": True,
            "vae_path": True,
            "vae_audio_path": True,
            "tokenizer_path": True,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "min_t": False,
            "max_t": False,
            "max_seq_len": False,
            "flux_shift": False,
            "bypass_g_emb": False,
            "lumina_shift": False,
            "float8_e5m2": False,
            "longcat_float8": False,
            "max_llama3_seq_len": False,
            "hidream_4bit": False,
            "hidream_tdtype": False,
            "v_pred": False,
            "d_est_loss": False,
            "min_snr_gamma": False,
            "unet_lr": False,
            "te1_lr": False,
            "te2_lr": False,
            "h3_training_mode": True,
            "h3_target": True,
            "target_class": True,
            "latent_FHW": True,
            "positive": True,
            "negative": True,
            "ltx_mode": False,
            "target_fps": False,
            "frame_extraction": True,
            "separate_audio_buckets": False,
            "flash_attn": True,
            "use_mask": True,
            "gradient_checkpointing": True,
            "t_type": False,
            "ltx_2_3": False,
            "sample_slider_range": False,
            "rank": True,
            "alpha": True,
            "dropout": True,
            "network_dropout": True,
            "caption_dropout_rate": True,
            "first_frame_conditioning_p_ltx2": False,
            "dtype": False,
            "transformer_dtype": False,
            "timestep_sm": False,
            "load_text_encoder_in_8bit": True,
            "nf4_te": True,
        },
        "defaults": {
            "model_path": "models/MiniMax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "adapter_path": "models/MiniMax-H3/minimax_h3_training_adapter_v2.safetensors",
            "text_encoder_path": "models/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
            "vae_path": "models/vae/minimax_h3_video_vae_fp16.safetensors",
            "vae_audio_path": "models/vae/minimax_h3_audio_vae_fp32.safetensors",
            "tokenizer_path": "models/MiniMax-H3/tokenizer",
            "h3_training_mode": "fl2va",
            "h3_target": "all",
            "target_class": "cinematic scene",
            "latent_FHW": "2,12,20",
            "positive": "a very sunny scene",
            "negative": "a very foggy scene",
            "frame_extraction": "uniform",
            "gradient_checkpointing": True,
            "rank": "16",
            "alpha": "16",
            "dropout": "0.0",
            "network_dropout": "0.0",
            "caption_dropout_rate": "0.0",
            "load_text_encoder_in_8bit": True,
            "nf4_te": False,
        },
        "timestep_sm": "logit_normal",
        "transformer_dtype": "float8",
    },
    "ltx-video": {
        "aliases": ["ltx-video", "ltx"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": True,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": True,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": True,
            "first_frame_conditioning_p": True,
        },
        "defaults": {
            "diffusers_path": "models/LTX-Video",
            "single_file_path": "models/LTX-Video/ltx-video-2b-v0.9.1.safetensors",
            "first_frame_conditioning_p": "0.0",
        },
        "timestep_sm": "logit_normal",
    },
    "wan22": {
        "aliases": ["wan22"],
        "show_fields": {
            "model_path": False,
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": True,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "min_t": True,
            "max_t": True,
            "max_seq_len": False,
            "flux_shift": False,
            "bypass_g_emb": False,
            "lumina_shift": False,
            "float8_e5m2": False,
            "longcat_float8": False,
            "max_llama3_seq_len": False,
            "hidream_4bit": False,
            "hidream_tdtype": False,
            "v_pred": False,
            "d_est_loss": False,
            "min_snr_gamma": False,
            "unet_lr": False,
            "te1_lr": False,
            "te2_lr": False,
            "wan_mode": False,  # diffusion-pipe doesn't use wan_mode
            "wan_task": False,  # diffusion-pipe doesn't use wan_task
            "load_text_encoder_in_8bit": True,
            "gradient_checkpointing": True,
            "dropout": False,
            "first_frame_conditioning_p_ltx2": False,
        },
        "defaults": {
            "ckpt_path": "models/Wan2.2-I2V-A14B",
            "transformer_path": "models/Wan2.2-I2V-A14B/high_noise_model",
            "rank": 32,
            "alpha": 32,
        },
        "timestep_sm": "logit_normal",
        "transformer_dtype": "float8",
    },
    "_wan22": {
        "aliases": ["_wan22"],
        "show_fields": {
            "model_path": False,
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": True,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "min_t": True,
            "max_t": True,
            "max_seq_len": False,
            "flux_shift": False,
            "bypass_g_emb": False,
            "lumina_shift": False,
            "float8_e5m2": False,
            "longcat_float8": False,
            "max_llama3_seq_len": False,
            "hidream_4bit": False,
            "hidream_tdtype": False,
            "v_pred": False,
            "d_est_loss": False,
            "min_snr_gamma": False,
            "unet_lr": False,
            "te1_lr": False,
            "te2_lr": False,
            "wan_mode": True,  # musubi uses wan_mode in main config (though mostly in musubi section)
            "wan_task": True,  # musubi uses wan_task in main config (though mostly in musubi section)
            "load_text_encoder_in_8bit": True,
            "gradient_checkpointing": True,
            "dropout": False,
            "first_frame_conditioning_p": False,  # musubi doesn't use this
            "first_frame_conditioning_p_ltx2": False,
        },
        "defaults": {
            "ckpt_path": "models/Wan2.2-I2V-A14B",
            "transformer_path": "models/Wan2.2-I2V-A14B/high_noise_model",
            "wan_mode": "high",
            "wan_task": "t2v-A14B",  # Default to T2V for musubi
            "rank": 32,
            "alpha": 32,
        },
        "timestep_sm": "logit_normal",
        "transformer_dtype": "float8",
    },
    "wan": {
        "aliases": ["wan"],
        "show_fields": {
            "model_path": False,
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": True,
            "ckpt_path": True,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "8_bit_te": True,
            "gradient_checkpointing": True,
            "dropout": False,
            "first_frame_conditioning_p_ltx2": False,
        },
        "defaults": {
            "ckpt_path": "models/Wan2.1-T2V-1.3B",
            "transformer_path": "models/wan/wan2.1_t2v_1.3B_bf16.safetensors",
            "llm_path": "models/wan/wrapper/umt5-xxl-enc-bf16.safetensors",
            "rank": 32,
            "alpha": 32,
        },
        "timestep_sm": "logit_normal",
    },
    "auraflow": {
        "aliases": ["auraflow"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": True,
            "vae_path": True,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "max_seq_len": True,
        },
        "defaults": {
            "transformer_path": "models/auraflow/pony-v7-base.safetensors",
            "text_encoder_path": "models/auraflow/umt5_auraflow.fp16.safetensors",
            "vae_path": "models/auraflow/sdxl_vae.safetensors",
        },
        "timestep_sm": "logit_normal",
    },
    "chroma": {
        "aliases": ["chroma"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": True,
            "transformer_path": False,
            "transformer_path_full": True,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "flux_shift": True,
        },
        "defaults": {
            "diffusers_path": "models/chroma/FLUX.1-dev",
            "transformer_path_full": "models/chroma/Chroma1-HD.safetensors",
            "flux_shift": True,
        },
    },
    "flux": {
        "aliases": ["flux"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": True,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "flux_shift": True,
            "bypass_g_emb": True,
        },
        "defaults": {
            "diffusers_path": "models/FLUX.1-dev",
            "transformer_path": "models/flux-dev-single-files/flux1-kontext-dev.safetensors",
            "flux_shift": True,
        },
    },
    "flux2": {
        "aliases": ["flux2"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": True,
        },
        "defaults": {
            "diffusion_model": "models/FLUX.2-dev/flux2-dev.safetensors",
            "vae": "models/vae/flux2-vae.safetensors",
            "text_encoders": "models/text_encoders/mistral_3_small_flux2_fp8.safetensors",
            "shift": "3",
        },
        "timestep_sm": "logit_normal",
    },
    "flux2_klein_4b": {
        "aliases": ["flux2_klein_4b"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": True,
        },
        "defaults": {
            "diffusion_model": "models/FLUX.2-klein-4B/flux-2-klein-base-4b.safetensors",
            "vae": "models/vae/flux2-vae.safetensors",
            "text_encoders": "models/text_encoders/qwen_3_4b.safetensors",
            "shift": "3",
        },
        "timestep_sm": "logit_normal",
    },
    "flux2_klein_9b": {
        "aliases": ["flux2_klein_9b"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": True,
        },
        "defaults": {
            "diffusion_model": "models/FLUX.2-klein-9B/flux-2-klein-base-9b.safetensors",
            "vae": "models/vae/flux2-vae.safetensors",
            "text_encoders": "models/text_encoders/qwen_3_8b.safetensors",
            "shift": "3",
        },
        "timestep_sm": "logit_normal",
    },
    # Flux3 (klein). Same ComfyUI-format file layout as Flux2 (diffusion_model /
    # vae / text_encoders), but the text encoder is Qwen3-VL-4B loaded with
    # type = 'flux3'. The trainer type written to the TOML is 'flux3'
    # (last_config.toml converts flux3_klein -> flux3).
    "flux3_klein": {
        "aliases": ["flux3_klein", "flux3"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": True,
            "control_noise": True,
            "paired_shift": True,
        },
        "defaults": {
            "diffusion_model": "models/comfy/flux3_image_klein_bf16.safetensors",
            "vae": "models/vae/flux2-vae.safetensors",
            "text_encoders": "models/text_encoders/qwen3vl_4b_bf16.safetensors",
            "shift": "6.93",
            "control_noise": "0.05",
            "paired_shift": "",
        },
        "timestep_sm": "logit_normal",
    },
    # Fibo 2.0 (Bria). Same ComfyUI-format file layout as Flux2/Flux3
    # (diffusion_model / vae / text_encoders), but the text encoder is
    # Qwen3-VL-4B loaded with type = 'fibo2'. The trainer type is 'fibo2'
    # directly. shift defaults to the official sampling setting's effective
    # value exp(1.15) ~= 3.158 (ComfyUI stores mu = 1.15).
    "fibo2": {
        "aliases": ["fibo2"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": True,
            "text_length": True,
        },
        "defaults": {
            "diffusion_model": "models/comfy/fibo2_dev_bf16.safetensors",
            "vae": "models/vae/flux2-vae.safetensors",
            "text_encoders": "models/text_encoders/qwen3vl_4b_bf16.safetensors",
            "shift": "3.158",
            "text_length": "",
        },
        "timestep_sm": "logit_normal",
    },
    "sd3": {
        "aliases": ["sd3"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": True,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "flux_shift": True,
        },
        "defaults": {
            "diffusers_path": "models/stable-diffusion-3.5-medium",
            "flux_shift": True,
        },
    },
    "lumina": {
        "aliases": ["lumina", "lumina_2"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": True,
            "llm_path": True,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
        },
        "defaults": {
            "transformer_path": "models/lumina2/lumina_2_model_bf16.safetensors",
            "llm_path": "models/lumina2/gemma_2_2b_fp16.safetensors",
            "vae_path": "models/lumina2/flux_vae.safetensors",
            "lumina_shift": True,
        },
    },
    "z_image": {
        "aliases": ["z_image"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "z_image_diffusion_model": True,
        },
        "defaults": {
            "z_image_diffusion_model": "models/z_image_turbo/split_files/diffusion_models/z_image_turbo_bf16.safetensors",
            "z_image_vae": "models/z_image_turbo/split_files/vae/ae.safetensors",
            "z_image_text_encoders": "models/z_image_turbo/split_files/text_encoders/qwen_3_4b.safetensors",
            "z_image_merge_adapters": "models/z_image_turbo/zimage_turbo_training_adapter_v2.safetensors",
            "z_image_diffusion_model_dtype_fp8": False,
        },
    },
    "qwen_image": {
        "aliases": ["qwen_image"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": True,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": True,
            "vae_path": True,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
        },
        "defaults": {
            "diffusers_path": "models/Qwen-Image",
        },
        "timestep_sm": "logit_normal",
    },
    "qwen_image_plus": {
        "aliases": ["qwen_image_plus"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": True,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": True,
            "vae_path": True,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
        },
        "defaults": {
            "diffusers_path": "models/Qwen-Image-Edit-2509",
        },
        "timestep_sm": "logit_normal",
    },
    "qwen_image_2_1": {
        "aliases": ["qwen_image_2_1", "qwen_image_2.1", "qwen-image-2.1", "qwen_image_21"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            # Optional training adapter (Comfy-format LoRA) merged into the
            # base weights before training. When in use, the trainer defaults
            # cfg/guidance to 1.0 (the adapter already embeds guidance).
            "adapter_path": True,
        },
        "defaults": {
            "diffusion_model": "models/comfy/qwen_image_2.1_bf16.safetensors",
            "vae": "models/vae/qwen_image_2.1_vae_bf16.safetensors",
            "text_encoders": "models/text_encoders/qwen3vl_8b_bf16.safetensors",
        },
        "timestep_sm": "logit_normal",
        "transformer_dtype": "float8",
    },
    # MOSS-Image (diffusion-pipe): ComfyUI-format files like qwen_image_2_1.
    # The text encoder is Qwen3.5-9B loaded with type = 'moss_image'.
    "moss_image": {
        "aliases": ["moss_image", "moss-image"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": True,
            # LoRA block selection (adapter.exclude_modules). MOSS-Image uses
            # layers.0..41, so the friendly block spec maps to layers.N.*
            "exclude_modules": True,
        },
        "defaults": {
            "diffusion_model": "models/comfy/moss_image_base_bf16.safetensors",
            "vae": "models/vae/flux2-vae.safetensors",
            "text_encoders": "models/text_encoders/qwen3.5_9b_bf16.safetensors",
            "shift": "3",
        },
        "timestep_sm": "logit_normal",
        # The author recommends full bf16 for LoRA training; float8 is an
        # untested VRAM-saving option, so default to no diffusion dtype.
        "transformer_dtype": "None",
    },
    "cosmos": {
        "aliases": ["cosmos"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": True,
            "vae_path": True,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
        },
        "defaults": {
            "transformer_path": "models/cosmos/cosmos-1.0-diffusion-7b-text2world.pt",
            "text_encoder_path": "models/cosmos/oldt5_xxl_fp16.safetensors",
            "vae_path": "models/cosmos/cosmos_cv8x8x8_1.0.safetensors",
        },
    },
    "cosmos_predict2": {
        "aliases": ["cosmos_predict2"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": True,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": True,
            "single_file_path": False,
            "float8_e5m2": True,
        },
        "defaults": {
            "transformer_path": "models/Cosmos-Predict2-2B-Text2Image.pt",
            "t5_path": "models/oldt5_xxl_fp16.safetensors",
            "vae_path": "models/wan_2.1_vae.safetensors",
        },
    },
    "hunyuan-video": {
        "aliases": ["hunyuan-video"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": True,
            "llm_path": True,
            "ckpt_path": True,
            "clip_path": True,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
        },
        "defaults": {
            "ckpt_path": "models/HunyuanVideo/ckpts",
            "transformer_path": "models/hunyuan/hunyuan_video_720_cfgdistill_fp8_e4m3fn.safetensors",
            "vae_path": "models/hunyuan/hunyuan_video_vae_bf16.safetensors",
        },
        "timestep_sm": "logit_normal",
    },
    "hunyuan_image": {
        "aliases": ["hunyuan_image"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": True,
            "vae_path": True,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": True,
            "t5_path": False,
            "single_file_path": False,
        },
        "defaults": {
            "transformer_path": "models/hunyuan/hunyuanimage2.1.safetensors",
            "vae_path": "models/hunyuan/hunyuan_image_2.1_vae_fp16.safetensors",
            "text_encoder_path": "models/qwen_2.5_vl_7b.safetensors",
        },
    },
    "hidream": {
        "aliases": ["hidream"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": True,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": True,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "max_llama3_seq_len": True,
            "hidream_4bit": True,
            "hidream_tdtype": True,
            "flux_shift": True,
        },
        "defaults": {
            "diffusers_path": "models/HiDream-I1-Full",
            "llama3_path": "models/Meta-Llama-3.1-8B-Instruct",
            "max_llama3_seq_len": "128",
        },
    },
    "longcat": {
        "aliases": ["longcat"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": True,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": True,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "longcat_float8": True,
        },
        "defaults": {
            "transformer_path": "models/wan/LongCat_TI2V_comfy_bf16.safetensors",
        },
        "timestep_sm": "logit_normal",
    },
    "omnigen2": {
        "aliases": ["omnigen2"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": True,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "flux_shift": True,
        },
        "defaults": {
            "diffusers_path": "models/OmniGen2",
            "flux_shift": True,
        },
    },
    "krea2": {
        "aliases": ["krea2"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": False,
        },
        "defaults": {
            "diffusion_model": "models/krea2/krea2_raw.safetensors",
            "vae": "models/vae/qwen_image_vae.safetensors",
            "text_encoders": "models/text_encoders/qwen3vl_4b_bf16.safetensors",
        },
        "timestep_sm": "logit_normal",
    },
    # MiniMax H3 for the diffusion-pipe trainer (musubi variant is "minimaxH3").
    # Uses ComfyUI-format files; audio VAE reuses the vae_audio_path UI field
    # (written as `audio_vae` in the TOML). Like minimax_h3_image it offers an
    # optional Comfy-format training adapter (adapter_path UI field, written
    # as the `merge_adapters` TOML key).
    "minimax_h3": {
        "aliases": ["minimax_h3"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "vae_audio_path": True,
            "text_encoders": True,
            # Optional training adapter (Comfy-format LoRA) merged into the
            # base weights before training.
            "adapter_path": True,
            "train_audio": True,
            "shift": True,
            "image_shift": True,
            "cfg": True,
        },
        "defaults": {
            "diffusion_model": "models/MiniMax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "vae": "models/vae/minimax_h3_video_vae_fp16.safetensors",
            "vae_audio_path": "models/vae/minimax_h3_audio_vae_fp32.safetensors",
            "text_encoders": "models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "shift": "8",
            "image_shift": "1",
            "cfg": "4",
            "train_audio": True,
        },
        "timestep_sm": "uniform",
        "transformer_dtype": "None",
    },
    # MiniMax H3 Image (diffusion-pipe): stills-only sibling of minimax_h3.
    # No audio VAE, no shift/image_shift/cfg (timesteps come from the
    # checkpoint's 6-sigma PDD grid, no CFG). Like qwen_image_2_1 it offers an
    # optional Comfy-format training adapter (adapter_path UI field, written
    # as the 'adapter' TOML key) merged into the base weights before training.
    "minimax_h3_image": {
        "aliases": ["minimax_h3_image"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": False,
            "adapter_path": True,
        },
        "defaults": {
            "diffusion_model": "models/MiniMax-H3/minimax_h3_image_pruned_int8_convrot.safetensors",
            "vae": "models/vae/minimax_h3_image_vae_fp16.safetensors",
            "text_encoders": "models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        },
        "timestep_sm": "logit_normal",
        "transformer_dtype": "None",
    },
    # Ideogram 4 / 4.6 (diffusion-pipe): ComfyUI-format files. The trainer type
    # is 'ideogram4' for both versions; 4.6 checkpoints are detected by their
    # ref_latent_proj weights (which also switch the latent normalization).
    # Reference-image (edit) training uses the dataset control_path mechanism,
    # like Flux Kontext. The text encoder is Qwen3-VL-8B (type = 'ideogram4').
    "ideogram4": {
        "aliases": ["ideogram4", "ideogram_4", "ideogram46"],
        "show_fields": {
            "checkpoint_path": False,
            "diffusers_path": False,
            "transformer_path": False,
            "transformer_path_full": False,
            "text_encoder_path": False,
            "vae_path": False,
            "llm_path": False,
            "ckpt_path": False,
            "clip_path": False,
            "llama3_path": False,
            "byt5_path": False,
            "t5_path": False,
            "single_file_path": False,
            "diffusion_model": True,
            "vae": True,
            "text_encoders": True,
            "shift": True,
            # Std of the model's logit-normal sampling schedule (official
            # Ideogram 4.6 preset: std=2.25).
            "sigmoid_scale": True,
            # LoRA scope and timestep options (see the checkbox row below).
            "include_adaln": True,
            "approx_shift": True,
            # Optional training adapter (Comfy-format LoRA) merged into the
            # base weights before training.
            "adapter_path": True,
        },
        "defaults": {
            "diffusion_model": "models/comfy/ideogram_4.6_int8_convrot.safetensors",
            "vae": "models/vae/flux2-vae.safetensors",
            "text_encoders": "models/text_encoders/qwen3vl_8b_bf16.safetensors",
            "shift": "3",
            "sigmoid_scale": "2.25",
            "include_adaln": True,
            "approx_shift": False,
        },
        "timestep_sm": "logit_normal",
        "transformer_dtype": "float8",
    },
}


def normalize_model_name(model_name):
    """Normalize a model name to lowercase for comparison."""
    return str(model_name).strip().lower() if model_name else ""


# Normalized aliases for MiniMax H3, shared by the musubi ("minimaxH3") and
# diffusion-pipe ("minimax_h3") variants. The trainer disambiguates them.
_MINIMAX_H3_ALIASES = {"minimaxh3", "minimax-h3", "minimax_h3", "mmh3"}


def get_model_key(normalized_name, trainer=None):
    """Get the config key for a normalized model name by checking aliases.

    Args:
        normalized_name: Lowercased model name.
        trainer: Optional trainer ('diffusion-pipe' or 'musubi'). Required to
            disambiguate MiniMax H3, which exists for both trainers.
    """
    if normalized_name in _MINIMAX_H3_ALIASES and trainer is not None:
        return "minimaxH3" if str(trainer).strip().lower() == "musubi" else "minimax_h3"
    for key, config in MODEL_CONFIG.items():
        if normalized_name in config.get("aliases", []):
            return key
    return None


def get_model_config(model_name, trainer=None):
    """Get the full config dict for a model name."""
    normalized = normalize_model_name(model_name)
    key = get_model_key(normalized, trainer)
    return MODEL_CONFIG.get(key) if key else None


def get_field_visibility(model_name, trainer=None):
    """Get the show_fields dict for a model."""
    config = get_model_config(model_name, trainer)
    return config.get("show_fields", {}) if config else {}


def get_field_defaults(model_name, trainer=None):
    """Get the defaults dict for a model."""
    config = get_model_config(model_name, trainer)
    return config.get("defaults", {}) if config else {}


# Default field visibility values (used to ensure all models have complete field definitions)
DEFAULT_FIELD_VISIBILITY = {
    # Path fields
    "model_path": False,
    "adapter_path": False,
    "train_audio": False,
    "diffusers_path": False,
    "transformer_path": False,
    "transformer_path_full": False,
    "text_encoder_path": False,
    "vae_path": False,
    "vae_audio_path": False,
    "tokenizer_path": False,
    "llm_path": False,
    "ckpt_path": False,
    "clip_path": False,
    "llama3_path": False,
    "byt5_path": False,
    "t5_path": False,
    "single_file_path": False,
    # Special fields
    "min_t": False,
    "max_t": False,
    "max_seq_len": False,
    "flux_shift": False,
    "bypass_g_emb": False,
    "lumina_shift": False,
    "float8_e5m2": False,
    "longcat_float8": False,
    "max_llama3_seq_len": False,
    "hidream_4bit": False,
    "hidream_tdtype": False,
    # SDXL-specific  fields
    "v_pred": False,
    "d_est_loss": False,
    "min_snr_gamma": False,
    "unet_lr": False,
    "te1_lr": False,
    "te2_lr": False,
    "llm_adapter_lr": False,
    # LTX2-specific mode dropdown
    "h3_training_mode": False,
    "h3_target": False,
    "target_class": False,
    "latent_FHW": False,
    "positive": False,
    "negative": False,
    "ltx_mode": False,
    "target_fps": False,
    "wan_mode": False,
    "wan_task": False,
    "frame_extraction": False,
    "separate_audio_buckets": False,
    "flash_attn": False,
    "use_mask": False,
    "gradient_checkpointing": False,
    "first_frame_conditioning_p": False,
    # LTX2-specific adapter fields
    "rank": False,
    "alpha": False,
    "dropout": False,
    "network_dropout": False,
    "caption_dropout_rate": False,
    "first_frame_conditioning_p_ltx2": False,
    # LTX2-specific precision fields
    "mixed_precision_mode": False,
    "fp8_base": False,
    "fp8_scaled": False,
    "load_text_encoder_in_8bit": False,
    "nf4_te": False,
    "attn_chunking": False,
    # t_type dropdown field (LTX2 only) - replaces slider/ic_lora/vace_lora checkboxes
    "t_type": False,
    "sample_slider_range": False,
    # LTX version selection (LTX2 only)
    "ltx_2_3": False,
    # dtype and sampling fields (visible by default, hidden for LTX2)
    "dtype": True,
    "transformer_dtype": True,
    "timestep_sm": True,
    # Model-specific fields
    "diffusion_model": False,
    "vae": False,
    "text_encoders": False,
    "shift": False,
    "sigmoid_scale": False,
    "include_adaln": False,
    "approx_shift": False,
    "text_length": False,
    "control_noise": False,
    "paired_shift": False,
    "image_shift": False,
    "cfg": False,
    "z_image_diffusion_model": False,
    # LoRA block selection (adapter.exclude_modules), currently MOSS-Image only
    "exclude_modules": False,
}

def get_complete_field_visibility(model_name, trainer=None):
    """Get field visibility dict with defaults for any missing fields."""
    config = get_model_config(model_name, trainer)
    if not config:
        return DEFAULT_FIELD_VISIBILITY.copy()

    result = DEFAULT_FIELD_VISIBILITY.copy()
    result.update(config.get("show_fields", {}))
    return result


def get_timestep_sm_default(model_name, trainer=None):
    """Get the default timestep_sm value for a model."""
    config = get_model_config(model_name, trainer)
    if config:
        return config.get("timestep_sm", None)
    return None


def get_transformer_dtype_default(model_name, trainer=None):
    """Get the default transformer_dtype value for a model."""
    config = get_model_config(model_name, trainer)
    if config:
        return config.get("transformer_dtype", None)
    return None


# List of all field ref names to reset on model switch
RESETTABLE_FIELDS = [
    "diffusers_path",
    "transformer_path",
    "transformer_path_full",
    "llm_path",
    "text_encoder_path",
    "vae_path",
    "ckpt_path",
    "clip_path",
    "llama3_path",
    "max_llama3_seq_len",
    "byt5_path",
    "single_file_path",
    "t5_path",
    "model_path",
    "adapter_path",
    "vae_audio_path",
    "tokenizer_path",
    "llm_adapter_lr",
    # Flux2-specific fields
    "diffusion_model",
    "vae",
    "text_encoders",
    "shift",
    "text_length",
    "control_noise",
    "paired_shift",
    "image_shift",
    "cfg",
    # Z_image-specific fields
    "z_image_diffusion_model",
    "z_image_vae",
    "z_image_text_encoders",
    "z_image_merge_adapters",
    # LTX-specific fields
    "first_frame_conditioning_p",
    # LTX2-specific adapter fields
    "rank",
    "alpha",
    "dropout",
    "network_dropout",
    "caption_dropout",
    "first_frame_conditioning_p_ltx2",
]

# Fields with special reset values
SPECIAL_RESET_VALUES = {
    "hidream_4bit": True,
    "hidream_tdtype": False,
    "include_adaln": True,
    "approx_shift": False,
}

def get_field_visibility(model_name, field_name):
    """Get visibility for a specific field for a given model.

    Args:
        model_name: The model name (can be normalized or raw)
        field_name: The field name to check visibility for

    Returns:
        Boolean indicating if the field should be visible
    """
    config = get_model_config(model_name)
    if not config:
        return DEFAULT_FIELD_VISIBILITY.get(field_name, False)

    show_fields = config.get("show_fields", {})
    return show_fields.get(field_name, DEFAULT_FIELD_VISIBILITY.get(field_name, False))


def reset_all_model_fields(field_refs_dict):
    """Reset all model-dependent field values to empty/default.

    Args:
        field_refs_dict: Dict mapping field names to their Ref objects
    """
    try:
        # Reset regular fields to empty string
        for field_name in RESETTABLE_FIELDS:
            ref = field_refs_dict.get(field_name)
            if ref and ref.current:
                ref.current.value = ""

        # Reset special fields to their special values
        for field_name, value in SPECIAL_RESET_VALUES.items():
            ref = field_refs_dict.get(field_name)
            if ref and ref.current:
                ref.current.value = value
    except Exception:
        pass
