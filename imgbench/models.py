"""The models under test, each as a ComfyUI API graph.

Every model gets the same positive prompt, seed and size. Steps, CFG, sampler
and negative prompt are each model's recommended settings, not one shared
setting, because that is how each would be used in production.
"""
from pathlib import Path

COMFY_MODELS = Path.home() / "Projects/Coding/ComfyUI/models"


def _zimage(prompt, seed, w, h, steps=9):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "z_image_turbo-Q6_K.gguf"}},
        "2": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b_fp8_mixed.safetensors", "type": "lumina2"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "blurry, ugly, bad"}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["2", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
            "seed": seed, "steps": steps, "cfg": 1, "sampler_name": "euler", "scheduler": "simple", "denoise": 1}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["8", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "imgbench/zimage"}},
    }


def _klein(prompt, seed, w, h, steps=4):
    # Distilled FLUX.2 klein: CFG 1, the negative is the positive zeroed out (ComfyUI's template).
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b_fp8_mixed.safetensors", "type": "flux2"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "4": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["3", 0]}},
        "5": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["3", 0], "negative": ["4", 0], "cfg": 1}},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": w, "height": h}},
        "9": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "10": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["6", 0], "guider": ["5", 0], "sampler": ["7", 0], "sigmas": ["8", 0], "latent_image": ["9", 0]}},
        "11": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["11", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": "imgbench/klein"}},
    }


def _sdxl(prompt, seed, w, h, steps=30):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "RealVisXL_V5.0_fp16.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": prompt}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text":
              "(worst quality, low quality, illustration, 3d, 2d, painting, cartoons, sketch), open mouth, blurry, deformed"}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            "seed": seed, "steps": steps, "cfg": 5, "sampler_name": "dpmpp_2m_sde", "scheduler": "karras", "denoise": 1}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "imgbench/sdxl"}},
    }


MODELS = {
    "zimage-turbo": {
        "label": "Z-Image Turbo 6B (GGUF Q6_K)", "license": "Apache-2.0", "steps": 9,
        "graph": _zimage, "out": "10", "gpu_mb": 7000,
        "files": ["diffusion_models/z_image_turbo-Q6_K.gguf", "text_encoders/qwen_3_4b_fp8_mixed.safetensors",
                  "vae/ae.safetensors"],
    },
    "flux2-klein-4b": {
        "label": "FLUX.2 klein 4B distilled (FP8)", "license": "Apache-2.0", "steps": 4,
        "graph": _klein, "out": "13", "gpu_mb": 7000,
        "files": ["diffusion_models/flux-2-klein-4b-fp8.safetensors", "text_encoders/qwen_3_4b_fp8_mixed.safetensors",
                  "vae/flux2-vae.safetensors"],
    },
    "realvisxl-v5": {
        "label": "RealVisXL V5 (SDXL fine-tune, FP16)", "license": "OpenRAIL++-M", "steps": 30,
        "graph": _sdxl, "out": "7", "gpu_mb": 6000,
        "files": ["checkpoints/RealVisXL_V5.0_fp16.safetensors"],
    },
}


def missing_files(name):
    return [f for f in MODELS[name]["files"] if not (COMFY_MODELS / f).exists()]
