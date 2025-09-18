"""
image_processor.py
Extracts captions or embeddings from images using Hugging Face models.
"""

from typing import Union
from pathlib import Path
from PIL import Image
import torch
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    CLIPProcessor,
    CLIPModel,
)

# --------------------------
# Load models once (cached)
# --------------------------
_device = "cuda" if torch.cuda.is_available() else "cpu"

# BLIP for captioning
_blip_processor = None
_blip_model = None

# CLIP for embeddings
_clip_processor = None
_clip_model = None


def _load_blip():
    global _blip_processor, _blip_model
    if _blip_processor is None:
        _blip_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        _blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(_device)


def _load_clip():
    global _clip_processor, _clip_model
    if _clip_processor is None:
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(
            _device
        )
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


# --------------------------
# Core Functions
# --------------------------

def generate_caption(image_input: Union[str, Path, "UploadedFile"]) -> str:
    """
    Generates a text caption for an image using BLIP.
    Accepts either a file path or a file-like object (Streamlit uploaded file).
    """
    _load_blip()

    if isinstance(image_input, (str, Path)):
        image = Image.open(image_input).convert("RGB")
    else:  # file-like object (e.g., Streamlit UploadedFile)
        image = Image.open(image_input).convert("RGB")

    inputs = _blip_processor(images=image, return_tensors="pt").to(_device)
    out = _blip_model.generate(**inputs, max_new_tokens=30)
    caption = _blip_processor.decode(out[0], skip_special_tokens=True)
    return caption.strip()


def get_image_embedding(image_input: Union[str, Path, "UploadedFile"]) -> torch.Tensor:
    """
    Returns a CLIP embedding for the image (normalized).
    Accepts either a file path or a file-like object.
    """
    _load_clip()

    if isinstance(image_input, (str, Path)):
        image = Image.open(image_input).convert("RGB")
    else:
        image = Image.open(image_input).convert("RGB")

    inputs = _clip_processor(images=image, return_tensors="pt").to(_device)
    with torch.no_grad():
        image_features = _clip_model.get_image_features(**inputs)
    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    return image_features.squeeze(0).cpu()


def get_text_embedding(text: str) -> torch.Tensor:
    """
    Returns a CLIP embedding for text (normalized).
    """
    _load_clip()
    inputs = _clip_processor(text=[text], return_tensors="pt", padding=True).to(_device)
    with torch.no_grad():
        text_features = _clip_model.get_text_features(**inputs)
    text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
    return text_features.squeeze(0).cpu()


# --------------------------
# Wrapper for Streamlit Import
# --------------------------

def extract_text_from_image(image_input: Union[str, Path, "UploadedFile"]) -> str:
    """
    Wrapper to generate a caption from an image.
    This is what streamlit_app.py will import.
    """
    return generate_caption(image_input)


# --------------------------
# Quick test
# --------------------------
if __name__ == "__main__":
    sample_img = Path(__file__).parent.parent.parent / "demo" / "sampleImage.jpg"
    if sample_img.exists():
        caption = extract_text_from_image(sample_img)
        print("Caption:", caption)
        emb = get_image_embedding(sample_img)
        print("Embedding size:", emb.shape)
    else:
        print("No sample.jpg found. Put one in /demo to test.")
