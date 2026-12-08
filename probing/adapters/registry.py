"""Build the adapter a model spec names."""

from probing.adapters.base import Adapter
from probing.adapters.dino_hub import DinoHub
from probing.adapters.open_clip_vit import OpenClipViT
from probing.adapters.timm_vit import TimmViT
from probing.config import ModelSpec

ADAPTERS: dict[str, type[Adapter]] = {"dino_hub": DinoHub, "open_clip_vit": OpenClipViT, "timm_vit": TimmViT}


def build_adapter(spec: ModelSpec) -> Adapter:
    if spec.adapter not in ADAPTERS:
        raise ValueError(f"unknown adapter {spec.adapter!r}; available: {sorted(ADAPTERS)}")
    return ADAPTERS[spec.adapter](spec).prepare()
