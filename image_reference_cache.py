"""Per-reference latent reuse for Comfy's native MiniMax H3 image conditioning node."""
from collections import OrderedDict
from functools import wraps
import hashlib
import inspect
import logging
import sys
from threading import RLock
import weakref

import torch


LOG = logging.getLogger(__name__)


class ReferenceCache:
    """Keep only CPU latents for one VAE configuration, under a process-wide budget."""

    def __init__(self, max_bytes=128 << 20, max_entries=32):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.lock = RLock()
        self.owner = None
        self.config = None
        self.generation = 0
        self.entries = OrderedDict()
        self.size = 0

    def select(self, vae, config):
        with self.lock:
            if self.owner is None or self.owner() is not vae or self.config != config:
                self.entries.clear()
                self.size = 0
                self.generation += 1
                self.owner = weakref.ref(vae) if vae is not None else None
                self.config = config
            return self.generation

    def encode(self, vae, generation, pixels):
        if pixels.device.type != "cpu" or pixels.layout != torch.strided:
            return vae.encode(pixels), "native"
        raw = pixels.detach().contiguous().view(torch.uint8).numpy()
        key = (tuple(pixels.shape), pixels.dtype, hashlib.sha256(memoryview(raw)).digest())
        with self.lock:
            saved = self.entries.get(key) if generation == self.generation else None
            if saved is not None:
                self.entries.move_to_end(key)
        if saved is not None:
            return saved.clone(), "hit"

        value = vae.encode(pixels)
        length = value.numel() * value.element_size()
        if value.device.type == "cpu" and length <= self.max_bytes:
            with self.lock:
                if generation == self.generation and key not in self.entries:
                    while self.entries and (length + self.size > self.max_bytes
                                            or len(self.entries) >= self.max_entries):
                        _, old = self.entries.popitem(last=False)
                        self.size -= old.numel() * old.element_size()
                    self.entries[key] = value.detach().clone()
                    self.size += length
        return value, "encode"


class _ReferenceEncoder:
    def __init__(self, vae, cache, generation):
        self.vae = vae
        self.cache = cache
        self.generation = generation
        self.events = []

    def encode(self, pixels):
        value, event = self.cache.encode(self.vae, self.generation, pixels)
        self.events.append(event)
        return value

    def __getattr__(self, name):
        return getattr(self.vae, name)


def _config(vae):
    from comfy.ldm.minimax import vae as minimax_vae
    stage = getattr(vae, "first_stage_model", None)
    if type(stage) is not getattr(minimax_vae, "MiniMaxH3ImageVAE", None):
        return None
    patcher = getattr(vae, "patcher", None)
    if not hasattr(patcher, "patches_uuid") or not callable(getattr(vae, "vae_output_dtype", None)):
        return None
    return (id(stage), id(patcher), patcher.patches_uuid, vae.vae_dtype, vae.device, vae.output_device,
            vae.vae_output_dtype(), vae.process_input, vae.crop_input, vae.output_channels,
            vae.pad_channel_value)


def install():
    nodes = sys.modules.get("nodes")
    node = getattr(nodes, "NODE_CLASS_MAPPINGS", {}).get("MiniMaxH3ImageConditioning")
    if node is None:
        return
    original = getattr(node.execute, "__func__", None)
    if original is None or getattr(original, "_h3_reference_cache", False):
        return
    if tuple(inspect.signature(original).parameters) != ("cls", "clip", "prompt", "width", "height", "vae", "images"):
        LOG.warning("Unknown H3 image conditioning signature; using Comfy reference encoding")
        return
    cache = ReferenceCache()
    from comfy_api.latest import io
    schema = node.define_schema.__func__

    @wraps(schema)
    def define_schema(cls):
        result = schema(cls)
        result.inputs.append(io.Boolean.Input(
            "reuse_reference_vae", default=True, optional=True, advanced=True,
            tooltip="Reuse unchanged reference encodings for the current H3 Image VAE.",
        ))
        return result

    @wraps(original)
    def conditioning(cls, clip, prompt, width, height, vae=None, images=None, reuse_reference_vae=True):
        config = _config(vae) if vae is not None else None
        generation = cache.select(vae if config is not None else None, config)
        if not reuse_reference_vae or config is None or not images or torch.is_grad_enabled():
            return original(cls, clip, prompt, width, height, vae=vae, images=images)
        encoder = _ReferenceEncoder(vae, cache, generation)
        result = original(cls, clip, prompt, width, height, vae=encoder, images=images)
        if encoder.events:
            LOG.info("H3 image reference VAE [in slot order]: %s", ", ".join(encoder.events))
        return result

    conditioning._h3_reference_cache = True
    node.execute = classmethod(conditioning)
    node.define_schema = classmethod(define_schema)
