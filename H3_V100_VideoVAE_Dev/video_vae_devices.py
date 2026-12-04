"""Schedule independent temporal clips. Native Comfy code still blends and crops them."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import logging
from threading import Lock
from weakref import WeakKeyDictionary

import torch

LOG = logging.getLogger(__name__)
_DUAL_SLOT = Lock()
_REPLICAS = WeakKeyDictionary()  # One Comfy-managed replica per live source VAE, shared by its branches.
_MIB = 2**20


def _worth_splitting(policy, model, shape, warm=False):
    _, count = model._decode_temporal_chunks(shape[2])
    if count < 2 or shape[0] != 1:
        return False
    if policy == "Dual":
        return True
    tiles = [len(model.split_tiles(n * model.vae_ratio)[0]) for n in shape[-2:]]
    # Each pair can overlap one clip's worth of tile work with the other GPU.
    return (count // 2) * tiles[0] * tiles[1] >= (8 if warm else 32)


def _clip_input(z, index, stride, overlap):
    start = index * stride
    size = stride + overlap
    clip = z[:, :, start:start + size]
    missing = size - clip.shape[2]
    if missing:
        tail = z[:, :, -1:].expand(-1, -1, missing, -1, -1)
        clip = torch.cat((clip, tail), dim=2)
    return clip.contiguous().cpu()


def _parallel_temporal(model, z, output_buffer, peer_model, device):
    from comfy import model_management as mm
    _, count = model._decode_temporal_chunks(z.shape[2])
    stride = model.tokens_chunk_size
    local = copy(model)
    pending = None
    index = 0
    completed = 0
    peer_available = True

    @torch.inference_mode()
    def decode_peer(host):
        with torch.cuda.device(device):
            return peer_model._adaptive_decode(host.to(device)).cpu()

    with ThreadPoolExecutor(max_workers=1) as pool:
        def route(clip):
            nonlocal index, pending, completed, peer_available
            i = index
            index += 1
            if pending is not None:
                try:
                    host = pending.result()
                except Exception as exc:
                    mm.raise_non_oom(exc)
                    peer_available = False
                    LOG.warning("H3 video VAE: secondary OOM on clip %d, continuing on %s", i, z.device)
                else:
                    completed += 1
                    return host.to(z.device)
                finally:
                    pending = None
            if peer_available and i % 2 == 0 and i + 1 < count:
                host = _clip_input(z, i + 1, stride, model.token_overlap)
                pending = pool.submit(decode_peer, host)
            return model._adaptive_decode(clip)

        local._adaptive_decode = route
        result = type(model).decode_temporal(local, z, output_buffer)
    LOG.info("H3 video VAE: %s decoded %d clips, %s decoded %d", z.device, count-completed, device, completed)
    return result


class ClipScheduler:
    def __init__(self, source, local_model, policy, fuse):
        from comfy import sd
        self.source = source
        self.model = local_model
        self.policy = policy
        self.fuse = fuse
        self.replica = None
        self.replica_model = None
        # A core VAELoader records the actual checkpoint and metadata here.
        # Never guess a checkpoint by filename or reload an unpatched substitute.
        factory = getattr(source.patcher, "cached_patcher_init", None)
        self.args = (factory[1] if factory and factory[0] is getattr(sd, "load_vae_patcher", None)
                     and len(factory[1]) == 3 else None)

    def _select(self, z):
        from comfy import model_management as mm
        patcher = self.source.patcher
        if (not self.args or patcher.patches or patcher.object_patches or patcher.weight_wrapper_patches
                or getattr(patcher, "hook_patches", None)):
            return None
        # Reserve Comfy's activation estimate plus room for allocator/driver overhead.
        scratch = int(self.source.memory_used_decode(z.shape, self.source.vae_dtype)) + 512 * _MIB
        weights = self.source.model_size()
        cached = _REPLICAS.get(self.source)
        choices = []
        for i in range(torch.cuda.device_count()):
            device = torch.device("cuda", i)
            if device == z.device or torch.cuda.get_device_capability(device) != (7, 0):
                continue
            resident = cached.loaded_size() if cached is not None and cached.load_device == device else 0
            available = mm.get_free_memory(device) - max(0, weights - resident)
            warm = cached is not None and cached.load_device == device and cached in mm.loaded_models()
            if available >= scratch and _worth_splitting(self.policy, self.model, z.shape, warm):
                choices.append((warm, available, i))
        return torch.device("cuda", max(choices)[2]) if choices else None

    def _prepare(self, device):
        from comfy import model_management as mm, sd
        with torch.cuda.device(device):
            replica = _REPLICAS.get(self.source)
            if replica is None or replica.load_device != device:
                path, metadata, _ = self.args
                replica = sd.load_vae_patcher(path, metadata, device=device)
            if replica is not self.replica:
                if type(replica.model) is not type(self.model):
                    return None
                peer = self.fuse(replica.model, device)
                if peer is None:
                    return None
                self.replica, self.replica_model = replica, peer
                _REPLICAS[self.source] = replica
            mm.load_models_gpu([replica], force_full_load=True)
        return self.replica_model

    def decode(self, z, output_buffer=None):
        from comfy import model_management as mm
        model = self.model
        native = type(model).decode_temporal
        if not _worth_splitting(self.policy, model, z.shape, warm=True) or not _DUAL_SLOT.acquire(blocking=False):
            LOG.info("H3 video VAE %s: single device %s for this decode", self.policy, z.device)
            return native(model, z, output_buffer)
        try:
            device = self._select(z)
            if device is not None:
                try:
                    peer = self._prepare(device)
                except OSError as exc:
                    LOG.warning("H3 video VAE: secondary weights unavailable: %s", exc)
                except Exception as exc:
                    mm.raise_non_oom(exc)
                    LOG.warning("H3 video VAE: secondary model exceeds available VRAM")
                else:
                    if peer is not None:
                        return _parallel_temporal(model, z, output_buffer, peer, device)
        finally:
            _DUAL_SLOT.release()
        LOG.info("H3 video VAE %s: using %s alone after secondary admission", self.policy, z.device)
        return native(model, z, output_buffer)
