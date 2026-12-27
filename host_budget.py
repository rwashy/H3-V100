"""Live capacity shared by model handoff, transfer staging and optional caches."""
import ctypes as c
import os
import sys
from typing import NamedTuple

GiB = 1 << 30
MiB = 1 << 20

class _Status(c.Structure):
    _fields_ = [('length', c.c_uint32), ('load', c.c_uint32)] + [
        (key, c.c_uint64) for key in ('total','avail','page','free','virt','vfree','ext')]

class Memory(NamedTuple):
    total: int
    available: int
    commit_free: int

def memory():
    try:
        if os.name == 'nt':
            s = _Status()
            s.length = c.sizeof(s)
            if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(s)):
                return None
            return Memory(s.total, s.avail, min(s.free, s.vfree))
        # Comfy accounts for Linux cgroup limits and current working set.
        # Only use host-wide values if the framework lacks the corresponding API.
        system = sys.modules.get('comfy.system_memory')
        total = getattr(system, 'virtual_memory_total', None)
        free = getattr(system, 'virtual_memory_available', None)
        if not callable(total) or not callable(free):
            import psutil
            host = psutil.virtual_memory()
        capacity = int(total() if callable(total) else host.total)
        available = int(free() if callable(free) else host.available)
        if capacity <= 0:
            return None
        available = min(capacity, max(0, available))
        return Memory(capacity, available, available)
    except Exception:
        return None

def headroom(mem, kind='retained'):
    # Already owned buffers reduce free bytes. Charge only incremental demand.
    mm = sys.modules.get('comfy.memory_management')
    configured = int(getattr(mm, 'RAM_CACHE_HEADROOM', 0) or 0)
    if kind == 'transfer':
        return max(configured, 2*GiB, int(mem.total * 0.05))
    if kind == 'core':
        return max(configured, 4*GiB, min(12*GiB, mem.total//12))
    return max(configured, 8*GiB, min(24*GiB, mem.total//8))

def allow_optional(size):
    mem = memory()
    return bool(mem and mem.total > 0 and size > 0
                and min(mem.available, mem.commit_free) >= headroom(mem, 'transfer') + size)

def encoder_target(mem, held, incoming, fast):
    """Current buffers are already charged. Only reserve incremental demand."""
    if mem is None or incoming is None or held <= 0 or mem.total <= 0:
        return 0
    # Leave room for the incoming model, CPU activations and the file cache.
    # Fast-disk buffers have lower eviction cost; never force their creation.
    reserve = headroom(mem)
    deficit = max(0, reserve + incoming - min(mem.available, mem.commit_free))
    limit = mem.total // (8 if fast else 4)
    # Avoid trimming the tail of an expensive read-only host model for a
    # fractional overrun. Never allocate, or displace the incoming model.
    slack = min(mem.available, mem.commit_free) - reserve - incoming
    if not fast and slack >= 2*GiB and 0 < held-limit <= min(2*GiB, mem.total//32):
        limit = held
    target = min(limit, held - deficit)
    return target if target >= min(held, 512*MiB) else 0

def core_deficit(mem, incoming):
    # Only after the encoder has given way. Do not evict active weights.
    if mem is None or incoming is None:
        return 0
    floor = headroom(mem, 'core')
    return max(0, floor + incoming - min(mem.available, mem.commit_free))


def vae_target(mem, held, incoming):
    """One budget for native audio, primary video and peer buffers together."""
    if mem is None or incoming is None or held <= 0 or mem.total <= 0:
        return 0
    reserve = headroom(mem)
    deficit = max(0, reserve + incoming - min(mem.available, mem.commit_free))
    return max(0, min(held - deficit, mem.total//10, 12*GiB))
