"""Host admission for one sampler's INT8 reference rows, scales and transfer slot."""
import math
import mmap
import os
from typing import NamedTuple

GIB = 1 << 30
# A headroom floor, independent of the size of the requested cache.
MIN_HEADROOM = 2 * GIB


def host_tensor(shape, *, dtype):
    import torch
    if os.name != 'nt':
        return torch.empty(shape, dtype=dtype, device='cpu')
    # Large CPU heap blocks can stay committed after the sampler returns.
    # A private anonymous section is owned by the tensor storage. Do not
    # close it explicitly: a surviving view must keep its backing alive.
    count = math.prod(shape)
    size = count * dtype.itemsize
    pages = mmap.mmap(-1, size, access=mmap.ACCESS_WRITE)
    return torch.frombuffer(pages, dtype=dtype, count=count).view(shape)


class HostRoom(NamedTuple):
    physical: int
    commit: int | None
    reserve: int

    def budget(self):
        # Admit at most one third of current room. Respect the host's
        # configured RAM headroom even on a machine with a large page file.
        cap = min(self.physical // 3, self.physical - self.reserve)
        if self.commit is not None:
            cap = min(cap, self.commit // 3, self.commit - max(self.reserve, MIN_HEADROOM))
        return max(0, cap)

    def pressured(self):
        # At step boundaries the existing allocation is already charged.
        # Don't demand space for a second copy or flip modes on small changes.
        return (self.physical < self.reserve
                or (self.commit is not None and self.commit < max(self.reserve, MIN_HEADROOM)))


def snapshot():
    from ..memory import host_budget
    mem = host_budget.memory()
    if mem is None or mem.total <= 0:
        raise OSError('host capacity unavailable')
    commit = mem.commit_free if os.name == 'nt' else None
    return HostRoom(mem.available, commit, host_budget.headroom(mem, 'transfer'))
