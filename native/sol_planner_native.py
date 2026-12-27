"""Optional SM70 planner acceleration; the Torch planner remains the fallback."""
import logging
from pathlib import Path
import threading
import torch

_lock=threading.Lock()
_attempted=False
_ops=None

def load_optional_planner():
    global _attempted,_ops
    if _attempted:return _ops
    with _lock:
        if _attempted:return _ops
        try:
            path=Path(__file__).with_name('h3_v100_sol_planner_cuda.pyd')
            if path.is_file():
                torch.ops.load_library(str(path))
                candidate=torch.ops.h3_v100_sol_planner_cuda
                if hasattr(candidate,'initial_counts') and hasattr(candidate,'build_route'):
                    _ops=candidate
        except (OSError,RuntimeError) as error:
            logging.getLogger('H3V100AdaptiveBudget').warning('Optional native planner unavailable; using Torch planner: %s',type(error).__name__)
        _attempted=True
    return _ops
