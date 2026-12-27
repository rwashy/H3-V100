"""Keep one root-owned residual on CUDA; checkpoint its original value on CPU.

No tensor storage changes owner or escapes a block allocation graph. Norm1
uses bounded row scratch in the existing root tensor. After QKV preparation,
each completed attention range restores its original residual rows and applies
the original FP32 modulation gate. The CPU checkpoint also restores retries.
"""
import torch


def eligible_root(x):
    return (x.device.type=='cuda' and x.dtype==torch.float32 and x.ndim==2
        and x.shape[0]>=65536 and x.shape[1]==5376 and x.is_contiguous()
        and x._base is None and not torch.is_grad_enabled())


class ResidualCheckpoint:
    def __init__(self,root,gate,segments,*,backup=None,pinned=True):
        if root.ndim!=2 or root.dtype!=torch.float32:raise ValueError('FP32 residual matrix required')
        cursor=0
        for a,b,row in segments:
            if int(a)!=cursor or not cursor<int(b)<=root.shape[0]:raise ValueError('complete modulation segments required')
            if torch.is_tensor(row) and row.ndim>0 and (row.ndim!=1 or row.numel()!=int(b)-int(a)):
                raise ValueError('invalid per-token modulation rows')
            cursor=int(b)
        if cursor!=root.shape[0] or gate.shape[-1]!=root.shape[-1]:raise ValueError('residual gate shape mismatch')
        self.root=root;self.gate=gate;self.segments=tuple(segments)
        self.nbytes=root.numel()*root.element_size()
        if backup is None:
            backup = torch.empty_like(root, device='cpu', pin_memory=root.is_cuda and pinned)
        elif (backup.device.type != 'cpu' or backup.dtype != root.dtype or backup.shape != root.shape
              or not backup.is_contiguous() or backup.is_pinned() != pinned):
            raise ValueError('incompatible residual buffer')
        self.backup = backup
        self.pinned = bool(root.is_cuda and pinned)
        self.ready=None;self.copy_start=None;self.cursor=0;self.mutated=False
        self.prepared_workspace=None;self.workspace_state=None
        if root.is_cuda:
            with torch.cuda.device(root.device):
                self.copy_start=torch.cuda.Event(enable_timing=True);self.ready=torch.cuda.Event(enable_timing=True)
                self.copy_start.record();self.backup.copy_(root,non_blocking=self.pinned);self.ready.record()
        else:self.backup.copy_(root)

    @property
    def complete(self):return self.cursor==self.root.shape[0]

    @property
    def backup_copy_ms(self):
        return 0. if self.ready is None else float(self.copy_start.elapsed_time(self.ready))

    def demote(self):
        """Only before the first range. Preserve the pristine FP32 copy."""
        if self.cursor or not self.pinned:
            raise RuntimeError('residual migration outside admission')
        if self.ready is not None:
            self.ready.synchronize()
        ordinary = torch.empty_like(self.backup, device='cpu', pin_memory=False)
        ordinary.copy_(self.backup)
        self.backup = ordinary
        self.pinned = False

    def normalize_inplace(self,norm):
        from ..core.bounded_norm import run_chunked_norm,CHUNK_ROWS
        self.mutated=True
        return run_chunked_norm(norm,self.root,CHUNK_ROWS,out=self.root)

    def apply(self,start,projected):
        from comfy.ldm.minimax.model import _mod_gate
        stop=int(start)+int(projected.shape[0])
        if int(start)!=self.cursor or stop>self.root.shape[0]:raise RuntimeError('residual checkpoint range mismatch')
        if self.cursor==0 and self.ready is not None:self.ready.synchronize()
        local=[]
        for a,b,row in self.segments:
            first=max(int(a),int(start));last=min(int(b),stop)
            if first>=last:continue
            if torch.is_tensor(row) and row.ndim>0:row=row[first-int(a):last-int(a)]
            local.append((first-int(start),last-int(start),row))
        view=self.root[int(start):stop]
        view.copy_(self.backup[int(start):stop],non_blocking=self.pinned)
        _mod_gate(view,self.gate,projected,local)
        self.cursor=stop

    def finish_full(self,attention_out,rows=1024):
        alias=attention_out.data_ptr()==self.root.data_ptr()
        for start in range(0,self.root.shape[0],rows):
            part=attention_out[start:start+rows]
            if alias:part=part.clone()
            self.apply(start,part)
            del part
        return self.root

    def restore(self):
        if self.ready is not None:self.ready.synchronize()
        self.root.copy_(self.backup,non_blocking=self.pinned)
        self.cursor=0;self.mutated=False

    def close(self):
        if self.prepared_workspace is not None:
            from ..memory.graph_workspace import release_secondary
            workspace=self.prepared_workspace[1]
            release_secondary(self.workspace_state,getattr(workspace,'secondary',None))
            self.prepared_workspace=None
        self.backup=None;self.root=None;self.gate=None;self.segments=()
        self.ready=None;self.copy_start=None

    def take_workspace(self):
        value=self.prepared_workspace;self.prepared_workspace=None
        return value
