"""Graph-compatible dual attention: main-thread CUDA0 and worker-owned CUDA1.

No CUDA1 tensor crosses into the primary allocation-graph owner. Transfers
remain bounded pinned-host staging; exact/SOL/audio mathematics are unchanged.
"""
from contextlib import ExitStack, nullcontext
import torch
from ..quantization import fp8_output_projection as fp8_output
from ..multigpu import dual_projection
from ..multigpu import dual_staging
from ..multigpu.dual_range_pipeline import run_ranges, stage_secondary
from ..multigpu.dual_attention import (
    _local_qkv, _local_qkv_chunk, _local_audio, _local_range,
    _local_sol_stream, _local_sol_next, ExactVideoBatch,
    _exact_audio_skip_ranges, qkv_head_rows, out_head_columns,
)


def _secondary_worker(function, *args):
    """Do not export a failing worker's device-tensor traceback to the owner."""
    failure = None
    try:
        with torch.inference_mode():
            return function(*args)
    except Exception as error:
        try:
            failure = type(error)(str(error))
        except Exception:
            failure = RuntimeError(str(error))
    # Outside the except block: the original traceback and its cuda:1 locals
    # have been released on the worker. Retain the error class/message only.
    raise failure


def release_cached_secondary(device):
    """Keep secondary allocator cleanup on its worker even after a retry."""
    with torch.cuda.device(device):
        torch.cuda.empty_cache()


class _SecondaryActor:
    """Own every cuda:1 exact-attention tensor on one non-graph worker thread."""

    def __init__(self, device, attention, pool, heads, key_chunk, video_batch):
        self.device = device
        self.attention = attention
        self.pool = pool
        self.heads = int(heads)
        self.key_chunk = int(key_chunk)
        self.items = {}
        self.qkv = None
        self.audio = None
        self.sol_stream = None
        self.sol_iterator = None
        self.profile = False
        self.last_timing = None
        self.last_half = False
        self.video_batch = video_batch

    def _device(self):
        torch.cuda.set_device(self.device)

    def put(self, name, host, shape, dtype):
        self._device()
        tensor = torch.empty(shape, dtype=dtype, device=self.device)
        tensor.copy_(host, non_blocking=True)
        torch.cuda.synchronize(self.device)
        self.items[name] = tensor

    def return_heads(self, width):
        self._device()
        self.items['out_weight'] = fp8_output.HeadRows(self.device, width)

    def prepare_output(self, scale):
        self._device()
        self.items['out_weight'] = fp8_output.prepare(self.items['out_weight'], scale)

    def receive_output(self, transfer):
        self._device()
        weight=dual_projection.receive(self.device, transfer)
        if weight is False:return False
        self.items['out_weight'] = weight

    def allocate(self, name, shape, dtype):
        self._device()
        if name == 'x' and name in self.items:
            buf = self.items[name]
            if tuple(buf.shape) != tuple(shape) or buf.dtype != dtype or buf.device != self.device:
                raise RuntimeError('Unexpected staged input geometry')
            return
        self.items[name] = torch.empty(shape, dtype=dtype, device=self.device)

    def adopt_qkv(self, workspace, peer=None, rows=0, hidden=0):
        self._device()
        if workspace.qkv is None:
            raise RuntimeError('secondary QKV workspace was released before use')
        self.qkv = workspace.qkv
        if workspace.input_buffer is not None:
            self.items['x'] = workspace.input_buffer
            workspace.input_buffer = None
        # Return scalars only. A pre-opened split pipeline replaces full
        # input staging for this call, including the no-cache fallback.
        opened = peer is not None and peer.open(rows, hidden)
        if (len(self.qkv) != 3 or any(t.device != self.device or t.dtype != torch.float16
                or tuple(t.shape) != workspace.shape for t in self.qkv)):
            return opened, 0
        return opened, sum(t.nbytes for t in self.qkv)

    def copy_slice(self, name, index, host):
        self._device()
        self.items[name][index].copy_(host, non_blocking=True)
        torch.cuda.synchronize(self.device)

    def compute_qkv(self):
        self._device()
        self.qkv = _local_qkv(
            self.attention, self.items['x'], self.items['qkv_weight'],
            self.items['q_norm'], self.items['k_norm'], self.items.get('rope'),
            self.heads, self.key_chunk, already_scaled=True, outputs=self.qkv,
        )
        for name in ('x', 'qkv_weight', 'q_norm', 'k_norm', 'rope'):
            self.items.pop(name, None)

    def compute_audio(self, audio_ranges, head_dim, audio_key_chunk, audio_query_chunk):
        self._device()
        self.audio = _local_audio(self.qkv, audio_ranges, self.heads, head_dim, audio_key_chunk, audio_query_chunk)

    def allocate_sol_qkv(self, tokens, head_dim, hidden):
        self._device()
        if self.qkv is None:
            self.qkv = tuple(torch.empty((1, self.heads, tokens, head_dim),
                                        dtype=torch.float16, device=self.device) for _ in range(3))
        self.items['x'] = torch.empty((min(tokens, self.key_chunk), hidden),
                                     dtype=torch.float16, device=self.device)

    def compute_sol_qkv_chunk(self, host, start, stop, total_heads, first_head):
        self._device()
        chunk_input = self.items['x'][:stop - start]
        chunk_input.copy_(host, non_blocking=True)
        rope = self.items.get('rope')
        chunk = _local_qkv_chunk(
            self.attention, chunk_input, self.items['qkv_weight'],
            self.items['q_norm'], self.items['k_norm'],
            None if rope is None else rope[:, start:stop], total_heads,
            already_scaled=True, destinations=self.qkv, start=start, first_head=first_head,
        )
        for destination, source in zip(self.qkv, chunk or ()):
            destination[:, :, start:stop].copy_(source[:, first_head:])
        # Main may reuse the pinned buffer only after this transfer completes.
        torch.cuda.synchronize(self.device)

    def release_qkv_inputs(self):
        self._device()
        for name in ('x', 'qkv_weight', 'q_norm', 'k_norm', 'rope'):
            self.items.pop(name, None)

    def start_sol(self, config):
        self._device()
        self.sol_stream, _ = _local_sol_stream(self.qkv, config)
        self.sol_iterator = iter(self.sol_stream)

    def next_sol(self, slot=0):
        self._device()
        if self.profile:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        start, part = _local_sol_next(self.sol_iterator, self.items['out_weight'], self.audio)
        if self.profile:end_event.record()
        count = int(part.shape[0])
        if count > self.pool.partial.shape[0]:
            raise RuntimeError('secondary Sol query range exceeds admitted pool')
        copy_ms = stage_secondary(part,self.pool,slot,self.device,profile=self.profile,
                                  layout=fp8_output.joint(self.items['out_weight']))
        if self.profile:self.last_timing = dict(compute_ms=float(start_event.elapsed_time(end_event)),transfer_ms=copy_ms)
        return start, count

    def compute_range(self, ops, start, stop, tokens, scale, audio_skip_ranges, slot=0):
        self._device()
        if self.profile:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        part = _local_range(
            ops, self.qkv, self.items['out_weight'], start, stop, tokens,
            scale, self.audio, audio_skip_ranges=audio_skip_ranges, video_batch=self.video_batch,
        )
        if self.profile:end_event.record()
        copy_ms = stage_secondary(part,self.pool,slot,self.device,profile=self.profile,
                                  layout=fp8_output.joint(self.items['out_weight']))
        if self.profile:self.last_timing = dict(compute_ms=float(start_event.elapsed_time(end_event)),transfer_ms=copy_ms)
        self.last_half = part.dtype == torch.float16
        del part

    def reset(self):
        try:
            self._device()
            if self.sol_stream is not None:
                self.sol_stream.close()
        finally:
            self.sol_iterator = self.sol_stream = None
            self.qkv = None
            self.video_batch.rows = None
            self.audio = None
            self.items.clear()
            torch.cuda.synchronize(self.device)


def run(state, attention, target, rope_freqs, transformer_options,
        primary, secondary, primary_heads, secondary_heads,
        key_chunk, pool, audio_ranges, values, transaction, sol_config=None, plan=None,
        query_chunk=None, audio_query_chunk=512):
    """Keep primary allocations in their graph scope and secondary tensors worker-owned."""
    from ..quantization.h3_mixed_precision import _projection_weight_context
    from ..native.sol_native import load_sol_ops
    import comfy.model_management as model_management

    heads = int(attention.heads)
    head_dim = int(attention.head_dim)
    tokens = int(target.shape[0])
    hidden = int(target.shape[1])
    largest_shard = max(primary_heads, secondary_heads)
    query_chunk = state.query_chunk if query_chunk is None else query_chunk
    audio_key_chunk = key_chunk
    key_chunk = min(key_chunk, query_chunk)
    actor = _SecondaryActor(secondary, attention, pool, secondary_heads, key_chunk,
                            ExactVideoBatch(largest_shard, transformer_options))
    def on_secondary(function, *args):
        return state._graph_executor.submit(_secondary_worker, function, *args).result()

    def relay(name, source):
        buffers = dual_staging.slots(pool, source, transformer_options)
        if buffers is None:
            return False
        on_secondary(actor.allocate, name, tuple(source.shape), source.dtype)
        dual_staging.stage(source, buffers, lambda a,b,h: state._graph_executor.submit(
            _secondary_worker, actor.copy_slice, name, slice(a,b), h))
        return True

    def stage(name, source):
        if relay(name, source):
            return
        shape = tuple(int(dim) for dim in source.shape)
        host = pool.raw_view(source.dtype, shape)
        host.copy_(source, non_blocking=True)
        torch.cuda.synchronize(primary)
        on_secondary(actor.put, name, host, shape, source.dtype)

    pending = None
    primary_stream = None
    is_sol = isinstance(sol_config, dict)
    packed = values.get('packed')
    weight_owner = ExitStack()
    try:
        from . import qkv_pipeline as pipe
        pair=pipe.buffers(packed,pool,transformer_options,key_chunk,plan,is_sol)
        peer=None
        paid=(0,0)
        workspace = getattr(values.get('primary_qkv'), 'secondary', None)
        if workspace is not None:
            if pair is not None and not is_sol and transformer_options.get('v100_h3_qkv_resident',True):
                peer=pipe.Peer(actor,False)
            opened,live=on_secondary(actor.adopt_qkv, workspace, peer,
                                     len(pair[0]) if peer is not None else 0, hidden)
            if not opened:peer=None
            paid=(live, tokens*hidden*2 if opened and live else 0)

        ranges = ((0, primary_heads), (primary_heads, heads))
        projection_context = _projection_weight_context(attention.qkv_proj, primary, torch.float16, transformer_options)
        # SOL retains the prepared full-width primary weight until all token
        # chunks finish, matching the original cast/pin ownership contract.
        context = nullcontext(weight_owner.enter_context(projection_context)) if is_sol else projection_context
        with context as prepared:
            weight, bias = prepared
            if bias is not None:
                raise RuntimeError('dual H3 attention requires bias-free QKV')
            qkv0 = weight if is_sol else qkv_head_rows(weight, *ranges[0], heads, head_dim)
            from ..quantization import fp8_shards
            access=fp8_shards.request(attention.qkv_proj,weight,heads if is_sol else secondary_heads,
                                       secondary,transformer_options,plan,state._graph_executor,paid)
            if access is None:
                source1 = weight if is_sol else qkv_head_rows(weight, *ranges[1], heads, head_dim)
            else:
                source1 = access.missing(weight)
            if source1 is not None:stage('qkv_weight', source1)
            if access is not None:on_secondary(access.attach,actor)
            del source1
        del prepared, weight, bias
        del context, projection_context

        with _projection_weight_context(attention.out_proj, primary, torch.float32, transformer_options) as prepared:
            weight, bias = prepared
            if bias is not None:
                raise RuntimeError('dual H3 attention requires bias-free output projection')
            if isinstance(weight, fp8_output.Readout):
                out0 = weight.heads(heads, head_dim, primary_heads)
                on_secondary(actor.return_heads, secondary_heads*head_dim)
            else:
                out0 = out_head_columns(weight, *ranges[0], heads, head_dim)
                source1 = out_head_columns(weight, *ranges[1], heads, head_dim)
                audio_rows = sum(max(0, int(end) - int(start)) for start, end in audio_ranges)
                projection_scale = fp8_output.checkpoint_scale(
                    attention.out_proj, transformer_options, video_rows=tokens-audio_rows)
                from ..quantization import fp8_relay
                local=fp8_relay.plan(weight,projection_scale,*ranges[1],head_dim,transformer_options,tokens-audio_rows)
                left = fp8_output.head_scale(projection_scale, *ranges[0], head_dim, owner=weight)
                right = fp8_output.head_scale(projection_scale, *ranges[1], head_dim)
                if (isinstance(right, fp8_output.W6Readout)
                        and dual_projection.allowed(transformer_options, left, right)
                        and relay('out_weight', source1)):
                    del source1
                    pending = state._graph_executor.submit(_secondary_worker, actor.prepare_output, right)
                    out0 = fp8_output.prepare(out0, left)
                    pending.result()
                    pending = None
                elif dual_projection.allowed(transformer_options, left, right):
                    from ..quantization import fp8_peer
                    out0, _ = fp8_peer.send(source1,pool,left,right,out0,
                        lambda t: state._graph_executor.submit(_secondary_worker, actor.receive_output, t),local)
                    del source1
                else:
                    stage('out_weight', source1)
                    del source1
                    if projection_scale is not None:
                        out0 = fp8_output.prepare(out0, left)
                        on_secondary(actor.prepare_output, right)
                del left, right, projection_scale, local
        del prepared, weight, bias

        q_weight0 = model_management.cast_to(attention.q_norm.weight, dtype=torch.float32, device=primary).contiguous()
        k_weight0 = model_management.cast_to(attention.k_norm.weight, dtype=torch.float32, device=primary).contiguous()
        stage('q_norm', q_weight0)
        stage('k_norm', k_weight0)


        table,hit=pipe.rope(rope_freqs,secondary,transformer_options,state._graph_executor)
        if hit:
            on_secondary(table.attach,actor,False)
        elif rope_freqs is not None:
            on_secondary(actor.allocate, 'rope', tuple(int(dim) for dim in rope_freqs.shape), rope_freqs.dtype)
            for start in range(0, int(rope_freqs.shape[1]), pool.input_chunk):
                stop = min(int(rope_freqs.shape[1]), start + pool.input_chunk)
                source = rope_freqs[:, start:stop].contiguous()
                host = pool.raw_view(source.dtype, tuple(int(dim) for dim in source.shape))
                host.copy_(source, non_blocking=True)
                torch.cuda.synchronize(primary)
                on_secondary(actor.copy_slice, 'rope', (slice(None), slice(start, stop)), host)
                del source
            if table is not None:
                on_secondary(table.attach,actor,True)
                pipe.remember(table)


        piped=pipe.run(state._graph_executor,actor,pair,packed,qkv0,q_weight0,k_weight0,rope_freqs,
                       primary_heads,values.get('primary_qkv'),is_sol,peer)
        if piped:
            qkv0=values['primary_qkv']
            if is_sol:weight_owner.close()
        elif is_sol:
            primary_qkv = values.get('primary_qkv')
            if primary_qkv is None:
                primary_qkv = tuple(torch.empty((1, primary_heads, tokens, head_dim),
                                           dtype=torch.float16, device=primary) for _ in range(3))
            on_secondary(actor.allocate_sol_qkv, tokens, head_dim, hidden)
            for start in range(0, tokens, key_chunk):
                stop = min(tokens, start + key_chunk)
                scaled = packed[start:stop] if packed is not None else target[start:stop].mul(1.0 / 16.0).half()
                host = pool.input[:stop - start]
                host.copy_(scaled, non_blocking=True)
                torch.cuda.synchronize(primary)
                pending = state._graph_executor.submit(
                    _secondary_worker, actor.compute_sol_qkv_chunk, host,
                    start, stop, heads, primary_heads,
                )
                chunk = _local_qkv_chunk(
                    attention, scaled, qkv0, q_weight0, k_weight0,
                    None if rope_freqs is None else rope_freqs[:, start:stop],
                    heads, already_scaled=True, destinations=primary_qkv, start=start,
                )
                if chunk is not None:
                    for destination, source in zip(primary_qkv, chunk):
                        destination[:, :, start:stop].copy_(source[:, :primary_heads])
                    del source, destination
                pending.result()
                del chunk, scaled
            qkv0 = primary_qkv
            del primary_qkv
            on_secondary(actor.release_qkv_inputs)
            weight_owner.close()
        else:
            if not relay('x', packed):
                on_secondary(actor.allocate, 'x', (tokens, hidden), torch.float16)
                for start in range(0, tokens, pool.input_chunk):
                    stop = min(tokens, start + pool.input_chunk)
                    scaled = packed[start:stop] if packed is not None else target[start:stop].mul(1.0 / 16.0).half()
                    host = pool.input[:stop - start]
                    host.copy_(scaled, non_blocking=True)
                    torch.cuda.synchronize(primary)
                    on_secondary(actor.copy_slice, 'x', slice(start, stop), host)
                    del scaled
            pending = state._graph_executor.submit(_secondary_worker, actor.compute_qkv)
            qkv0 = _local_qkv(attention, target if packed is None else packed, qkv0, q_weight0, k_weight0,
                              rope_freqs, primary_heads, key_chunk, already_scaled=packed is not None,
                              outputs=values.get('primary_qkv'))
            pending.result()
        del q_weight0, k_weight0

        pending = state._graph_executor.submit(_secondary_worker, actor.compute_audio, audio_ranges, head_dim, audio_key_chunk, audio_query_chunk)
        audio0 = _local_audio(qkv0, audio_ranges, primary_heads, head_dim, audio_key_chunk, audio_query_chunk)
        pending.result()

        ops = load_sol_ops(require_dense=True)
        audio_skip_ranges = _exact_audio_skip_ranges(audio0, tokens)
        scale = head_dim ** (-0.5)
        if is_sol:
            config = dict(sol_config, scale=scale)
            configs=state.sol_stream_configs(config,primary,secondary,primary_heads,secondary_heads,graph_owned=True)
            pending = state._graph_executor.submit(_secondary_worker, actor.start_sol, configs[1])
            primary_stream, _ = _local_sol_stream(qkv0, configs[0])
            primary_iterator = iter(primary_stream)
            pending.result()
            timing=state.range_timing(primary,transformer_options)
            actor.profile=timing is not None
            report=run_ranges(tokens=tokens,primary=primary,pool=pool,returned=values['returned'],
                layout=fp8_output.joint(out0,audio0),
                target=target,transaction=transaction,next_primary=lambda:_local_sol_next(primary_iterator,out0,audio0),
                next_secondary=actor.next_sol,submit=lambda function,*args:state._graph_executor.submit(_secondary_worker,function,*args),
                pipeline=state.range_pipeline_enabled,timing=timing,secondary_timing=lambda:actor.last_timing,residual_sink=state.active_residual_checkpoint)
        else:
            timing=state.range_timing(primary,transformer_options)
            actor.profile=timing is not None
            primary_cursor=[0];secondary_cursor=[0]
            primary_batch = ExactVideoBatch.for_primary(largest_shard, transformer_options, primary)
            def next_primary():
                start=primary_cursor[0];stop=min(tokens,start+query_chunk)
                primary_cursor[0]=stop
                return start,_local_range(ops,qkv0,out0,start,stop,tokens,scale,audio0,audio_skip_ranges=audio_skip_ranges,video_batch=primary_batch)
            def next_secondary(slot):
                start=secondary_cursor[0];stop=min(tokens,start+query_chunk)
                secondary_cursor[0]=stop
                actor.compute_range(ops,start,stop,tokens,scale,audio_skip_ranges,slot)
                return (start,stop-start,True) if actor.last_half else (start,stop-start)
            report=run_ranges(tokens=tokens,primary=primary,pool=pool,returned=values['returned'],
                layout=fp8_output.joint(out0,audio0),
                target=target,transaction=transaction,next_primary=next_primary,next_secondary=next_secondary,
                submit=lambda function,*args:state._graph_executor.submit(_secondary_worker,function,*args),
                pipeline=state.range_pipeline_enabled,timing=timing,secondary_timing=lambda:actor.last_timing,residual_sink=state.active_residual_checkpoint,
                overlap_return=primary_batch.overlap_return(primary_heads, query_chunk))
        state.record_range_timing(report,tokens,(primary_heads,secondary_heads),transformer_options,sol_config=sol_config,devices=(primary.index,secondary.index))

    finally:
        if pending is not None:
            try:
                pending.result()
            except Exception:
                pass
        try:
            if primary_stream is not None:
                primary_stream.close()
        finally:
            try:
                weight_owner.close()
            finally:
                on_secondary(actor.reset)
