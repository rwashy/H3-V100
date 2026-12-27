"""Promote the H3 residual in the model/root scope, before block malloc scopes."""
import ast
import functools
import hashlib
import inspect
import textwrap

MARKER = '_h3_v100_root_residual_forward'
_FACTORED_VIDEO_AST = 'c2a3673e3b53b23e5d1b7542534657971d065f5a01133d871c6f98e3712cdead'
_REVIEWED_AST = {
    '4e3e30ace93036f91b7bf7f36a7bb747ddeb24ec95727c7ea7e999febc708fc7',
    '977f3ba7e818df199cbd2e589038a52ba404e66ab2962e8bd7bebadadcb48a70',
}

@functools.lru_cache(maxsize=8)
def build(original):
    from comfy.ldm.minimax.model import MiniMaxH3Model
    if original is not MiniMaxH3Model._forward or original.__closure__:
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    except (OSError, TypeError, SyntaxError):
        return None
    signature = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    if signature == _FACTORED_VIDEO_AST:
        # 0.46.4 releases the temporary embeddings in _embed_and_pack. Promote
        # its returned residual before _run_blocks opens the first block scope.
        body = tree.body[0].body
        index = next(i for i, stmt in enumerate(body) if isinstance(stmt, ast.Assign)
                     and isinstance(stmt.value, ast.Call)
                     and getattr(stmt.value.func, 'attr', None) == '_run_blocks')
        body[index:index] = ast.parse('if h.is_cuda and h.dtype == torch.float16:\n    h = h.float()').body
        pack = next(index for index, stmt in enumerate(body) if isinstance(stmt, ast.Assign)
                    and isinstance(stmt.value, ast.Call)
                    and getattr(stmt.value.func, 'attr', None) == '_embed_and_pack')
        body[pack:pack] = ast.parse(
            '_reserve_fp8_entry(device, layout.seq_len, self.hidden_size, mod_segments, transformer_options)'
        ).body
        return _compile_forward(tree, original)
    if signature not in _REVIEWED_AST:
        return None
    function = tree.body[0]
    embedding_end = [i for i, node in enumerate(function.body)
                     if isinstance(node, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id == 't_vals'
                         for target in node.targets)]
    if len(embedding_end) != 1:
        return None
    # Compose both reviewed lifetime changes, rather than replacing the older
    # consumed-embedding cleanup when the root residual transform is selected.
    function.body[embedding_end[0]:embedding_end[0]] = ast.parse(
        'del video_embed, audio_embed, text_states\n'
    ).body
    indices = [i for i, node in enumerate(function.body)
               if isinstance(node, ast.Assign) and any(
                   isinstance(target, ast.Name) and target.id == 'prefetch_queue'
                   for target in node.targets)]
    if len(indices) != 1:
        return None
    function.body[indices[0]:indices[0]] = ast.parse(
        "if h.is_cuda and h.dtype == torch.float16:\n    h = h.float()\n"
    ).body
    return _compile_forward(tree, original)

def _compile_forward(tree, original):
    namespace = dict(original.__globals__)
    namespace['_reserve_fp8_entry'] = _reserve_fp8_entry
    exec(compile(ast.fix_missing_locations(tree), '<H3 reviewed root residual lifetime>', 'exec'), namespace)
    generated = namespace[original.__name__]
    setattr(generated, MARKER, True)
    return generated


def _reserve_fp8_entry(device, tokens, hidden, segments, options):
    """Move first-block reclaim before packing. Actual QKV admission still owns all capacity checks."""
    import torch
    from ..multigpu.dual_attention import DualExactAttentionState, OPTION_KEY, _ProbeUnavailable, _recoverable_probe_failure
    from ..quantization.weight_profile import WINDOWED_VIDEO_PROFILES, dual_attention_decode_extra_bytes
    state = options.get(OPTION_KEY)
    if (not isinstance(state, DualExactAttentionState) or state.weight_profile not in WINDOWED_VIDEO_PROFILES
            or not state.residual_checkpoint_enabled or not state._root_residual_owned
            or device.type != 'cuda' or torch.is_grad_enabled() or hidden != 5376
            or tokens < max(65536, state.performance_floor_tokens)
            or (device.index, (tokens, hidden)) in state.last_head_splits):
        return
    from .graph_capacity import active_primary_graph
    from .runtime_memory import CONTROLLER_KEY, request_cuda_headroom
    if options.get(CONTROLLER_KEY) is None or active_primary_graph(device) is None:
        return
    residual_bytes = tokens * hidden * 4
    free, total = torch.cuda.mem_get_info(device)
    if 5 * residual_bytes <= total:
        return
    from ..quantization.h3_mixed_precision import _audio_ranges_from_mod_segments
    ranges = _audio_ranges_from_mod_segments(segments, tokens)
    try:
        runtime, admission, _ = state._select_admission(
            device.index, tokens, hidden, active_phases=('attention',), query_chunk=state.query_chunk,
            audio_rows=sum(stop - start for start, stop in ranges),
            audio_key_chunk=int(options.get('v100_h3_qkv_chunk_tokens', 1024)),
            attention_primary_heads=28, attention_qkv_preallocated=True,
            attention_decode_extra_bytes=dual_attention_decode_extra_bytes(state.weight_profile),
            attention_residual_backup_bytes=residual_bytes)
    except Exception as error:
        if isinstance(error, _ProbeUnavailable) or _recoverable_probe_failure(error):
            return
        raise
    if runtime is None:
        return
    plan = admission.attention
    rope_bytes = tokens * 192 * 4
    target = residual_bytes + rope_bytes + plan.primary_required_bytes + plan.primary_reserve_bytes
    if free < target <= total:
        request_cuda_headroom(device, options, reason='fp8-entry', required_free_bytes=target,
                              minimum_reclaimable_mib=0, allow_vbar_release=True)
