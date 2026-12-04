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
    exec(compile(ast.fix_missing_locations(tree), '<H3 reviewed root residual lifetime>', 'exec'), namespace)
    generated = namespace[original.__name__]
    setattr(generated, MARKER, True)
    return generated
