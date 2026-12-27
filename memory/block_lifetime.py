"""Release the completed attention input before allocating the MLP input."""
import ast
import functools
import inspect
import textwrap
_WITH_ATTENTION = """
def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
    attention = self.attn if attention is None else attention
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
    x = _mod_gate(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
    h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
    return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
"""
_EXPECTED = '\ndef forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}):\n    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)\n    h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)\n    x = _mod_gate(x, gate_msa, self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)\n    h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)\n    return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)\n'

@functools.lru_cache(maxsize=16)
def compatible(original, *, with_attention=False):
    """Do not silently replace other plugins' forwards or changed upstream math."""
    from comfy.ldm.minimax.model import DiTBlock
    if original is not DiTBlock.forward:
        return False
    try:
        actual = ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
        expected = ast.parse(_WITH_ATTENTION if with_attention else _EXPECTED).body[0]
        return ast.dump(actual, include_attributes=False) == ast.dump(expected, include_attributes=False)
    except (OSError, TypeError, SyntaxError):
        return False

def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options):
    from comfy.ldm.minimax.model import _mod_gate, _mod_scale_shift
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
    x = _mod_gate(x, gate_msa, self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
    del h
    h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
    return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)


def grouped_block(self, x, t_emb, mod_segments, rope_freqs, transformer_options, attention=None):
    """Reviewed DiTBlock forward. Reuse one MLP context across all modulation segments."""
    from comfy.ldm.minimax.model import _mod_gate, _mod_scale_shift
    from ..quantization.fp8_residual import finish
    attention = self.attn if attention is None else attention
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaln_proj(t_emb)
    h = _mod_scale_shift(self.norm1(x), shift_a, scale_a, mod_segments)
    x = _mod_gate(x, gate_a, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
    del h
    return finish(self, x, shift_m, scale_m, gate_m, mod_segments, transformer_options)


def tiled_w6_block(self, x, t_emb, mod_segments, rope_freqs, transformer_options, attention=None, *, rows=8192):
    """Keep full-context attention and finish the token-independent MLP one tile at a time."""
    from comfy.ldm.minimax.model import _mod_gate, _mod_scale_shift
    attention = self.attn if attention is None else attention
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaln_proj(t_emb)
    h = _mod_scale_shift(self.norm1(x), shift_a, scale_a, mod_segments)
    x = _mod_gate(x, gate_a, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
    del h
    for start, stop, mod_row in mod_segments:
        for i in range(start, stop, rows):
            tile = x[i:min(stop, i + rows)]
            idx = mod_row
            if getattr(mod_row, "ndim", 0) > 0 and mod_row.shape[0] > 1:
                offset = i - start
                idx = mod_row[offset:offset + tile.shape[0]]
            local = [(0, tile.shape[0], idx)]
            h = _mod_scale_shift(self.norm2(tile), shift_m, scale_m, local)
            tile.copy_(_mod_gate(tile, gate_m, self.mlp(h), local))
            del h
    return x
