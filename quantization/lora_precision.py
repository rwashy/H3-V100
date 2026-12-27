"""Per-invocation LoRA preparation for an isolated H3 study.

No process-wide patch, altered residency flags or secondary weight cache.
An unrecognized format keeps the existing ComfyUI cast path.
"""
import torch
from .weight_profile import FP8_E4M3_PROFILE, W4A8_IMAGE_PROFILE, W6A8_PROFILE, weight_profile_from_options

OPTION = 'v100_h3_lora_precision'
DEFAULT = 'pinned'


def whole_linear(linear, value, options):
    """Use the same effective LoRA weight for unchunked calls and tiles.

    The caller owns the cast lifetime. Do not bypass custom forwards, hooks,
    input quantization or nonstandard patches on the ordinary path.
    """
    if (not getattr(linear, 'comfy_force_cast_weights', False)
            or not hasattr(linear, '_forward') or 'forward' in vars(linear)
            or linear._forward_hooks or linear._forward_pre_hooks
            or value.ndim != 2 or value.requires_grad
            or _policy(linear, value.dtype, value.device, options) not in ('direct', 'pinned', 'packed')):
        return linear(value)
    from contextlib import ExitStack
    from comfy.ops import run_every_op
    run_every_op()
    with ExitStack() as stack:
        weight, bias = prepare(stack, linear, value.device, value.dtype, options)
        return linear._forward(value, weight, bias)


class _UnsupportedSource(Exception):
    """An optional source cannot reproduce the ordinary Comfy geometry."""

def _policy(linear, dtype, device, options):
    mode=options.get(OPTION, DEFAULT) if isinstance(options,dict) else 'native'
    profile = weight_profile_from_options(options)
    grouped = profile in (W6A8_PROFILE, W4A8_IMAGE_PROFILE)
    if (mode not in ('direct','pinned','fp8') or (not grouped and profile != FP8_E4M3_PROFILE)
            or options.get('v100_h3_token_refiner_attention')
            or (not grouped and (options.get('v100_h3_image_no_audio')
                                 or getattr(linear,'quant_format',None)!='float8_e4m3fn'))
            or dtype not in (torch.float16,torch.float32) or device.type!='cuda' or torch.is_grad_enabled()
            or not hasattr(linear,'_v')
            or getattr(linear,'_combined_linear',None) is not None
            or getattr(linear,'bias',None) is not None or getattr(linear,'pre_quant_scale',None) is not None
            or getattr(linear,'weight_function',None) or getattr(linear,'bias_function',None)):
        return 'native'
    try:
        from comfy.model_patcher import LowVramPatch
        from comfy.weight_adapter.lora import LoRAAdapter
    except ImportError:
        return 'native'
    patch=getattr(linear,'weight_lowvram_function',None)
    w=getattr(linear,'weight',None)
    base=getattr(w,'_qdata',None)
    scale=getattr(getattr(w,'_params',None),'scale',None)
    if (type(patch) is not LowVramPatch or not isinstance(getattr(patch,'patches',None),dict)
            or not isinstance(getattr(patch,'key',None),str)
            or not hasattr(patch,'prepared_patches')):
        return 'native'
    if grouped:
        from .grouped_lora import supports
        if mode=='fp8' or not supports(linear, dtype, options, profile):
            return 'native'
    elif (not isinstance(base,torch.Tensor) or base.dtype!=torch.float8_e4m3fn
            or base.device.type!='cpu' or base.ndim!=2 or tuple(w.shape)!=tuple(base.shape)
            or not isinstance(scale,torch.Tensor) or scale.numel()!=1 or scale.device.type!='cpu'
            or w.dtype!=torch.float32 or getattr(w,'_layout_cls',None) not in
                 ('TensorCoreFP8E4M3Layout','TensorCoreFP8Layout')):
        return 'native'
    if _ordinary_entries(patch.patches.get(patch.key),w,LoRAAdapter):
        if profile == W4A8_IMAGE_PROFILE:
            # Match Comfy's steady-state, re-quantized pages on a miss too.
            # The source seed and the lifetime of the page belong to Comfy.
            return 'packed'
        return mode
    return 'native'


def _ordinary_entries(entries, w, LoRAAdapter):
    if not isinstance(entries,(tuple,list)) or not entries:
        return False
    for entry in entries:
        if not isinstance(entry,(tuple,list)) or len(entry)!=5:
            return False
        _,op,model_strength,offset,fn=entry
        if type(op) is not LoRAAdapter or model_strength!=1 or offset is not None or fn is not None:
            return False
        weights=getattr(op,'weights',None)
        if not isinstance(weights,(tuple,list)) or len(weights)!=6:return False
        up,down,_,mid,dora,reshape=weights
        if (mid is not None or dora is not None or reshape is not None
                or not all(isinstance(t,torch.Tensor) and t.ndim==2 and t.device.type=='cpu' for t in (up,down))
                or min(up.shape[1],down.shape[0])<1
                or up.shape[0]!=w.shape[0] or down.shape[1]!=w.shape[1] or up.shape[1]!=down.shape[0]):
            return False
    return True


def _from_source(linear,device,dtype,prefer_pin=False,*,source=None):
    # Never apply LoRA to the already patched VBAR page. Dequantization
    # allocates a fresh dense weight, so the in-place adapter owns its input.
    from comfy.quant_ops import QuantizedTensor
    from dataclasses import replace
    from .lora_host import from_existing_pin
    w=from_existing_pin(linear,device) if prefer_pin else source
    if w is None:w=linear.weight
    raw=w._qdata.to(device=device)
    try:
        if w._layout_cls=='AsymW4A8Int8Layout':
            # All grouped fields move together, including per-output scales and codebook.
            params=replace(w._params.to_device(raw.device),orig_dtype=dtype)
        else:
            params=replace(w._params,scale=w._params.scale.to(device=raw.device),orig_dtype=dtype)
        src=QuantizedTensor(raw,w._layout_cls,params)
    except (AttributeError,TypeError,ValueError,NotImplementedError) as exc:
        raise _UnsupportedSource() from exc
    if (dtype==torch.float16 and raw.dtype==torch.float8_e4m3fn
            and source is not None and source is not linear.weight):
        from .fp8_pages import ACTIVE
        state=ACTIVE.get()
        if state is not None:
            from .fp8_fusion import apply
            fused=apply(linear,src,device)
            state.stats[('fused_' if fused is not None else 'eager_')+str(raw.size(0))]+=1
            if fused is not None:
                return fused
    base=src.dequantize()
    del raw,src,w
    if base.dtype!=dtype or base.device!=device or base.shape!=linear.weight.shape:
        raise _UnsupportedSource()
    # Do not suppress a malformed adapter or a failed LoRA multiply.
    merged=linear.weight_lowvram_function(base)
    if (merged.dtype!=dtype or merged.device!=device or merged.shape!=linear.weight.shape):
        raise _UnsupportedSource()
    return merged

def _resident(linear,weight,dtype,device,prefer_pin=False):
    # Only called on a resident VBAR wrapper. The caller still owns its pin.
    if (weight is getattr(linear,'_v_weight',None)
            and getattr(linear.weight_lowvram_function,'prepared_patches',True) is None
            and not torch.cuda.is_current_stream_capturing()):
        try:
            return _from_source(linear,weight.device,dtype,prefer_pin)
        except (torch.cuda.OutOfMemoryError, _UnsupportedSource):
            # Preserve the existing dense path when this extra merge cannot fit.
            pass
    return weight.to(dtype=dtype).dequantize()

def _image_weight(stack, linear, device, dtype, options, *, packed):
    """Keep the native page pinned until the caller has finished this linear."""
    from contextlib import ExitStack
    from comfy.ops import CastBiasWeightContext
    from comfy.quant_ops import QuantizedTensor
    from ..memory.cast_failure_cleanup import owned_casts
    with owned_casts((linear,), device, options, stage='w4'), ExitStack() as current:
        weight, bias = current.enter_context(CastBiasWeightContext(
            linear, input=None, dtype=linear.weight.dtype if packed else dtype,
            device=device, bias_dtype=dtype, offloadable=True,
            compute_dtype=dtype, want_requant=packed))
        # A resident FP32 output can use Comfy's quantized activation path.
        # The three half-precision projections always need an expanded matrix.
        if isinstance(weight, QuantizedTensor) and (dtype != torch.float32 or linear._full_precision_mm):
            weight = weight.to(dtype=dtype).dequantize()
        stack.enter_context(current.pop_all())
        return weight, bias


def prepare(stack,linear,device,dtype,options):
    from .fp8_lookahead import drain
    drain()
    pair=_prepare(stack,linear,device,dtype,options)
    if dtype==torch.float16 and weight_profile_from_options(options)==FP8_E4M3_PROFILE:
        from .fp8_lookahead import launch
        launch(linear,stack)
    return pair

def _prepare(stack,linear,device,dtype,options):
    from comfy.ops import CastBiasWeightContext
    from comfy.quant_ops import QuantizedTensor
    from ..memory.cast_failure_cleanup import dense_cast_weight
    mode=_policy(linear,dtype,device,options)
    if mode=='pinned' and weight_profile_from_options(options)==FP8_E4M3_PROFILE:
        from .fp8_pages import borrow
        from .fp8_pages import ACTIVE as pages_active
        state=pages_active.get()
        if state is not None and state.host_job is not None and linear in state.host_hints:
            from .fp8_host_hint import finish
            finish(state)
        from .fp8_lookahead import take
        share=False
        if dtype==torch.float32:
            from .fp8_readout_reuse import allowed
            share=allowed(linear,device,options)
        current=take(linear,device,dtype,share=share)
        if current is None and share:
            from .fp8_prepared import try_merge
            from .fp8_pages import ACTIVE
            try:
                current=try_merge(linear,device,ACTIVE.get().stats,readout=True)
            except torch.cuda.OutOfMemoryError:
                ACTIVE.get().stats['readout_oom']+=1
        if current is None:
            current=borrow(linear,device,dtype)
        if current is not None:
            return current,None
    if mode=='packed':
        direct=None
        if dtype==torch.float32 and tuple(linear.weight.shape)==(5376,7168):
            from ..image.image_direct import ACTIVE
            direct=ACTIVE.get()
            if direct is not None and linear in direct.pending:
                return direct.consume(linear,device)
        external = hasattr(linear, '_prefetch')
        try:
            pair=_image_weight(stack, linear, device, dtype, options, packed=True)
            if direct is not None and external:
                direct.remember(linear,device,*pair)
            return pair
        except torch.cuda.OutOfMemoryError:
            # Do not reenter a cast managed by a prefetch owner. The enclosing
            # projection or MLP still has its ordinary allocation recovery.
            if external:
                raise
        # Drop all failed allocations before one conventional cast. An adapter
        # error or a second allocation failure must remain visible to Comfy.
        return _image_weight(stack, linear, device, dtype, options, packed=False)
    if mode=='pinned' and weight_profile_from_options(options) in (W6A8_PROFILE, W4A8_IMAGE_PROFILE):
        from .grouped_lora import from_clean_pin
        current = from_clean_pin(linear, device, dtype)
        if current is not None:
            return current, None
    # Asking for the wrapper's logical dtype delays materialization on hits.
    # On misses, Comfy uses compute_dtype to merge and maintains its own page.
    cast_dtype=dtype if mode=='native' else linear.weight.dtype
    weight,bias=stack.enter_context(CastBiasWeightContext(linear,input=None,dtype=cast_dtype,
          device=device,bias_dtype=dtype,offloadable=True,compute_dtype=dtype,want_requant=(mode=='fp8')))
    if mode!='native' and isinstance(weight,QuantizedTensor):
        if mode in ('direct','pinned'):
            return _resident(linear,weight,dtype,device,mode=='pinned'),bias
        return weight.to(dtype=dtype).dequantize(),bias
    if (mode=='native' and bias is None and dtype==torch.float32
            and weight_profile_from_options(options)==W6A8_PROFILE and isinstance(weight,QuantizedTensor)):
        from .video_w6_native import prepare as prepare_native
        native = prepare_native(linear, weight, options)
        if native is not None:
            return native, None
    return dense_cast_weight(weight,dtype),bias
