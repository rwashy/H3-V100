"""Shorten the lifetime of two *private* Euler buffers on large AV batches."""
import ast
import functools
import hashlib
import inspect
import textwrap
import torch

# Only the reviewed KSAMPLER and ordinary no-churn Euler are eligible.
# The prepared model, masks, callback (including x0), and postprocessing
# stay in their original scope. No other sampler instance is modified.
_SAMPLE = 'cacf00387fb2b9d0e076c68e0bd3f75d104801aa8d34239115b3208153ed8dac'
_EULER = '99f8bdfbee364d5925d659703e0f398b8fa387dea46036dce43e809356c3b0fc'
_LOOP = """
with torch.no_grad():
    s_in = noise.new_ones([noise.shape[0]])
    for i in _sampling.trange(len(sigmas)-1, disable=disable_pbar):
        sigma_hat = sigmas[i]
        denoised = model_k(noise, sigma_hat*s_in, **extra_args)
        d = _sampling.to_d(noise, sigma_hat, denoised)
        k_callback({'x': noise, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigma_hat, 'denoised': denoised})
        dt = sigmas[i+1]-sigma_hat
        noise = noise + d*dt
        del d, denoised
    samples = noise
"""

def _checked(fn, signature):
    source = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    digest = hashlib.sha256(ast.dump(tree.body[0], include_attributes=False).encode()).hexdigest()
    return tree if digest == signature else None

@functools.lru_cache(maxsize=4)
def _build(sample, euler):
    from comfy.k_diffusion import sampling
    try:
        parent = _checked(sample, _SAMPLE)
        original = getattr(euler, '__wrapped__', None)
        if (parent is None or hasattr(sample, '__wrapped__') or original is None
                or euler.__code__ is not torch.no_grad()(lambda: None).__code__
                or original.__globals__ is not vars(sampling)
                or _checked(original, _EULER) is None):
            return None
        # Inline instead of forwarding the initial *scaled* noise through
        # another call frame for the duration of the whole sampler.
        fn = parent.body[0]
        fn.name = '_bounded_sample'
        fn.body[8:9] = ast.parse(_LOOP).body
        scope = dict(sample.__globals__, _sampling=sampling)
        exec(compile(ast.fix_missing_locations(parent), '<H3 Euler lifetime>', 'exec'), scope)
        return scope[fn.name]
    except (OSError, TypeError, ValueError, SyntaxError, AttributeError):
        return None

def bounded_euler(executor, *args, **kwargs):
    from comfy import samplers
    from comfy.k_diffusion import sampling
    sampler = getattr(executor, 'class_obj', None)
    if (type(sampler) is samplers.KSAMPLER and not kwargs and len(args) == 8
            and getattr(getattr(executor, 'original', None), '__func__', None) is samplers.KSAMPLER.sample
            and len(getattr(executor, 'wrappers', ())) == 1
            and sampler.sampler_function is sampling.sample_euler
            and not sampler.extra_options and not sampler.inpaint_options
            and type(args[4]) is torch.Tensor and args[4].is_cuda
            and not args[4].is_nested and args[4].dtype == torch.float32
            and args[4].ndim == 3 and args[4].nbytes >= 32*2**20
            and type(args[1]) is torch.Tensor and args[1].ndim == 1 and len(args[1]) >= 3
            and not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()):
        run = _build(samplers.KSAMPLER.sample, sampling.sample_euler)
        if run is not None:
            return run(sampler, *args)
    return executor(*args, **kwargs)
