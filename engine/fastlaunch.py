"""Cached Triton / Gluon kernel launches (ZAYA_FASTLAUNCH=1, default; 0 = Triton's own launch path): the host path
of `kernel[grid](*args, **kwargs)` without the per-call binder, cache-key string, option parsing, launch metadata and
launcher closures.

A prefill launches ~9 Triton/Gluon kernels per layer (~360 per prompt) through JITFunction.run, which per call
binds the arguments (one native specialization per argument), builds the kernel-cache key (str() of the options
dict), checks the kernel's globals, builds launch metadata, calls the (empty) launch hook chains, allocates scratch
closures and finally calls the C launcher, which calls data_ptr() and cuPointerGetAttribute per tensor. Short
prefills are host-bound (measured: ~80% of a prompt's prefill thread time is host launch, Triton's jit.run
~44% of it), and the decode loop's joins wait for the GIL meanwhile.

Here JITFunction.run is wrapped. Per kernel and call shape (number of positional arguments, keyword names) a binder
is generated on first use: it type-guards every argument and returns a key at least as fine as Triton's
specialization -- constexpr parameters and launch options by value, tensors by (dtype, 16-byte alignment of the data
pointer), ints by (== 1, % 16 == 0, i32 / i64 / u64 range), floats as fp32, bools by value, None, other objects (TMA
descriptors, dtypes, functions) by identity with a strong reference kept -- plus the argument list Triton would pass
(parameters in signature order, defaults filled, tensors as their data pointers). The first call with a key goes
through Triton (compile / cache lookup / launch) and records its compiled kernel; later calls launch that kernel with
Triton's own C launcher. Same kernel, grid, arguments and stream: the launches are identical, only the host work is
less. Anything unusual (launch hooks set, callable grids, tuple arguments, a guard failing) takes Triton's path.

ZAYA_FASTLAUNCH_CHECK=1 (tests): every cached launch also runs Triton's binder + cache lookup and raises if Triton
would have picked another compiled kernel or passed other arguments.
"""

from __future__ import annotations

import os

import torch

_orig_run = None
_check = False
_MAXE = 1 << 14
stats = {"hit": 0, "miss": 0, "slow": 0}
_SIMPLE = (int, bool, str, float, type(None))
_TENSORS = (torch.Tensor, torch.nn.Parameter)


def _ikey_expr(x: str) -> str:
    """Triton's int specialization classes (native_specialize_impl): 1 -> constexpr 1, else i32 / i64 / u64 x
    divisibility by 16"""
    return (f"(1 if {x} == 1 else (3 if {x} & 15 == 0 else 2) + (0 if -2147483648 <= {x} <= 2147483647 else "
            f"(4 if -9223372036854775808 <= {x} <= 9223372036854775807 else 8)))")


class _Plan:
    """generated binder for one (kernel, positional count, keyword names) + its launch cache"""
    __slots__ = ("bind", "objs", "cache")

    def __init__(self, bind, objs):
        self.bind = bind
        self.objs = objs          # value positions keyed by identity (strong refs kept in the entry)
        self.cache: dict = {}


def _make_plan(fn, args, kwargs):
    params = fn.params
    names = [p.name for p in params]
    if len(args) > len(names):
        return None
    pidx = {n: i for i, n in enumerate(names)}
    ns = {"_kw": None}
    lines = ["def bind(a, k):"]
    keys, vals, objs = [], [], []
    for i, p in enumerate(params):
        if i < len(args):
            v, src = args[i], f"a[{i}]"
        elif p.name in kwargs:
            v, src = kwargs[p.name], f"k[{p.name!r}]"
        else:                      # default: a constant of this plan (no key part)
            ns[f"_d{i}"] = p.default
            vals.append(f"_d{i}")
            continue
        x = f"x{i}"
        lines.append(f"    {x} = {src}")
        t = type(v)
        if p.is_constexpr:
            if t not in _SIMPLE:
                return None
            ns[f"_t{i}"] = t
            lines.append(f"    if type({x}) is not _t{i}: return None")
            keys.append(x)
        elif t in _TENSORS:
            ns[f"_t{i}"] = t
            lines.append(f"    if type({x}) is not _t{i}: return None")
            lines.append(f"    p{i} = {x}.data_ptr()")
            keys += [f"{x}.dtype", f"p{i} & 15 == 0"]
            vals.append(f"p{i}")
            continue
        elif t is int:
            lines.append(f"    if type({x}) is not int: return None")
            keys.append(_ikey_expr(x))
        elif t is bool:
            lines.append(f"    if type({x}) is not bool: return None")
            keys.append(x)
        elif t is float:
            lines.append(f"    if type({x}) is not float: return None")
        elif v is None:
            lines.append(f"    if {x} is not None: return None")
        elif t in (tuple, list) or (callable(v) and not hasattr(v, "cache_key")):
            return None
        else:                      # descriptor / dtype / function: by identity
            ns[f"_t{i}"] = t
            lines.append(f"    if type({x}) is not _t{i}: return None")
            keys.append(f"id({x})")
            objs.append(len(vals))
        vals.append(x)
    for name, v in kwargs.items():       # launch options (num_warps, launch_pdl, maxnreg, ...): by value
        if name in pidx:
            continue
        t = type(v)
        if t not in _SIMPLE:
            return None
        ns[f"_o_{name}"] = t
        lines.append(f"    if type(k[{name!r}]) is not _o_{name}: return None")
        keys.append(f"k[{name!r}]")       # (an option, not an argument of the kernel)
    lines.append(f"    return ({', '.join(keys)},), ({', '.join(vals)}{',' if vals else ''})")
    exec("\n".join(lines), ns)
    return _Plan(ns["bind"], tuple(objs))


class _Entry:
    __slots__ = ("kernel", "launch", "fn_handle", "coop", "pdl", "meta", "ann", "ksig", "raw", "refs", "run", "desc")

    def __init__(self, kernel, refs, vals):
        self.kernel = kernel
        run = kernel.run          # CudaLauncher (handles initialised by the first launch)
        self.run = run
        self.fn_handle = kernel.function
        self.meta = kernel.packed_metadata
        self.refs = refs
        self.desc = None
        self.raw = (hasattr(run, "launch") and not getattr(run, "gsan_enabled", False)
                    and not getattr(run, "global_scratch_size", 1) and not getattr(run, "profile_scratch_size", 1))
        if self.raw:
            self.launch = run.launch
            self.coop = run.launch_cooperative_grid
            self.pdl = run.launch_pdl
            self.ann = run.arg_annotations
            self.ksig = run.kernel_signature
            self.desc = _desc_plan(kernel, run, vals)
            if self.desc is not None:
                import triton
                self.launch = triton.runtime.driver.active.utils.launch


def _same(a, b) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if type(a) in _SIMPLE:
        return a == b
    if type(a).__name__ == "PyCUtensorMap":      # the 128-byte CUtensorMap at the end of the object (driver.c)
        import ctypes
        off = type(a).__basicsize__ - 128
        return off >= 16 and ctypes.string_at(id(a) + off, 128) == ctypes.string_at(id(b) + off, 128)
    return False


def _desc_plan(kernel, run, vals):
    """TMA-descriptor arguments of this entry (fixed objects: keyed by identity) expanded once into the launcher's
    flat arguments ([tensor map, *shape, *strides] each, Triton's make_tensordesc_arg), instead of per launch. Checked
    against Triton's own expansion of this call (wrap_handle_tensordesc); None = not applicable / not identical."""
    try:
        import triton
        from triton.backends.driver import wrap_handle_tensordesc_impl
        from triton.backends.nvidia.driver import make_tensordesc_arg
        if run.launch is triton.runtime.driver.active.utils.launch or getattr(run, "gsan_enabled", False):
            return None
        sig = list(kernel.src.signature.values())
        if len(sig) != len(vals) or any(not isinstance(x, str) for x in sig):
            return None
        pos = [i for i, x in enumerate(sig) if x.startswith("tensordesc")]
        if not pos:
            return None
        meta = getattr(kernel.metadata, "tensordesc_meta", None)
        exps = [list(make_tensordesc_arg(vals[i], meta[k] if meta else None, None)) for k, i in enumerate(pos)]
        plan = (tuple(pos), tuple(tuple(e) for e in exps))
        got = []
        ref = wrap_handle_tensordesc_impl(lambda *a: got.append(a[-1]), dict(enumerate(sig)), meta,
                                          make_tensordesc_arg)
        ref(0, 0, 0, 0, 0, vals)
        mine = _expand(plan, vals)
        if len(got) != 1 or len(got[0]) != len(mine) or not all(_same(a, b) for a, b in zip(got[0], mine)):
            stats["desc_mismatch"] = stats.get("desc_mismatch", 0) + 1
            if "desc_dbg" not in stats:
                g0 = got[0] if got else []
                stats["desc_dbg"] = [len(got), len(g0), len(mine)] + [
                    (i, type(a).__name__, type(b).__name__, repr(a)[:60], repr(b)[:60], dir(a)[:40])
                    for i, (a, b) in enumerate(zip(g0, mine)) if not _same(a, b)][:4]
            return None
        stats["desc_plans"] = stats.get("desc_plans", 0) + 1
        return plan
    except Exception:  # noqa: BLE001
        stats["desc_error"] = stats.get("desc_error", 0) + 1
        return None


def _expand(plan, vals):
    pos, exps = plan
    out = []
    prev = 0
    for i, ex in zip(pos, exps):
        out += vals[prev:i]
        out += ex
        prev = i + 1
    out += vals[prev:]
    return out


_RT = None              # triton.knobs.runtime (set by install)
_HC = None              # triton.knobs.HookChain


def _fast_run(self, *args, grid, warmup, **kwargs):
    rt = _RT
    eh, xh = rt.launch_enter_hook, rt.launch_exit_hook
    if (warmup or self.pre_run_hooks or callable(grid) or rt.add_stages_inspection_hook is not None
            or (eh is not None and (type(eh) is not _HC or eh.calls))
            or (xh is not None and (type(xh) is not _HC or xh.calls))):
        stats["slow"] += 1
        return _orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
    plans = self._zfl
    if plans is None:
        plans = self._zfl = {}
    pk = (len(args), tuple(kwargs))
    plan = plans.get(pk, 0)
    if plan == 0:
        plan = plans[pk] = _make_plan(self, args, kwargs)
    b = plan.bind(args, kwargs) if plan is not None else None
    if b is None:
        stats["slow"] += 1
        return _orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
    key, vals = b
    dev = torch._C._cuda_getDevice()
    e = plan.cache.get((dev, key))
    if e is None:
        stats["miss"] += 1
        kernel = _orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        if kernel is not None and hasattr(kernel, "function"):
            if len(plan.cache) >= _MAXE:
                plan.cache.clear()
            plan.cache[(dev, key)] = _Entry(kernel, [vals[i] for i in plan.objs], vals)
        return kernel
    stats["hit"] += 1
    if _check:
        _verify(self, e, dev, args, kwargs, vals)
    n = len(grid)
    stream = torch._C._cuda_getCurrentRawStream(dev)
    if e.raw:
        if e.desc is not None:
            vals = _expand(e.desc, vals)
        e.launch(grid[0], grid[1] if n > 1 else 1, grid[2] if n > 2 else 1, stream, e.fn_handle, e.coop, e.pdl,
                 e.meta, None, None, None, None, None, e.ann, e.ksig, vals)
    else:
        e.run(grid[0], grid[1] if n > 1 else 1, grid[2] if n > 2 else 1, stream, e.fn_handle, e.meta, None, None,
              None, *vals)
    return e.kernel


def _verify(fn, e, dev, args, kwargs, vals):
    """Triton's own binder + cache lookup for this call must give the cached kernel and the same argument list"""
    from triton import knobs
    from triton.runtime.jit import compute_cache_key
    kw = dict(kwargs)
    kw["debug"] = kw.get("debug", fn.debug) or knobs.runtime.debug
    kw["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    kernel_cache, kernel_key_cache, _, _, binder = fn.device_caches[dev]
    bound_args, specialization, options = binder(*args, **kw)
    k = kernel_cache.get(compute_cache_key(kernel_key_cache, specialization, options))
    if k is not e.kernel:
        raise RuntimeError(f"ZAYA_FASTLAUNCH_CHECK: {fn} cached kernel differs from Triton's pick")
    bv = tuple(bound_args.values())
    if len(bv) != len(vals):
        raise RuntimeError(f"ZAYA_FASTLAUNCH_CHECK: {fn} argument count differs")
    for a, b in zip(bv, vals):
        if isinstance(a, torch.Tensor):
            ok = type(b) is int and a.data_ptr() == b
        else:
            ok = a is b or (type(a) in _SIMPLE and type(a) is type(b) and a == b)
        if not ok:
            raise RuntimeError(f"ZAYA_FASTLAUNCH_CHECK: {fn} argument differs: {a!r} vs {b!r}")
    stats["checked"] = stats.get("checked", 0) + 1


def install(on: bool | None = None):
    """wrap JITFunction.run (every Triton and Gluon kernel of the process); idempotent"""
    global _orig_run, _check, _orig_cf, _RT, _HC
    if on is None:
        on = os.environ.get("ZAYA_FASTLAUNCH", "1") == "1"
    from triton.runtime import jit as J
    if not on:
        if _orig_run is not None:
            J.JITFunction.run = _orig_run
            _orig_run = None
        if _orig_cf is not None:
            J.ConstexprFunction.__call__ = _orig_cf
            _orig_cf = None
        return False
    _check = os.environ.get("ZAYA_FASTLAUNCH_CHECK", "0") == "1"
    from triton import knobs
    _RT = knobs.runtime
    # launch hooks that are None or empty HookChains (Triton passes those to every launch: they call nothing) take
    # the cached path; anything else goes through Triton
    _HC = getattr(knobs, "HookChain", type(None))
    J.JITFunction._zfl = None         # per-kernel plans (instance attribute once used)
    if _orig_run is None:
        _orig_run = J.JITFunction.run
        J.JITFunction.run = _fast_run
    if _orig_cf is None and hasattr(J, "ConstexprFunction"):
        _orig_cf = J.ConstexprFunction.__call__
        J.ConstexprFunction.__call__ = _cf_call
    return True


_orig_cf = None


def _cf_call(self, *args, _semantic=None, **kwargs):
    """triton.cdiv / next_power_of_2 called from host code (int arguments, no code generator): the raw function,
    which is what ConstexprFunction.__call__ returns there after unwrapping (ints are not constexpr-wrapped)"""
    if _semantic is None and not kwargs:
        for a in args:
            if type(a) is not int:
                break
        else:
            return self.fn(*args)
    return _orig_cf(self, *args, _semantic=_semantic, **kwargs)
