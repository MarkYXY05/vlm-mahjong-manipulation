"""Standalone capability interpreter. The supervisor passes this trusted file with -c."""

import ast
import builtins
import inspect
import json
import math
import operator
import os
import resource
import site
import struct
import sys


# -I -S suppresses user paths, startup customizations and .pth files. Add only
# interpreter installation directories to locate the preinstalled numeric library.
prefix = os.path.dirname(os.path.dirname(sys.executable))
for directory in site.getsitepackages([prefix, sys.base_prefix]):
    if directory not in sys.path:
        sys.path.append(directory)
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
os.environ.clear()


class LanguageError(ValueError):
    pass


class Op:
    """An opaque language capability. Only Interpreter.call can invoke it."""

    def __init__(self, group, name, receiver=None):
        self.group, self.name, self.receiver = group, name, receiver

    def __repr__(self):
        return "<" + self.group + "." + self.name + ">"


class Scope:
    def __init__(self, parent=None):
        self.values = {}
        self.parent = parent
        self.root = parent.root if parent else self
        self.global_names = set()

    def lookup(self, name):
        if name in self.global_names:
            return self.root.values[name]
        if name in self.values:
            return self.values[name]
        if self.parent:
            return self.parent.lookup(name)
        raise LanguageError("unknown name " + name)

    def mapping(self, name):
        return self.root.values if name in self.global_names else self.values


class Function:
    def __init__(self, node, scope, expression):
        self.node, self.scope = node, scope
        args = node.args
        p = inspect.Parameter
        positional = list(args.posonlyargs) + list(args.args)
        defaults = [p.empty] * (len(positional) - len(args.defaults))
        defaults.extend(expression(item, scope) for item in args.defaults)
        parameters = [
            p(arg.arg, p.POSITIONAL_ONLY if i < len(args.posonlyargs) else p.POSITIONAL_OR_KEYWORD,
              default=defaults[i]) for i, arg in enumerate(positional)
        ]
        if args.vararg:
            parameters.append(p(args.vararg.arg, p.VAR_POSITIONAL))
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            parameters.append(p(arg.arg, p.KEYWORD_ONLY,
                                default=p.empty if default is None else expression(default, scope)))
        if args.kwarg:
            parameters.append(p(args.kwarg.arg, p.VAR_KEYWORD))
        self.signature = inspect.Signature(parameters)

    def __repr__(self):
        return "<program function>"


class Return(Exception):
    pass


class Break(Exception):
    pass


class Continue(Exception):
    pass


def exported(obj, names):
    return {name: getattr(obj, name) for name in names.split() if hasattr(obj, name)}


NUMPY = exported(np, """
    abs absolute all allclose amax amin any arange arccos arcsin arctan arctan2
    argmax argmin argpartition argsort argwhere array array_equal asarray atleast_1d
    atleast_2d average bincount broadcast_arrays broadcast_to ceil clip column_stack
    concatenate convolve copy cos count_nonzero cross cumsum deg2rad diff dot empty_like
    exp expand_dims eye flatnonzero flip fliplr flipud floor full full_like gradient
    histogram histogram2d hypot identity indices interp intersect1d isclose isfinite
    isinf isin isnan linspace log log10 logical_and logical_not logical_or logical_xor
    max maximum mean median meshgrid min minimum moveaxis multiply nanargmax nanargmin
    nanmax nanmean nanmedian nanmin nanpercentile nanquantile nanstd nansum nonzero
    ones ones_like outer pad partition percentile power prod ptp quantile rad2deg
    ravel repeat reshape rint roll round row_stack searchsorted sign sin sort split
    sqrt square squeeze stack std subtract sum swapaxes take tan tensordot tile
    transpose tril triu unique unravel_index var vstack where zeros zeros_like
    dstack hstack einsum divide add floor_divide trunc heaviside
""")
# empty_like can expose bytes left by prior internal allocations. Deterministic
# zero initialization also makes immutable camera observations easier to reason about.
NUMPY["empty_like"] = np.zeros_like
LINALG = exported(np.linalg, "norm solve inv pinv lstsq svd det eigh eigvalsh matrix_rank")
MATH = exported(math, """
    acos acosh asin asinh atan atan2 atanh ceil copysign cos cosh degrees dist erf erfc
    exp expm1 fabs factorial floor fmod frexp fsum gamma gcd hypot isclose isfinite
    isinf isnan ldexp lgamma log log10 log1p log2 modf pow prod radians sin sinh
    sqrt tan tanh trunc
""")
ARRAY_METHODS = exported(np.ndarray, """
    all any argmax argmin argsort astype clip copy diagonal flatten item max mean
    min nonzero prod ptp ravel repeat reshape round squeeze std sum swapaxes take
    tolist transpose var fill cumsum
""")
PLAIN_METHODS = {
    dict: exported(dict, "get items keys values copy setdefault update pop clear"),
    list: exported(list, "append extend insert pop remove reverse clear copy count index"),
    tuple: exported(tuple, "count index"),
    set: exported(set, "add discard remove clear copy union intersection difference"),
    str: exported(str, "join split strip lstrip rstrip lower upper startswith endswith replace count find"),
}
TYPES = {t.__name__: t for t in (int, float, bool, str, tuple, list, dict, set)}
DTYPES = exported(np, "bool_ int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 float32 float64")
BUILTINS = exported(builtins, "abs all any divmod enumerate len max min pow range reversed round sorted sum zip")
BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.MatMult: operator.matmul, ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_, ast.BitXor: operator.xor, ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
INPLACE = {op: getattr(operator, "i" + fn.__name__.rstrip("_")) for op, fn in BINOPS.items()}
COMPARE = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Is: operator.is_, ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}
UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_, ast.Invert: operator.invert}
MODULE_NP, MODULE_MATH, MODULE_LINALG = Op("module", "numpy"), Op("module", "math"), Op("module", "linalg")


def attribute(obj, name):
    """Every member access crosses a registry. No program-provided attribute lookup."""
    if obj is MODULE_NP:
        if name in NUMPY:
            return Op("numpy", name)
        if name in DTYPES:
            return DTYPES[name]
        if name in ("pi", "e", "nan", "inf"):
            return {"pi": math.pi, "e": math.e, "nan": math.nan, "inf": math.inf}[name]
        if name == "newaxis":
            return None
        if name == "linalg":
            return MODULE_LINALG
        if name in ("mgrid", "ogrid"):
            return Op("grid", name)
        if name == "ndarray":
            return np.ndarray
    elif obj is MODULE_LINALG and name in LINALG:
        return Op("linalg", name)
    elif obj is MODULE_MATH:
        if name in MATH:
            return Op("math", name)
        if name in ("pi", "e", "tau", "inf", "nan"):
            return {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf, "nan": math.nan}[name]
    elif isinstance(obj, (np.ndarray, np.generic)):
        if name in ARRAY_METHODS:
            return Op("array", name, obj)
        if name in ("shape", "size", "ndim", "dtype", "T"):
            return {"shape": obj.shape, "size": obj.size, "ndim": obj.ndim,
                    "dtype": obj.dtype, "T": obj.T}[name]
    elif isinstance(obj, np.dtype) and name in ("name", "kind", "itemsize"):
        return {"name": obj.name, "kind": obj.kind, "itemsize": obj.itemsize}[name]
    elif name in PLAIN_METHODS.get(type(obj), {}):
        return Op("method", name, obj)
    raise LanguageError("unavailable member " + name)


def numeric_input(value):
    if type(value) in (bool, int, float, str, type(None)) or value is Ellipsis:
        return
    if isinstance(value, (np.ndarray, np.generic, np.dtype)):
        dtype = value if isinstance(value, np.dtype) else value.dtype
        if dtype.kind in "buif":
            return
    if isinstance(value, type) and value in tuple(DTYPES.values()) + (int, float, bool):
        return
    if type(value) in (list, tuple):
        for item in value:
            numeric_input(item)
        return
    raise LanguageError("numeric operation received a non-numeric capability or unsupported dtype")


def numeric_result(value):
    if isinstance(value, (np.ndarray, np.generic)):
        if value.dtype.kind not in "buif":
            raise LanguageError("only boolean, integer and floating-point arrays are available")
    elif type(value) in (tuple, list):
        for item in value:
            numeric_result(item)
    return value


def operator_result(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return numeric_result(value)
    return value


class Interpreter:
    def __init__(self, source):
        tree = ast.parse(source, filename="<operator program>", mode="exec")
        if sum(1 for _ in ast.walk(tree)) > 20000:
            raise LanguageError("program exceeds the syntax tree limit")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                raise LanguageError("private attributes are unavailable")
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                raise LanguageError("private runtime names are unavailable")
        self.remaining = 2000000
        self.root = Scope()
        self.root.values.update(TYPES)
        self.root.values.update({k: Op("builtin", k) for k in BUILTINS})
        self.root.values.update({k: Op("builtin", k) for k in ("print", "isinstance", "map", "filter")})
        self.root.values.update(np=MODULE_NP, math=MODULE_MATH)
        self.block(tree.body, self.root)
        self.act = self.root.lookup("act")
        if not isinstance(self.act, Function):
            raise LanguageError("define a function act(s, fixed, wrist)")

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise LanguageError("program exceeded the per-call operation limit")

    def call(self, fn, args, kwargs):
        if isinstance(fn, Function):
            local = Scope(fn.scope)
            bound = fn.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            local.values.update(bound.arguments)
            if isinstance(fn.node, ast.Lambda):
                return self.expr(fn.node.body, local)
            try:
                self.block(fn.node.body, local)
            except Return as end:
                return end.args[0]
            return None
        if isinstance(fn, type):
            if fn in TYPES.values():
                return fn(*args, **kwargs)
            if fn in DTYPES.values():
                for arg in list(args) + list(kwargs.values()):
                    numeric_input(arg)
                return numeric_result(fn(*args, **kwargs))
        if not isinstance(fn, Op):
            raise LanguageError("value is not a callable program operation")
        if fn.group in ("numpy", "linalg", "array"):
            for arg in list(args) + list(kwargs.values()):
                numeric_input(arg)
            if fn.group == "array":
                array = np.asarray(fn.receiver)
                result = ARRAY_METHODS[fn.name](array, *args, **kwargs)
            else:
                table = NUMPY if fn.group == "numpy" else LINALG
                result = table[fn.name](*args, **kwargs)
            return numeric_result(result)
        if fn.group == "math":
            return MATH[fn.name](*args, **kwargs)
        if fn.group == "method":
            return PLAIN_METHODS[type(fn.receiver)][fn.name](fn.receiver, *args, **kwargs)
        if fn.group != "builtin":
            raise LanguageError("this capability is not callable")
        if fn.name == "print":
            return None
        if fn.name == "isinstance":
            allowed = tuple(TYPES.values()) + tuple(DTYPES.values()) + (np.ndarray,)
            choices = args[1] if type(args[1]) is tuple else (args[1],)
            if not all(isinstance(t, type) and t in allowed for t in choices):
                raise LanguageError("isinstance requires a public type")
            return isinstance(args[0], choices)
        if fn.name in ("map", "filter"):
            operation, sequences = args[0], args[1:]
            if fn.name == "map":
                return (self.call(operation, list(items), {}) for items in zip(*sequences))
            return (item for item in sequences[0] if self.call(operation, [item], {}))
        if fn.name in ("min", "max", "sorted") and kwargs.get("key") is not None:
            key = kwargs["key"]
            kwargs["key"] = lambda x: self.call(key, [x], {})
        return BUILTINS[fn.name](*args, **kwargs)

    def index(self, node, scope):
        if isinstance(node, ast.Index):  # Python 3.8
            return self.expr(node.value, scope)
        if isinstance(node, ast.ExtSlice):
            return tuple(self.index(dim, scope) for dim in node.dims)
        if isinstance(node, ast.Slice):
            return slice(*(self.expr(x, scope) if x is not None else None
                           for x in (node.lower, node.upper, node.step)))
        return self.expr(node, scope)

    def location(self, target, scope):
        if isinstance(target, ast.Name):
            return scope.mapping(target.id), target.id
        if isinstance(target, ast.Subscript):
            obj = self.expr(target.value, scope)
            if type(obj) not in (list, dict, np.ndarray):
                raise LanguageError("only lists, dicts and arrays support item assignment")
            return obj, self.index(target.slice, scope)
        raise LanguageError("assignment requires a name or subscript")

    def assign(self, target, value, scope):
        if isinstance(target, (ast.Tuple, ast.List)):
            items = list(value)
            if len(items) != len(target.elts):
                raise LanguageError("unpacking target length mismatch")
            for node, item in zip(target.elts, items):
                self.assign(node, item, scope)
        else:
            obj, key = self.location(target, scope)
            obj[key] = value

    def expanded(self, nodes, scope):
        values = []
        for n in nodes:
            if isinstance(n, ast.Starred):
                values.extend(self.expr(n.value, scope))
            else:
                values.append(self.expr(n, scope))
        return values

    def comprehension(self, node, scope):
        local = Scope(scope)

        def visit(i):
            if i == len(node.generators):
                if isinstance(node, ast.DictComp):
                    yield (self.expr(node.key, local), self.expr(node.value, local))
                else:
                    yield self.expr(node.elt, local)
                return
            gen = node.generators[i]
            for value in self.expr(gen.iter, local):
                self.tick()
                self.assign(gen.target, value, local)
                if all(self.expr(condition, local) for condition in gen.ifs):
                    yield from visit(i + 1)

        return visit(0)

    def expr(self, n, s):
        self.tick()
        if isinstance(n, ast.Constant):
            if type(n.value) in (str, int, float, bool, type(None)) or n.value is Ellipsis:
                return n.value
            raise LanguageError("unsupported constant")
        if isinstance(n, ast.Name):
            return s.lookup(n.id)
        if isinstance(n, (ast.Tuple, ast.List, ast.Set)):
            values = self.expanded(n.elts, s)
            return tuple(values) if isinstance(n, ast.Tuple) else set(values) if isinstance(n, ast.Set) else values
        if isinstance(n, ast.Dict):
            result = {}
            for key, val in zip(n.keys, n.values):
                if key is None:
                    result.update(self.expr(val, s))
                else:
                    name = self.expr(key, s)
                    result[name] = self.expr(val, s)
            return result
        if isinstance(n, ast.Attribute):
            return attribute(self.expr(n.value, s), n.attr)
        if isinstance(n, ast.Subscript):
            obj, idx = self.expr(n.value, s), self.index(n.slice, s)
            if isinstance(obj, Op) and obj.group == "grid":
                return (np.mgrid if obj.name == "mgrid" else np.ogrid)[idx]
            if type(obj) not in (list, tuple, dict, str, range, np.ndarray) and not isinstance(obj, np.generic):
                raise LanguageError("this value does not support indexing")
            return obj[idx]
        if isinstance(n, ast.Slice):
            return self.index(n, s)
        if isinstance(n, ast.BinOp):
            return operator_result(BINOPS[type(n.op)](self.expr(n.left, s), self.expr(n.right, s)))
        if isinstance(n, ast.UnaryOp):
            return operator_result(UNARY[type(n.op)](self.expr(n.operand, s)))
        if isinstance(n, ast.BoolOp):
            for i, part in enumerate(n.values):
                result = self.expr(part, s)
                if i == len(n.values) - 1 or (bool(result) == isinstance(n.op, ast.Or)):
                    return result
        if isinstance(n, ast.Compare):
            left = self.expr(n.left, s)
            for i, (op, part) in enumerate(zip(n.ops, n.comparators)):
                right = self.expr(part, s)
                result = COMPARE[type(op)](left, right)
                if i + 1 < len(n.ops) and not result:
                    return result
                left = right
            return result
        if isinstance(n, ast.IfExp):
            return self.expr(n.body if self.expr(n.test, s) else n.orelse, s)
        if isinstance(n, ast.Lambda):
            return Function(n, s, self.expr)
        if isinstance(n, ast.Call):
            fn, args = self.expr(n.func, s), self.expanded(n.args, s)
            kwargs = {}
            for keyword in n.keywords:
                if keyword.arg is None:
                    kwargs.update(self.expr(keyword.value, s))
                else:
                    kwargs[keyword.arg] = self.expr(keyword.value, s)
            return self.call(fn, args, kwargs)
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            items = self.comprehension(n, s)
            if isinstance(n, ast.GeneratorExp):
                return items
            return (dict if isinstance(n, ast.DictComp) else set if isinstance(n, ast.SetComp) else list)(items)
        if isinstance(n, ast.JoinedStr):
            return "".join(self.expr(value, s) for value in n.values)
        if isinstance(n, ast.FormattedValue):
            value = self.expr(n.value, s)
            if n.conversion != -1:
                value = {97: ascii, 114: repr, 115: str}[n.conversion](value)
            return format(value, self.expr(n.format_spec, s) if n.format_spec else "")
        raise LanguageError("unsupported expression " + type(n).__name__)

    def block(self, nodes, s):
        for n in nodes:
            self.tick()
            if isinstance(n, ast.FunctionDef):
                if n.decorator_list:
                    raise LanguageError("function decorators are unavailable")
                s.mapping(n.name)[n.name] = Function(n, s, self.expr)
            elif isinstance(n, ast.Return):
                raise Return(self.expr(n.value, s) if n.value else None)
            elif isinstance(n, ast.Assign):
                value = self.expr(n.value, s)
                for target in n.targets:
                    self.assign(target, value, s)
            elif isinstance(n, ast.AnnAssign):
                if n.value is not None:
                    self.assign(n.target, self.expr(n.value, s), s)
            elif isinstance(n, ast.AugAssign):
                obj, key = self.location(n.target, s)
                obj[key] = operator_result(INPLACE[type(n.op)](obj[key], self.expr(n.value, s)))
            elif isinstance(n, ast.Expr):
                self.expr(n.value, s)
            elif isinstance(n, ast.If):
                self.block(n.body if self.expr(n.test, s) else n.orelse, s)
            elif isinstance(n, (ast.For, ast.While)):
                sequence = iter(self.expr(n.iter, s)) if isinstance(n, ast.For) else None
                interrupted = False
                while True:
                    self.tick()
                    if sequence is None:
                        if not self.expr(n.test, s):
                            break
                    else:
                        try:
                            value = next(sequence)
                        except StopIteration:
                            break
                        self.assign(n.target, value, s)
                    try:
                        self.block(n.body, s)
                    except Continue:
                        continue
                    except Break:
                        interrupted = True
                        break
                if not interrupted:
                    self.block(n.orelse, s)
            elif isinstance(n, ast.Break):
                raise Break()
            elif isinstance(n, ast.Continue):
                raise Continue()
            elif isinstance(n, ast.Global):
                s.global_names.update(n.names)
            elif isinstance(n, ast.Pass):
                pass
            elif isinstance(n, ast.Assert):
                if not self.expr(n.test, s):
                    raise LanguageError(str(self.expr(n.msg, s)) if n.msg else "assertion failed")
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                modules = {"numpy": MODULE_NP, "math": MODULE_MATH}
                for entry in n.names:
                    if isinstance(n, ast.Import):
                        if entry.name not in modules:
                            raise LanguageError("allowed imports are numpy and math")
                        value = modules[entry.name]
                    else:
                        if n.level or n.module not in modules:
                            raise LanguageError("allowed imports are numpy and math")
                        value = attribute(modules[n.module], entry.name)
                    s.mapping(entry.asname or entry.name)[entry.asname or entry.name] = value
            else:
                raise LanguageError("unsupported statement " + type(n).__name__)


def send(message):
    data = json.dumps(message, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    if len(data) > 8192:
        raise LanguageError("program reply exceeds the output limit")
    sys.stdout.buffer.write(struct.pack("!I", len(data)) + data)
    sys.stdout.buffer.flush()


def read_exact(n):
    data = sys.stdin.buffer.read(n)
    if len(data) != n:
        raise EOFError()
    return data


def read_frame():
    size, = struct.unpack("!I", read_exact(4))
    if not 0 < size <= 96 * 1024:
        raise LanguageError("input packet exceeds the size limit")
    return read_exact(size)


def wire_command(raw):
    if type(raw) is not dict or not set(raw) <= {"target", "delta", "rot", "grip", "intent", "done"}:
        raise LanguageError("act must return a dict of documented command fields")
    result = {}
    for key, value in raw.items():
        if key in ("target", "delta", "rot"):
            if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3:
                raise LanguageError(key + " must contain three finite numbers")
            value = [x.item() if isinstance(x, np.generic) else x for x in value]
            if not all(type(x) in (int, float) and math.isfinite(x) for x in value):
                raise LanguageError(key + " must contain three finite numbers")
        elif isinstance(value, np.generic):
            value = value.item()
        if key == "intent" and (type(value) is not str or len(value) > 512):
            raise LanguageError("intent must be a string of at most 512 characters")
        if key == "done" and type(value) is not bool:
            raise LanguageError("done must be a boolean")
        if key == "grip" and (type(value) not in (int, float) or not -1 <= value <= 1):
            raise LanguageError("grip must be between -1 and 1")
        result[key] = value
    return result


def limits():
    for what, bound in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0),
                        (resource.RLIMIT_CPU, 120), (resource.RLIMIT_AS, 768 * 1024 * 1024),
                        (resource.RLIMIT_NPROC, 0), (resource.RLIMIT_NOFILE, 0)):
        _, hard = resource.getrlimit(what)
        bound = bound if hard == resource.RLIM_INFINITY else min(bound, hard)
        resource.setrlimit(what, (bound, bound))


def main():
    try:
        limits()
        send({"ready": True})
    except Exception as exc:
        send({"error": "resource setup failed: " + type(exc).__name__})
        return
    try:
        interpreter = Interpreter(read_frame().decode("utf-8"))
        send({"result": True})
    except Exception as exc:
        send({"error": type(exc).__name__ + ": " + str(exc)[:512]})
        return
    while True:
        try:
            state = json.loads(read_frame())
            images = [np.frombuffer(bytearray(read_exact(256 * 256 * 3)), dtype=np.uint8).reshape(256, 256, 3)
                      for _ in range(2)]
        except EOFError:
            return
        try:
            interpreter.remaining = 2000000
            raw = interpreter.call(interpreter.act, [state] + images, {})
            send({"result": wire_command(raw)})
        except Exception as exc:
            send({"error": type(exc).__name__ + ": " + str(exc)[:512]})


if __name__ == "__main__":
    main()
