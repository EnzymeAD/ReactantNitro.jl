# BatchResize.jl
#
# Rewrite a StableHLO module compiled for one batch size so it computes the same per-sample
# function at another, without retracing. Two methods:
#
# - `:static` finds where every value carries the batch by provenance (dataflow from the declared
#   batch axes of the arguments), then rewrites the types and the few attributes that spell a
#   shape. The result is the program a trace at the new size would have produced.
# - `:vmap` (source batch 1 only) wraps the program in `enzyme.batch` and lets Enzyme-JAX's batching
#   pass add a batch dimension to every op. A size-1 batch axis carries no provenance once the
#   optimizer has squeezed and moved unit dimensions, so this is the fallback for batch-1 sources.
#
# Batch positions are solved as a constraint problem: each batched value has a domain of candidate
# `BatchAxis` values, each op relates its operands' and results' domains, and arc consistency plus a
# small search picks one candidate per value. At a source batch above 1 the forward pass alone
# decides every position; the search only matters for batch-1 sources, where unit dimensions are
# interchangeable.

module BatchResize

import Reactant

export resize_batch, BatchAxis, BatchResizeResult, BatchResizeError

const _IR = Reactant.MLIR.IR
const _API = Reactant.MLIR.API

"""
    BatchAxis(dim, inner = 1, outer = 1)

Where a tensor carries the batch: its MLIR dimension `dim` (0-based) has size `outer * B * inner`,
and the batch index runs with stride `inner` inside it. `inner == outer == 1` is a plain batch
dimension; otherwise the batch was merged with neighbouring features by a reshape.

MLIR dimension `d` of an `N`-dimensional argument or result is Julia axis `N - d`, because top-level
signatures carry reversed (row-major) shapes, so ReactantNitro's batch-last convention is MLIR
dimension 0.
"""
struct BatchAxis
    dim::Int
    inner::Int
    outer::Int
end
BatchAxis(dim::Integer) = BatchAxis(Int(dim), 1, 1)
Base.show(io::IO, a::BatchAxis) =
    a.inner == a.outer == 1 ? print(io, "BatchAxis(", a.dim, ")") :
    print(io, "BatchAxis(", a.dim, ", inner = ", a.inner, ", outer = ", a.outer, ")")
_pure(a::BatchAxis) = a.inner == 1 && a.outer == 1

"""
    BatchResizeError(msg, op = "")

Raised when a module cannot be resized: the program mixes samples across the batch, slices or
loops over it, or contains an op whose shape rule is unknown. `op` is the offending op's text.
"""
struct BatchResizeError <: Exception
    msg::String
    op::String
end
BatchResizeError(msg) = BatchResizeError(msg, "")
function Base.showerror(io::IO, e::BatchResizeError)
    print(io, "BatchResizeError: ", e.msg)
    return isempty(e.op) || print(io, "\n  at: ", e.op)
end

"""
    BatchResizeResult

What [`resize_batch`](@ref) returns.

- `code`: the resized module, MLIR text
- `method`: `:static` or `:vmap`
- `from`, `to`: the source and target batch sizes
- `inputs`, `outputs`: per argument and per result, the [`BatchAxis`](@ref) of the batch in the
  resized module, or `nothing` where the value does not carry it
- `expanded`: how many batch-independent values were broadcast to the new size
- `notes`: anything the caller should know, such as why `:auto` fell back to `:vmap`
"""
struct BatchResizeResult
    code::String
    method::Symbol
    from::Int
    to::Int
    inputs::Vector{Union{Nothing, BatchAxis}}
    outputs::Vector{Union{Nothing, BatchAxis}}
    expanded::Int
    notes::Vector{String}
end

function Base.show(io::IO, ::MIME"text/plain", r::BatchResizeResult)
    println(io, "BatchResizeResult: batch ", r.from, " -> ", r.to, " (", r.method, ", ", sizeof(r.code), " bytes)")
    for (k, a) in enumerate(r.outputs)
        println(io, "  output ", k, ": ", a === nothing ? "no batch" : a)
    end
    r.expanded > 0 && println(io, "  ", r.expanded, " batch-independent values broadcast to the new size")
    for n in r.notes
        println(io, "  note: ", n)
    end
    return
end

"""
    resize_batch(code, new_batch; batch_args = [1], batch_dim = 0, output_batch_dim = 0,
                 method = :auto, optimize = nothing, func = "main") -> BatchResizeResult

Rewrite the StableHLO module `code` (MLIR text, or the bytes of a StableHLO portable artifact) so
it computes the same per-sample function at batch size `new_batch`, without retracing.

- `batch_args`: the 1-based indices of the arguments that carry the batch, or a `Dict` from index to
  MLIR dimension. Every other argument (weights, state, `Device` values) is batch-independent
- `batch_dim`: the MLIR dimension of the batch in the listed arguments. `0` is ReactantNitro's
  batch-last Julia axis, since top-level signatures carry reversed shapes
- `output_batch_dim`: where each batched result must carry the batch, `0` by default; `nothing`
  accepts wherever provenance puts it. Only a batch-1 source has a choice to make
- `method`: `:static` (provenance rewrite), `:vmap` (batch-1 sources only, through `enzyme.batch`)
  or `:auto`, which tries `:static` and falls back to `:vmap` for a batch-1 source
- `optimize`: run Reactant's StableHLO optimization passes on the result. Defaults to `true` for
  `:vmap`, which needs them to fold the broadcast weights, and `false` for `:static`

A program that mixes samples (a reduction, sort, cumulative op or contraction over the batch, a
gather across it), slices the batch (per-sample unrolled loops), loops while a condition depends
on per-sample data, or contains a `custom_call` or an op this pass has no rule for, is refused with
a [`BatchResizeError`](@ref); nothing is guessed. A batch-1 source cannot be checked for mixing,
since one sample cannot be mixed with another: the result computes the source program once per
sample, which is the definition of a resize.

```julia
r = resize_batch(read("model.b1.mlir"), 8)         # portable artifact, batch 1 -> 8
y = Reactant.@jit Reactant.Ops.hlo_call(r.code, x, ws...)
```
"""
function resize_batch(
        code, new_batch::Integer;
        batch_args = [1], batch_dim::Integer = 0, output_batch_dim::Union{Integer, Nothing} = 0,
        method::Symbol = :auto, optimize::Union{Bool, Nothing} = nothing, func::AbstractString = "main"
    )
    new_batch >= 1 || throw(ArgumentError("new_batch must be at least 1, got $new_batch"))
    method in (:auto, :static, :vmap) || throw(ArgumentError("method must be :auto, :static or :vmap, got $(repr(method))"))
    bargs = batch_args isa AbstractDict ? Dict{Int, Int}(Int(k) => Int(v) for (k, v) in batch_args) :
        Dict{Int, Int}(Int(k) => Int(batch_dim) for k in batch_args)
    isempty(bargs) && throw(ArgumentError("batch_args is empty: at least one argument must carry the batch"))
    odim = output_batch_dim === nothing ? nothing : Int(output_batch_dim)
    text = _module_text(code)
    notes = String[]
    if method in (:auto, :static)
        try
            return _resize_static(text, Int(new_batch), bargs, odim, something(optimize, false), String(func), notes)
        catch err
            (method === :auto && err isa BatchResizeError) || rethrow()
            B = _source_batch(text, bargs, String(func))
            B == 1 || rethrow()
            push!(notes, "static rewrite refused, used :vmap: " * err.msg)
        end
    end
    return _resize_vmap(text, Int(new_batch), bargs, odim, something(optimize, true), String(func), notes)
end

# ── Parsing and printing ───────────────────────────────────────────────────────────────

_is_bytecode(b::AbstractVector{UInt8}) = length(b) >= 4 && b[1:4] == UInt8['M', 'L', 0xef, 'R']

function _module_text(code)
    bytes = code isa AbstractString ? Vector{UInt8}(codeunits(code)) : Vector{UInt8}(code)
    _is_bytecode(bytes) || return String(copy(bytes))
    ctx = Reactant.ReactantContext()
    return _IR.@with_context ctx begin
        m = _API.stablehloDeserializePortableArtifactNoError(String(bytes), ctx)
        m.ptr == C_NULL && throw(ArgumentError("could not deserialize the StableHLO portable artifact"))
        string(_IR.Operation(_IR.Module(m)))
    end
end

_with_module(f, text) = _IR.@with_context Reactant.ReactantContext() begin
    mod = parse(_IR.Module, text)
    f(mod)
end

function _find_func(mod, func)
    for op in _IR.body(mod)
        _IR.name(op) == "func.func" || continue
        sym = _IR.getattr(op, "sym_name")
        sym !== nothing && string(sym) == "\"$func\"" && return op
    end
    throw(ArgumentError("module has no func.func @$func"))
end

_shape(v) = collect(Int, size(_IR.type(v)))
_vkey(v) = UInt(v.ref.ptr)
_optext(op) = (s = sprint(show, op); s = replace(s, r"loc\([^)]*\)" => ""); first(strip(split(s, '\n')[1]), 300))

function _source_batch(text, bargs, func)
    return _with_module(text) do mod
        blk = first(_IR.region(_find_func(mod, func), 1))
        sizes = unique(_shape(_IR.argument(blk, k))[d + 1] for (k, d) in bargs)
        length(sizes) == 1 || throw(ArgumentError("the batched arguments disagree on the batch size: $sizes"))
        only(sizes)
    end
end

# Integer lists from attribute text: `array<i64: 1, 2>`, `dense<[[0, 0], [2, 0]]> : tensor<3x2xi64>`, `3 : i64`.
function _ints(attr)
    attr === nothing && return nothing
    s = string(attr)
    s = replace(s, r":\s*tensor<[^>]*>" => "", r":\s*i\d+$" => "", "array<i64" => "")
    return [parse(Int, m.match) for m in eachmatch(r"-?\d+", s)]
end
_intattr(op, name) = _ints(_IR.getattr(op, name))
function _field(s::AbstractString, key)
    m = match(Regex(key * raw" = \[([^\]]*)\]"), s)
    m === nothing && return Int[]
    return [parse(Int, x) for x in split(m.captures[1], ',') if !isempty(strip(x))]
end
_i64array(xs) = parse(_IR.Attribute, isempty(xs) ? "array<i64>" : "array<i64: " * join(xs, ", ") * ">")

# ── The static method ──────────────────────────────────────────────────────────────────

const _ELEMENTWISE = Set(
    [
        "abs", "add", "and", "atan2", "bitcast_convert", "cbrt", "ceil", "clamp", "compare", "complex",
        "convert", "cosine", "count_leading_zeros", "divide", "exponential", "exponential_minus_one",
        "floor", "imag", "is_finite", "log", "log_plus_one", "logistic", "maximum", "minimum", "multiply",
        "negate", "not", "or", "popcnt", "power", "real", "reduce_precision", "remainder", "round_nearest_afz",
        "round_nearest_even", "rsqrt", "select", "shift_left", "shift_right_arithmetic", "shift_right_logical",
        "sign", "sine", "sqrt", "subtract", "tan", "tanh", "xor",
    ] .|> s -> "stablehlo." * s
)

# Ops whose regions are scalar computations (reducers, comparators): never analyzed or rewritten.
const _SCALAR_REGION_OPS = Set(
    [
        "stablehlo.reduce", "stablehlo.reduce_window", "stablehlo.sort",
        "stablehlo.scatter", "stablehlo.select_and_scatter", "stablehlo.map", "stablehlo.all_reduce",
        "stablehlo.reduce_scatter",
    ]
)

# A constraint between values. `vals` are value keys; `maps` give, per value, a role id for each of
# its dimensions (or `nothing`). Batched values must agree on (role, inner, outer). `:reshape`
# relates two values by element strides; `:eq` forces equal candidates.
struct _Con
    kind::Symbol
    op::Any
    vals::Vector{UInt}
    maps::Vector{Vector{Union{Nothing, Int}}}
    operand_idx::Vector{Int}   # operand index of each value in its user op, 0 for results and block args
    users::Vector{Any}         # the op each value is an operand of (for expansions), or `nothing`
end
_Con(kind, op, vals, maps, idx) = _Con(kind, op, vals, maps, idx, Any[i > 0 ? op : nothing for i in idx])

mutable struct _Static
    B::Int
    vals::Dict{UInt, Any}                 # key -> IR.Value
    order::Vector{UInt}                   # program order of definition
    batched::Set{UInt}
    dom::Dict{UInt, Vector{BatchAxis}}
    cons::Vector{_Con}
    uses::Dict{UInt, Vector{Int}}         # value -> constraint indices
    ops::Vector{Any}                      # analyzed ops in program order
end

function _add_value!(S::_Static, v)
    k = _vkey(v)
    if !haskey(S.vals, k)
        S.vals[k] = v
        push!(S.order, k)
    end
    return k
end

function _add_con!(S::_Static, c::_Con)
    push!(S.cons, c)
    for k in c.vals
        push!(get!(S.uses, k, Int[]), length(S.cons))
    end
    return
end

_identity_map(n) = Union{Nothing, Int}[i for i in 0:(n - 1)]

function _refuse(op, msg)
    throw(BatchResizeError(msg, _optext(op)))
end

# Collect ops in program order, descending into control-flow regions (not scalar reducer bodies).
function _collect_ops!(S::_Static, blk)
    for i in 1:_IR.nargs(blk)
        _add_value!(S, _IR.argument(blk, i))
    end
    for op in blk
        push!(S.ops, op)
        for r in 1:_IR.nresults(op)
            _add_value!(S, _IR.result(op, r))
        end
        _IR.name(op) in _SCALAR_REGION_OPS && continue
        for r in 1:_IR.nregions(op), b in _IR.region(op, r)
            _collect_ops!(S, b)
        end
    end
    return
end

_operands(op) = [_IR.operand(op, i) for i in 1:_IR.noperands(op)]
_results(op) = [_IR.result(op, i) for i in 1:_IR.nresults(op)]
_isbatched(S, v) = _vkey(v) in S.batched

# Batched-ness by forward dependence, iterated for loop-carried values.
function _propagate_batched!(S::_Static)
    changed = true
    n = 0
    while changed
        changed = false
        n += 1
        n > 50 && error("batched-ness did not converge")
        for op in S.ops
            name = _IR.name(op)
            if name == "stablehlo.while"
                ins = _operands(op)
                cond, body = first(_IR.region(op, 1)), first(_IR.region(op, 2))
                yield = _operands(_IR.terminator(body))
                for i in eachindex(ins)
                    b = _isbatched(S, ins[i]) || _isbatched(S, yield[i])
                    for v in (_IR.argument(cond, i), _IR.argument(body, i), _IR.result(op, i))
                        if b && !(_vkey(v) in S.batched)
                            push!(S.batched, _vkey(v)); changed = true
                        end
                    end
                end
                # values computed inside the body can depend on batched block args: handled by the ops themselves
            elseif name in ("stablehlo.if", "stablehlo.case")
                for r in 1:_IR.nregions(op)
                    y = _operands(_IR.terminator(first(_IR.region(op, r))))
                    for i in eachindex(y)
                        if _isbatched(S, y[i]) && !(_vkey(_IR.result(op, i)) in S.batched)
                            push!(S.batched, _vkey(_IR.result(op, i))); changed = true
                        end
                    end
                end
            elseif name == "stablehlo.optimization_barrier"
                for (i, v) in enumerate(_operands(op))
                    if _isbatched(S, v) && !(_vkey(_IR.result(op, i)) in S.batched)
                        push!(S.batched, _vkey(_IR.result(op, i))); changed = true
                    end
                end
            else
                any(v -> _isbatched(S, v), _operands(op)) || continue
                for v in _results(op)
                    if !(_vkey(v) in S.batched)
                        push!(S.batched, _vkey(v)); changed = true
                    end
                end
            end
        end
    end
    return
end

# Build the constraint for one op that touches a batched value.
function _constrain!(S::_Static, op)
    name = _IR.name(op)
    ins = _operands(op)
    outs = _results(op)
    touches = any(v -> _isbatched(S, v), ins) || any(v -> _isbatched(S, v), outs)
    name == "stablehlo.custom_call" && _refuse(op, "custom_call has no shape rule; refused rather than guessed")
    touches || return
    rank(v) = length(_shape(v))
    dimcon(vs, maps, idx) = _add_con!(S, _Con(:dims, op, [_vkey(v) for v in vs], maps, idx))
    # elementwise-like: every non-scalar operand and the result share all dimensions
    if name in _ELEMENTWISE
        r = rank(outs[1])
        vs = Any[]; maps = Vector{Union{Nothing, Int}}[]; idx = Int[]
        for (i, v) in enumerate(ins)
            rank(v) == r || (rank(v) == 0 ? continue : _refuse(op, "operand rank differs from result"))
            push!(vs, v); push!(maps, _identity_map(r)); push!(idx, i)
        end
        push!(vs, outs[1]); push!(maps, _identity_map(r)); push!(idx, 0)
        return dimcon(vs, maps, idx)
    elseif name == "stablehlo.transpose"
        perm = _intattr(op, "permutation")
        m = Vector{Union{Nothing, Int}}(nothing, length(perm))
        for (i, p) in enumerate(perm)
            m[p + 1] = i - 1
        end
        return dimcon([ins[1], outs[1]], [m, _identity_map(length(perm))], [1, 0])
    elseif name == "stablehlo.broadcast_in_dim"
        dims = _intattr(op, "broadcast_dimensions")
        return _add_con!(S, _Con(:bcast, op, [_vkey(ins[1]), _vkey(outs[1])], Vector{Union{Nothing, Int}}[Union{Nothing, Int}[dims...]], [1, 0]))
    elseif name == "stablehlo.reshape"
        return _add_con!(S, _Con(:reshape, op, [_vkey(ins[1]), _vkey(outs[1])], Vector{Union{Nothing, Int}}[], [1, 0]))
    elseif name == "stablehlo.dot_general"
        s = string(_IR.getattr(op, "dot_dimension_numbers"))
        lb, rb = _field(s, "lhs_batching_dimensions"), _field(s, "rhs_batching_dimensions")
        lc, rc = _field(s, "lhs_contracting_dimensions"), _field(s, "rhs_contracting_dimensions")
        nl, nr = rank(ins[1]), rank(ins[2])
        lf = [d for d in 0:(nl - 1) if !(d in lb) && !(d in lc)]
        rf = [d for d in 0:(nr - 1) if !(d in rb) && !(d in rc)]
        ml = Vector{Union{Nothing, Int}}(nothing, nl); mr = Vector{Union{Nothing, Int}}(nothing, nr)
        for (i, d) in enumerate(lb)
            ml[d + 1] = i - 1
        end
        for (i, d) in enumerate(rb)
            mr[d + 1] = i - 1
        end
        for (j, d) in enumerate(lf)
            ml[d + 1] = length(lb) + j - 1
        end
        for (j, d) in enumerate(rf)
            mr[d + 1] = length(lb) + length(lf) + j - 1
        end
        return dimcon([ins[1], ins[2], outs[1]], [ml, mr, _identity_map(rank(outs[1]))], [1, 2, 0])
    elseif name == "stablehlo.convolution"
        something(_intattr(op, "batch_group_count"), [1])[1] == 1 ||
            _refuse(op, "convolution with batch_group_count > 1 groups the batch")
        s = string(_IR.getattr(op, "dimension_numbers"))
        m = match(r"conv<\[([^\]]*)\]x\[([^\]]*)\]->\[([^\]]*)\]>", s)
        m === nothing && _refuse(op, "cannot read convolution dimension numbers: $s")
        lhs = strip.(split(m.captures[1], ',')); out = strip.(split(m.captures[3], ','))
        mi = Vector{Union{Nothing, Int}}(nothing, length(lhs)); mi[findfirst(==("b"), lhs)] = 0
        mo = Vector{Union{Nothing, Int}}(nothing, length(out)); mo[findfirst(==("b"), out)] = 0
        mk = Vector{Union{Nothing, Int}}(nothing, rank(ins[2]))
        return dimcon([ins[1], ins[2], outs[1]], [mi, mk, mo], [1, 2, 0])
    elseif name == "stablehlo.reduce"
        n = length(ins) ÷ 2
        dims = _intattr(op, "dimensions")
        r = rank(ins[1])
        kept = [d for d in 0:(r - 1) if !(d in dims)]
        mi = Vector{Union{Nothing, Int}}(nothing, r)
        for (j, d) in enumerate(kept)
            mi[d + 1] = j - 1
        end
        vs = Any[]; maps = Vector{Union{Nothing, Int}}[]; idx = Int[]
        for i in 1:n
            push!(vs, ins[i]); push!(maps, mi); push!(idx, i)
            _isbatched(S, ins[n + i]) && _refuse(op, "reduce init value depends on the batch")
        end
        for o in outs
            push!(vs, o); push!(maps, _identity_map(length(kept))); push!(idx, 0)
        end
        return dimcon(vs, maps, idx)
    elseif name == "stablehlo.reduce_window"
        n = length(ins) ÷ 2
        r = rank(ins[1])
        wd = something(_intattr(op, "window_dimensions"), ones(Int, r))
        ws = something(_intattr(op, "window_strides"), ones(Int, r))
        bd = something(_intattr(op, "base_dilations"), ones(Int, r))
        wdl = something(_intattr(op, "window_dilations"), ones(Int, r))
        pd = something(_intattr(op, "padding"), zeros(Int, 2r))
        length(pd) == 1 && (pd = fill(pd[1], 2r))
        m = Union{Nothing, Int}[(wd[d] == 1 && ws[d] == 1 && bd[d] == 1 && wdl[d] == 1 && pd[2d - 1] == 0 && pd[2d] == 0) ? d - 1 : nothing for d in 1:r]
        vs = Any[ins[1:n]..., outs...]
        return dimcon(vs, [fill(m, n)..., fill(_identity_map(r), length(outs))...], [collect(1:n)..., zeros(Int, length(outs))...])
    elseif name == "stablehlo.slice"
        return _add_con!(S, _Con(:slice, op, [_vkey(ins[1]), _vkey(outs[1])], Vector{Union{Nothing, Int}}[], [1, 0]))
    elseif name == "stablehlo.dynamic_slice"
        ss = _intattr(op, "slice_sizes"); s = _shape(ins[1])
        for v in ins[2:end]
            _isbatched(S, v) && _refuse(op, "dynamic_slice start index depends on the batch")
        end
        m = Union{Nothing, Int}[ss[d] == s[d] ? d - 1 : nothing for d in eachindex(s)]
        return dimcon([ins[1], outs[1]], [m, _identity_map(length(s))], [1, 0])
    elseif name == "stablehlo.dynamic_update_slice"
        s, u = _shape(ins[1]), _shape(ins[2])
        for v in ins[3:end]
            _isbatched(S, v) && _refuse(op, "dynamic_update_slice start index depends on the batch")
        end
        m = Union{Nothing, Int}[u[d] == s[d] ? d - 1 : nothing for d in eachindex(s)]
        return dimcon([ins[1], ins[2], outs[1]], [_identity_map(length(s)), m, _identity_map(length(s))], [1, 2, 0])
    elseif name == "stablehlo.pad"
        lo, hi, it = _intattr(op, "edge_padding_low"), _intattr(op, "edge_padding_high"), _intattr(op, "interior_padding")
        _isbatched(S, ins[2]) && _refuse(op, "pad value depends on the batch")
        m = Union{Nothing, Int}[(lo[d] == 0 && hi[d] == 0 && it[d] == 0) ? d - 1 : nothing for d in eachindex(lo)]
        return dimcon([ins[1], outs[1]], [m, _identity_map(length(lo))], [1, 0])
    elseif name == "stablehlo.concatenate"
        c = only(_intattr(op, "dimension")); r = rank(outs[1])
        m = Union{Nothing, Int}[d == c ? nothing : d for d in 0:(r - 1)]
        return dimcon([ins..., outs[1]], [fill(m, length(ins))..., m], [collect(1:length(ins))..., 0])
    elseif name == "stablehlo.sort"
        c = only(_intattr(op, "dimension")); r = rank(outs[1])
        m = Union{Nothing, Int}[d == c ? nothing : d for d in 0:(r - 1)]
        return dimcon([ins..., outs...], fill(m, length(ins) + length(outs)), [collect(1:length(ins))..., zeros(Int, length(outs))...])
    elseif name == "stablehlo.reverse"
        dims = _intattr(op, "dimensions"); r = rank(outs[1])
        m = Union{Nothing, Int}[d in dims ? nothing : d for d in 0:(r - 1)]
        return dimcon([ins[1], outs[1]], [m, m], [1, 0])
    elseif name == "stablehlo.gather"
        return _constrain_gather!(S, op, ins, outs)
    elseif name == "stablehlo.optimization_barrier"
        for i in eachindex(ins)
            _add_con!(S, _Con(:eq, op, [_vkey(ins[i]), _vkey(outs[i])], Vector{Union{Nothing, Int}}[], [i, 0]))
        end
        return
    elseif name == "stablehlo.while"
        cond, body = first(_IR.region(op, 1)), first(_IR.region(op, 2))
        _isbatched(S, only(_operands(_IR.terminator(cond)))) &&
            _refuse(op, "the loop condition depends on per-sample data, so the trip count differs between samples")
        term = _IR.terminator(body)
        yield = _operands(term)
        for i in eachindex(ins)
            ks = [_vkey(ins[i]), _vkey(_IR.argument(cond, i)), _vkey(_IR.argument(body, i)), _vkey(yield[i]), _vkey(outs[i])]
            _add_con!(S, _Con(:eq, op, ks, Vector{Union{Nothing, Int}}[], [i, 0, 0, i, 0], Any[op, nothing, nothing, term, nothing]))
        end
        return
    elseif name in ("stablehlo.if", "stablehlo.case")
        _isbatched(S, ins[1]) && _refuse(op, "the branch taken depends on per-sample data")
        for r in 1:_IR.nregions(op)
            term = _IR.terminator(first(_IR.region(op, r)))
            y = _operands(term)
            for i in eachindex(outs)
                _add_con!(S, _Con(:eq, op, [_vkey(y[i]), _vkey(outs[i])], Vector{Union{Nothing, Int}}[], [i, 0], Any[term, nothing]))
            end
        end
        return
    elseif name in ("stablehlo.return", "func.return")
        return  # region terminators are covered by their parent's constraint
    elseif name == "stablehlo.iota" || name == "stablehlo.constant"
        return
    end
    return _refuse(op, "$name has no batch-resize rule and touches the batch; refused rather than guessed")
end

function _constrain_gather!(S, op, ins, outs)
    s = string(_IR.getattr(op, "dimension_numbers"))
    offset = _field(s, "offset_dims"); collapsed = _field(s, "collapsed_slice_dims")
    obatch = _field(s, "operand_batching_dims"); ibatch = _field(s, "start_indices_batching_dims")
    sim = _field(s, "start_index_map")
    ivd = (m = match(r"index_vector_dim = (\d+)", s); m === nothing ? -1 : parse(Int, m.captures[1]))
    ss = _intattr(op, "slice_sizes")
    so, si, sr = _shape(ins[1]), _shape(ins[2]), _shape(outs[1])
    # result dims: offset dims take operand dims (not collapsed, not batching) in order; the rest
    # take index dims (not index_vector_dim) in order
    opdims = [d for d in 0:(length(so) - 1) if !(d in collapsed) && !(d in obatch)]
    idims = [d for d in 0:(length(si) - 1) if d != ivd]
    rbatch = [d for d in 0:(length(sr) - 1) if !(d in offset)]
    mo = Vector{Union{Nothing, Int}}(nothing, length(so))
    mi = Vector{Union{Nothing, Int}}(nothing, length(si))
    for (j, d) in enumerate(opdims)
        (d in sim || ss[d + 1] != so[d + 1]) && continue   # indexed or partially sliced
        mo[d + 1] = offset[j]
    end
    for (j, d) in enumerate(idims)
        mi[d + 1] = rbatch[j]
    end
    for (k, d) in enumerate(obatch)
        mo[d + 1] = mi[ibatch[k] + 1]
    end
    return _add_con!(S, _Con(:dims, op, [_vkey(ins[1]), _vkey(ins[2]), _vkey(outs[1])], [mo, mi, _identity_map(length(sr))], [1, 2, 0]))
end

# Candidates on the destination of a reshape for a source candidate `a`.
function _reshape_map(a::BatchAxis, s::Vector{Int}, t::Vector{Int}, B::Int)
    st = a.inner * prod(s[(a.dim + 2):end]; init = 1)
    out = BatchAxis[]
    P = 1
    for e in reverse(0:(length(t) - 1))
        if st % P == 0 && (P * t[e + 1]) % (st * B) == 0
            push!(out, BatchAxis(e, st ÷ P, (P * t[e + 1]) ÷ (st * B)))
        end
        P *= t[e + 1]
    end
    # At batch 1 the batch has no stride to keep, so it may land anywhere in the result: on a unit
    # dimension or as a factor of any dimension. The rewrite routes it with a transpose
    # (`_fix_reshape!`); which placement is kept is the solver's choice.
    if B == 1
        for e in 0:(length(t) - 1), i in 1:t[e + 1]
            t[e + 1] % i == 0 || continue
            c = BatchAxis(e, i, t[e + 1] ÷ i)
            c in out || push!(out, c)
        end
    end
    return out
end

# Stride-consistent: the batch has the same element stride on both sides, so the reshape stays a
# reshape at any batch size.
function _rm_strict(a, b, s, t)
    st = a.inner * prod(s[(a.dim + 2):end]; init = 1)
    P = prod(t[(b.dim + 2):end]; init = 1)
    return st == b.inner * P
end

_perm_front(n, d) = vcat(d, [j for j in 0:(n - 1) if j != d])

# Move the batch of `x` (at `a`) to `b` in a value of shape `ts` with the same per-sample content:
# split the batch out, move it to the front, reshape the per-sample part, move it into place.
# The new ops go before `ref`.
function _relayout(ref, x, a::BatchAxis, ts, b::BatchAxis, B2)
    elt = _IR.eltype(_IR.type(x))
    split(sh, c) = vcat(sh[1:c.dim], [c.outer, B2, c.inner], sh[(c.dim + 2):end])
    ss = split(_shape(x), a)
    cur = _insert_before!(ref, _create("stablehlo.reshape", [x], _ttype(ss, elt), Pair{String, Any}[]))
    p = _perm_front(length(ss), a.dim + 1)
    cur = _insert_before!(ref, _create("stablehlo.transpose", [cur], _ttype(ss[p .+ 1], elt), Pair{String, Any}["permutation" => _i64array(p)]))
    tsplit = split(ts, b)
    rest = [tsplit[i] for i in eachindex(tsplit) if i != b.dim + 2]
    cur = _insert_before!(ref, _create("stablehlo.reshape", [cur], _ttype(vcat(B2, rest), elt), Pair{String, Any}[]))
    q = invperm(_perm_front(length(tsplit), b.dim + 1) .+ 1) .- 1
    cur = _insert_before!(ref, _create("stablehlo.transpose", [cur], _ttype(tsplit, elt), Pair{String, Any}["permutation" => _i64array(q)]))
    return _insert_before!(ref, _create("stablehlo.reshape", [cur], _ttype(ts, elt), Pair{String, Any}[]))
end

# Replace a reshape whose batch moves between incompatible strides (possible only at source batch 1).
function _fix_reshape!(op, a::BatchAxis, b::BatchAxis, B2)
    res = _IR.result(op, 1)
    cur = _relayout(op, _IR.operand(op, 1), a, _shape(res), b, B2)
    _API.mlirValueReplaceAllUsesOfWith(res, cur)
    _API.mlirOperationRemoveFromParent(op)
    _API.mlirOperationDestroy(op)
    return cur
end

# Candidates on the result of a broadcast_in_dim for an operand candidate `a`. At source batch 1 a
# size-1 batch broadcast into a larger axis shares that axis with the copies, as a factor.
function _bcast_map(a::BatchAxis, dims, s, t, B)
    e = dims[a.dim + 1]
    if s[a.dim + 1] == t[e + 1]
        out = [BatchAxis(e, a.inner, a.outer)]
        # at batch 1 a batch merged into an axis as a factor may also move out to a unit dimension
        if B == 1 && !_pure(a)
            for r in 0:(length(t) - 1)
                r != e && t[r + 1] == 1 && push!(out, BatchAxis(r))
            end
        end
        return out
    end
    (B == 1 && _pure(a)) || return BatchAxis[]
    N = t[e + 1]
    out = [BatchAxis(e, N ÷ o, o) for o in 1:N if N % o == 0]
    # a size-1 batch may also move to any other unit dimension of the result (the dims are swapped)
    for r in 0:(length(t) - 1)
        r != e && t[r + 1] == 1 && push!(out, BatchAxis(r))
    end
    return out
end

# Rebuild a broadcast whose size-1 batch was broadcast into a larger axis: broadcast into the axis
# split as (outer, B, inner) with the batch on the middle factor, then merge.
function _fix_bcast!(op, a::BatchAxis, b::BatchAxis, B2)
    x = _IR.operand(op, 1); res = _IR.result(op, 1)
    elt = _IR.eltype(_IR.type(x))
    dims = _intattr(op, "broadcast_dimensions")
    ts = _shape(res)
    e = dims[a.dim + 1]
    !_pure(a) && b.dim != e && return _unfactor_bcast!(op, a, b, B2)
    if b.dim != e
        # retarget: the batch moves to unit dimension b.dim; whatever mapped there takes e
        k = findfirst(==(b.dim), dims)
        k === nothing || (dims[k] = e)
        dims[a.dim + 1] = b.dim
        _IR.setattr!(op, "broadcast_dimensions", _i64array(dims))
        return res
    end
    tsplit = vcat(ts[1:b.dim], [b.outer, B2, b.inner], ts[(b.dim + 2):end])
    nd = [k == a.dim + 1 ? b.dim + 1 : (dk < b.dim ? dk : (dk == b.dim ? b.dim : dk + 2)) for (k, dk) in enumerate(dims)]
    # an operand dim other than the batch that mapped onto the same axis was size 1: point it at the outer factor
    cur = _insert_before!(op, _create("stablehlo.broadcast_in_dim", [x], _ttype(tsplit, elt), Pair{String, Any}["broadcast_dimensions" => _i64array(nd)]))
    cur = _insert_before!(op, _create("stablehlo.reshape", [cur], _ttype(ts, elt), Pair{String, Any}[]))
    _API.mlirValueReplaceAllUsesOfWith(res, cur)
    _API.mlirOperationRemoveFromParent(op)
    _API.mlirOperationDestroy(op)
    return cur
end

# A batch merged into an operand axis as a factor moves out to the result's unit dimension `b.dim`:
# split the factor out, move it last, merge the per-sample remainder, then broadcast with the batch
# mapped to `b.dim`. An operand unit dimension that mapped to `b.dim` is dropped by the merge.
function _unfactor_bcast!(op, a::BatchAxis, b::BatchAxis, B2)
    x = _IR.operand(op, 1); res = _IR.result(op, 1)
    elt = _IR.eltype(_IR.type(x))
    dims = _intattr(op, "broadcast_dimensions")
    xs = _shape(x); ts = _shape(res)
    ss = vcat(xs[1:a.dim], [a.outer, B2, a.inner], xs[(a.dim + 2):end])
    p = vcat([j for j in 0:(length(ss) - 1) if j != a.dim + 1], a.dim + 1)
    cur = _insert_before!(op, _create("stablehlo.reshape", [x], _ttype(ss, elt), Pair{String, Any}[]))
    cur = _insert_before!(op, _create("stablehlo.transpose", [cur], _ttype(ss[p .+ 1], elt), Pair{String, Any}["permutation" => _i64array(p)]))
    keep = [k for k in 0:(length(xs) - 1) if dims[k + 1] != b.dim || k == a.dim]
    ns = [k == a.dim ? a.outer * a.inner : xs[k + 1] for k in keep]
    nd = [dims[k + 1] for k in keep]
    cur = _insert_before!(op, _create("stablehlo.reshape", [cur], _ttype(vcat(ns, B2), elt), Pair{String, Any}[]))
    cur = _insert_before!(op, _create("stablehlo.broadcast_in_dim", [cur], _IR.type(res), Pair{String, Any}["broadcast_dimensions" => _i64array(vcat(nd, b.dim))]))
    _API.mlirValueReplaceAllUsesOfWith(res, cur)
    _API.mlirOperationRemoveFromParent(op)
    _API.mlirOperationDestroy(op)
    return cur
end

# Candidates on the result of a slice. A full slice keeps the batch. At source batch 1, a batch
# merged into a sliced axis as its outer or inner factor leaves the per-sample index as the other
# factor, so the slice is per sample.
function _slice_map(op, a::BatchAxis, s, B)
    st, li, sd = _intattr(op, "start_indices"), _intattr(op, "limit_indices"), _intattr(op, "strides")
    d = a.dim + 1
    (st[d] == 0 && li[d] == s[d] && sd[d] == 1) && return [a]
    B == 1 || return BatchAxis[]
    n = cld(li[d] - st[d], sd[d])
    a.outer == 1 && a.inner > 1 && return [BatchAxis(a.dim, n, 1)]
    a.inner == 1 && a.outer > 1 && return [BatchAxis(a.dim, 1, n)]
    return BatchAxis[]
end

function _fix_slice!(op, a::BatchAxis, B2)
    x = _IR.operand(op, 1); res = _IR.result(op, 1)
    elt = _IR.eltype(_IR.type(x))
    st, li, sd = _intattr(op, "start_indices"), _intattr(op, "limit_indices"), _intattr(op, "strides")
    xs, ts = _shape(x), _shape(res)
    d = a.dim + 1
    split = vcat(xs[1:a.dim], [a.outer, B2, a.inner], xs[(d + 1):end])
    f = a.outer == 1 ? d + 2 : d          # the per-sample factor's position in `split`
    ins_(v, x0, y0) = vcat(v[1:a.dim], x0, v[(d + 1):end])
    nst = ins_(st, [0, 0, 0], 0); nli = ins_(li, [a.outer, B2, a.inner], 0); nsd = ins_(sd, [1, 1, 1], 0)
    nst[f] = st[d]; nli[f] = li[d]; nsd[f] = sd[d]
    out = [cld(nli[k] - nst[k], nsd[k]) for k in eachindex(split)]
    cur = _insert_before!(op, _create("stablehlo.reshape", [x], _ttype(split, elt), Pair{String, Any}[]))
    cur = _insert_before!(
        op, _create(
            "stablehlo.slice", [cur], _ttype(out, elt), Pair{String, Any}[
                "start_indices" => _i64array(nst), "limit_indices" => _i64array(nli), "strides" => _i64array(nsd),
            ]
        )
    )
    cur = _insert_before!(op, _create("stablehlo.reshape", [cur], _ttype(ts, elt), Pair{String, Any}[]))
    _API.mlirValueReplaceAllUsesOfWith(res, cur)
    _API.mlirOperationRemoveFromParent(op)
    _API.mlirOperationDestroy(op)
    return cur
end

_role(m, a::BatchAxis) = (r = m[a.dim + 1]; r === nothing ? nothing : (r, a.inner, a.outer))

# One arc-consistency step on constraint `c`. Returns the keys whose domain changed, or throws.
function _revise!(S::_Static, c::_Con)
    changed = UInt[]
    setdom!(k, d) = (
        old = get(S.dom, k, nothing); if old === nothing || Set(old) != Set(d)
            S.dom[k] = d; push!(changed, k)
        end
    )
    bk = [k for k in c.vals if k in S.batched]
    isempty(bk) && return changed
    if c.kind === :eq
        known = [S.dom[k] for k in bk if haskey(S.dom, k)]
        isempty(known) && return changed
        inter = reduce(intersect, known)
        isempty(inter) && _refuse(c.op, "loop-carried or branch values disagree on where the batch is")
        for k in bk
            setdom!(k, inter)
        end
    elseif c.kind in (:reshape, :bcast, :slice)
        a, b = c.vals
        sa, sb = _shape(S.vals[a]), _shape(S.vals[b])
        (a in S.batched && b in S.batched) || _refuse(c.op, "batched result from a batch-independent operand")
        haskey(S.dom, a) || haskey(S.dom, b) || return changed
        fmap = c.kind === :reshape ? (x -> _reshape_map(x, sa, sb, S.B)) :
            c.kind === :bcast ? (x -> _bcast_map(x, c.maps[1], sa, sb, S.B)) : (x -> _slice_map(c.op, x, sa, S.B))
        why = c.kind === :reshape ? "reshape splits the batch across dimensions or merges it with incompatible strides" :
            c.kind === :bcast ? "broadcasts the batch axis into a larger axis" : _mix_reason(c.op)
        if haskey(S.dom, a)
            fwd = unique(reduce(vcat, [fmap(x) for x in S.dom[a]]; init = BatchAxis[]))
            nb = haskey(S.dom, b) ? intersect(S.dom[b], fwd) : fwd
            isempty(nb) && _refuse(c.op, why)
            setdom!(b, nb)
        end
        haskey(S.dom, a) || return changed
        na = [x for x in S.dom[a] if !isempty(intersect(fmap(x), S.dom[b]))]
        isempty(na) && _refuse(c.op, why)
        setdom!(a, na)
    else
        known = [(i, k) for (i, k) in enumerate(c.vals) if k in S.batched && haskey(S.dom, k)]
        isempty(known) && return changed
        joint = nothing
        for (i, k) in known
            rs = Set(r for r in (_role(c.maps[i], x) for x in S.dom[k]) if r !== nothing)
            joint = joint === nothing ? rs : intersect(joint, rs)
        end
        isempty(joint) && _refuse(c.op, _mix_reason(c.op))
        for (i, k) in enumerate(c.vals)
            k in S.batched || continue
            m = c.maps[i]
            nd = if haskey(S.dom, k)
                [x for x in S.dom[k] if _role(m, x) in joint]
            else
                [BatchAxis(d - 1, r[2], r[3]) for r in joint for d in eachindex(m) if m[d] == r[1]]
            end
            isempty(nd) && _refuse(c.op, _mix_reason(c.op))
            setdom!(k, nd)
        end
    end
    return changed
end

function _mix_reason(op)
    name = _IR.name(op)
    name == "stablehlo.reduce" && return "reduces over the batch axis, which mixes samples"
    name == "stablehlo.dot_general" && return "contracts over the batch axis or pairs it with an unrelated axis, which mixes samples"
    name == "stablehlo.sort" && return "sorts along the batch axis, which mixes samples"
    name == "stablehlo.reduce_window" && return "has a window, stride or padding along the batch axis (a cumulative or pooling op across samples)"
    name == "stablehlo.slice" && return "slices part of the batch axis (per-sample slicing, as from a loop unrolled over samples); the copies cannot be made for a new size"
    name == "stablehlo.concatenate" && return "concatenates along the batch axis (per-sample pieces, as from a loop unrolled over samples)"
    name == "stablehlo.convolution" && return "has the batch outside the convolution's batch dimension (in features, space or the kernel)"
    name == "stablehlo.gather" && return "gathers across the batch axis, or indexes per-sample data without pairing it to per-sample indices"
    name == "stablehlo.broadcast_in_dim" && return "broadcasts the batch axis into a larger axis"
    name == "stablehlo.pad" && return "pads the batch axis"
    name == "stablehlo.reverse" && return "reverses the batch axis"
    name in ("stablehlo.dynamic_slice", "stablehlo.dynamic_update_slice") && return "slices or updates part of the batch axis"
    return "its operands disagree on where the batch is"
end

function _solve!(S::_Static, queue = collect(1:length(S.cons)))
    inq = falses(length(S.cons)); inq[queue] .= true
    while !isempty(queue)
        ci = popfirst!(queue); inq[ci] = false
        for k in _revise!(S, S.cons[ci])
            for cj in get(S.uses, k, Int[])
                inq[cj] || (push!(queue, cj); inq[cj] = true)
            end
        end
    end
    return
end

_pref(a::BatchAxis) = (_pure(a) ? 0 : 1, a.inner * a.outer, a.dim)

# Arc consistency, then search over ambiguous values (only batch-1 sources have any). Values are
# fixed in program order to their preferred candidate; a contradiction backtracks.
struct _Exhausted <: Exception end

function _search!(S::_Static)
    _solve!(S)
    try
        _search_from!(S, 1, Ref(2000))
    catch err
        err isa _Exhausted || rethrow()
        throw(BatchResizeError("the batch position search did not settle within its budget"))
    end
    return S
end

function _search_from!(S::_Static, start, budget)
    for (pos, k) in enumerate(S.order)
        pos < start && continue
        k in S.batched || continue
        haskey(S.dom, k) || throw(BatchResizeError("a batched value was never reached by the analysis"))
        length(S.dom[k]) > 1 || continue
        last = nothing
        for cand in sort(S.dom[k]; by = _pref)
            budget[] -= 1
            budget[] < 0 && throw(_Exhausted())
            saved = Dict(kk => copy(vv) for (kk, vv) in S.dom)
            S.dom[k] = [cand]
            try
                _solve!(S, copy(get(S.uses, k, Int[])))
                return _search_from!(S, pos + 1, budget)
            catch err
                err isa BatchResizeError || rethrow()
                last = err
                S.dom = saved
            end
        end
        throw(last)
    end
    return S
end

function _newshape(S, k, B2)
    s = _shape(S.vals[k])
    a = only(S.dom[k])
    s[a.dim + 1] = a.outer * B2 * a.inner
    return s
end

_ttype(shape, elt) = _IR.TensorType(shape, elt)

function _create(name, operands, result_type, attrs::Vector{Pair{String, Any}})
    loc = _IR.Location()
    na = [_IR.NamedAttribute(k, v isa _IR.Attribute ? v : parse(_IR.Attribute, v)) for (k, v) in attrs]
    return _IR.create_operation_common(name, loc; results = [result_type], operands = collect(operands), attributes = na, result_inference = false)
end

function _insert_before!(ref, newop)
    _IR.insert_before!(_IR.block(ref), ref, newop)
    return _IR.result(newop, 1)
end

# Is `v` (batch-independent) provably constant across the batch on axis `a`? Needed when the
# source batch is above 1, so that broadcasting one slab to the new size is exact.
function _const_along(v, a::BatchAxis, B::Int, depth = 0)
    depth > 32 && return false
    _IR.is_block_arg(v) && return false
    op = _IR.op_owner(v)
    name = _IR.name(op)
    if name == "stablehlo.constant"
        attr = _IR.getattr(op, "value")
        _IR.issplat(attr) && return true
        return _const_attr_along(attr, _shape(v), a, B)
    elseif name == "stablehlo.iota"
        return only(_intattr(op, "iota_dimension")) != a.dim
    elseif name == "stablehlo.broadcast_in_dim"
        dims = _intattr(op, "broadcast_dimensions")
        k = findfirst(==(a.dim), dims)
        k === nothing && return true
        s = _shape(_IR.operand(op, 1))
        s[k] == 1 && return true
        return _const_along(_IR.operand(op, 1), BatchAxis(k - 1, a.inner, a.outer), B, depth + 1)
    elseif name == "stablehlo.transpose"
        perm = _intattr(op, "permutation")
        return _const_along(_IR.operand(op, 1), BatchAxis(perm[a.dim + 1], a.inner, a.outer), B, depth + 1)
    elseif name == "stablehlo.slice"
        # a slice that keeps the whole batch axis keeps its constancy
        x = _IR.operand(op, 1)
        d = a.dim + 1
        (
            _intattr(op, "start_indices")[d] == 0 && _intattr(op, "limit_indices")[d] == _shape(x)[d] &&
                _intattr(op, "strides")[d] == 1
        ) || return false
        return _const_along(x, a, B, depth + 1)
    elseif name == "stablehlo.reshape"
        # follow the batch back through a stride-preserving reshape
        x = _IR.operand(op, 1)
        sx, sv = _shape(x), _shape(v)
        for e in 0:(length(sx) - 1), i in 1:sx[e + 1]
            sx[e + 1] % (i * B) == 0 || continue
            c = BatchAxis(e, i, sx[e + 1] ÷ (i * B))
            (a in _reshape_map(c, sx, sv, B) && _rm_strict(c, a, sx, sv)) || continue
            return _const_along(x, c, B, depth + 1)
        end
        return false
    elseif name == "stablehlo.concatenate"
        only(_intattr(op, "dimension")) == a.dim && return false
        return all(w -> _const_along(w, a, B, depth + 1), _operands(op))
    elseif name in _ELEMENTWISE
        r = length(_shape(v))
        return all(w -> length(_shape(w)) == 0 || (length(_shape(w)) == r && _const_along(w, a, B, depth + 1)), _operands(op))
    end
    return false
end

function _raw(attr, n_el, T)
    p = _API.mlirDenseElementsAttrGetRawData(attr)
    return copy(unsafe_wrap(Array, Ptr{T}(p), n_el))
end

function _elt_bytes(attr)
    t = string(_IR.eltype(_IR.type(attr)))
    m = match(r"(\d+)$", t)
    (m === nothing || t == "i1") && throw(BatchResizeError("cannot read a non-splat constant of element type $t"))
    return parse(Int, m.captures[1]) ÷ 8
end

function _split_layout(shape, a::BatchAxis, B)
    pre = prod(shape[1:a.dim]; init = 1); post = prod(shape[(a.dim + 2):end]; init = 1)
    return (a.inner * post, B, a.outer * pre)   # column-major view of row-major bytes: fastest first
end

function _const_attr_along(attr, shape, a, B)
    nb = _elt_bytes(attr)
    raw = _raw(attr, prod(shape; init = 1) * nb, UInt8)
    lo, b, hi = _split_layout(shape, a, B)
    x = reshape(raw, nb * lo, b, hi)
    return all(i -> view(x, :, i, :) == view(x, :, 1, :), 2:b)
end

# A batch-independent value broadcast to the new batch size on axis `a`.
function _materialize(S, v, a::BatchAxis, B2, ref, cache)
    key = (_vkey(v), a)
    haskey(cache, key) && return cache[key]
    B = S.B
    s = _shape(v); elt = _IR.eltype(_IR.type(v))
    t = copy(s); t[a.dim + 1] = a.outer * B2 * a.inner
    newt = _ttype(t, elt)
    prod_op = _IR.is_op_res(v) ? _IR.op_owner(v) : nothing
    pname = prod_op === nothing ? "" : _IR.name(prod_op)
    # Build the copy right after `v` is defined, so the one cached copy dominates every use of `v`.
    blk = prod_op === nothing ? _IR.block_owner(v) : _IR.block(prod_op)
    last = Ref{Any}(prod_op)
    function put(newop)
        last[] === nothing ? _IR.insert_before!(blk, _IR.first_op(blk), newop) : _IR.insert_after!(blk, last[], newop)
        last[] = newop
        return _IR.result(newop, 1)
    end
    res = nothing
    if pname == "stablehlo.constant" && _IR.issplat(_IR.getattr(prod_op, "value"))
        attr = _IR.getattr(prod_op, "value")
        el = _IR.Attribute(_API.mlirDenseElementsAttrGetSplatValue(attr))
        res = put(_create("stablehlo.constant", [], newt, Pair{String, Any}["value" => _IR.Attribute(_API.mlirDenseElementsAttrSplatGet(newt, el))]))
    elseif pname == "stablehlo.constant" && B > 1
        attr = _IR.getattr(prod_op, "value")
        _const_attr_along(attr, s, a, B) || _refuse(ref, "a constant meets the batch but differs between samples")
        nb = _elt_bytes(attr)
        raw = _raw(attr, prod(s; init = 1) * nb, UInt8)
        lo, _, hi = _split_layout(s, a, B)
        slab = reshape(raw, nb * lo, B, hi)[:, 1:1, :]
        newraw = vec(repeat(slab, 1, B2, 1))
        na = GC.@preserve newraw _IR.Attribute(_API.mlirDenseElementsAttrRawBufferGet(newt, length(newraw), pointer(newraw)))
        res = put(_create("stablehlo.constant", [], newt, Pair{String, Any}["value" => na]))
    elseif pname == "stablehlo.broadcast_in_dim" && (k = findfirst(==(a.dim), _intattr(prod_op, "broadcast_dimensions")); k === nothing || _shape(_IR.operand(prod_op, 1))[k] == 1)
        res = put(
            _create(
                "stablehlo.broadcast_in_dim", [_IR.operand(prod_op, 1)], newt,
                Pair{String, Any}["broadcast_dimensions" => _i64array(_intattr(prod_op, "broadcast_dimensions"))]
            )
        )
    elseif pname == "stablehlo.iota" && only(_intattr(prod_op, "iota_dimension")) != a.dim
        res = put(_create("stablehlo.iota", [], newt, Pair{String, Any}["iota_dimension" => _IR.getattr(prod_op, "iota_dimension")]))
    else
        B > 1 && !_const_along(v, a, B) &&
            _refuse(ref, "a batch-independent value meets the batch, but it cannot be shown to be the same for every sample")
        # split the axis into (outer, B, inner), keep one slab, broadcast it, merge back
        pre, post = s[1:a.dim], s[(a.dim + 2):end]
        split = vcat(pre, [a.outer, B, a.inner], post)
        x = put(_create("stablehlo.reshape", [v], _ttype(split, elt), Pair{String, Any}[]))
        if B > 1
            st = zeros(Int, length(split)); li = copy(split); li[a.dim + 2] = 1
            one = copy(split); one[a.dim + 2] = 1
            x = put(
                _create(
                    "stablehlo.slice", [x], _ttype(one, elt), Pair{String, Any}[
                        "start_indices" => _i64array(st), "limit_indices" => _i64array(li), "strides" => _i64array(ones(Int, length(split))),
                    ]
                )
            )
        end
        big = copy(split); big[a.dim + 2] = B2
        x = put(
            _create(
                "stablehlo.broadcast_in_dim", [x], _ttype(big, elt),
                Pair{String, Any}["broadcast_dimensions" => _i64array(collect(0:(length(split) - 1)))]
            )
        )
        res = put(_create("stablehlo.reshape", [x], newt, Pair{String, Any}[]))
    end
    cache[key] = res
    return res
end

function _resize_static(text, B2, bargs, odim, optimize, func, notes)
    return _with_module(text) do mod
        _run_passes!(mod, "inline,symbol-dce")
        f = _find_func(mod, func)
        entry = first(_IR.region(f, 1))
        nargs = _IR.nargs(entry)
        for (k, d) in bargs
            1 <= k <= nargs || throw(ArgumentError("batch_args names argument $k, but @$func has $nargs"))
            0 <= d < length(_shape(_IR.argument(entry, k))) || throw(ArgumentError("argument $k has no dimension $d"))
        end
        sizes = unique(_shape(_IR.argument(entry, k))[d + 1] for (k, d) in bargs)
        length(sizes) == 1 || throw(ArgumentError("the batched arguments disagree on the batch size: $sizes"))
        B = only(sizes)
        S = _Static(B, Dict{UInt, Any}(), UInt[], Set{UInt}(), Dict{UInt, Vector{BatchAxis}}(), _Con[], Dict{UInt, Vector{Int}}(), Any[])
        _collect_ops!(S, entry)
        for (k, d) in bargs
            key = _vkey(_IR.argument(entry, k))
            push!(S.batched, key)
            S.dom[key] = [BatchAxis(d)]
        end
        _propagate_batched!(S)
        for op in S.ops
            _constrain!(S, op)
        end
        ret = _operands(_IR.terminator(entry))
        # At batch 1, first ask the solver for outputs already at `odim`; if the program cannot
        # carry them there, solve freely and move the batch at the return instead.
        relayouts = Tuple{Int, BatchAxis, Vector{Int}}[]
        if odim !== nothing && B == 1
            saved = Dict(k => copy(v) for (k, v) in S.dom)
            try
                for v in ret
                    k = _vkey(v)
                    k in S.batched || continue
                    S.dom[k] = haskey(S.dom, k) ? intersect(S.dom[k], [BatchAxis(odim)]) : [BatchAxis(odim)]
                    isempty(S.dom[k]) && _refuse(_IR.terminator(entry), "an output cannot carry the batch at dimension $odim")
                end
                _search!(S)
            catch err
                err isa BatchResizeError || rethrow()
                S.dom = saved
                _search!(S)
                push!(notes, "outputs could not keep the batch at dimension $odim throughout; it is moved there at the return")
            end
        else
            _search!(S)
        end
        outs = Union{Nothing, BatchAxis}[_vkey(v) in S.batched ? only(S.dom[_vkey(v)]) : nothing for v in ret]
        if odim !== nothing
            for (i, a) in enumerate(outs)
                (a === nothing || a == BatchAxis(odim)) && continue
                s0 = _shape(ret[i])
                if B == 1 && odim < length(s0) && s0[odim + 1] == 1
                    s0[odim + 1] = B2
                    push!(relayouts, (i, a, s0))
                    outs[i] = BatchAxis(odim)
                else
                    throw(BatchResizeError("output $i carries the batch at $a, not at dimension $odim; pass output_batch_dim = nothing to accept it"))
                end
            end
        end
        # collect the expansions before any type changes (they read source shapes)
        demands = Tuple{Any, Int, Any, BatchAxis}[]
        for c in S.cons
            (c.kind === :reshape || !any(in(S.batched), c.vals)) && continue
            for (i, k) in enumerate(c.vals)
                (k in S.batched || c.operand_idx[i] <= 0) && continue
                if c.kind === :eq
                    bk = first(k2 for k2 in c.vals if k2 in S.batched)
                    push!(demands, (c.users[i], c.operand_idx[i], S.vals[k], only(S.dom[bk])))
                    continue
                end
                bi = findfirst(j -> c.vals[j] in S.batched, eachindex(c.vals))
                role = _role(c.maps[bi], only(S.dom[c.vals[bi]]))
                d = findfirst(==(role[1]), c.maps[i])
                d === nothing && continue
                push!(demands, (c.users[i], c.operand_idx[i], S.vals[k], BatchAxis(d - 1, role[2], role[3])))
            end
        end
        # attribute rewrites that read source shapes
        slicers = Tuple{Any, BatchAxis}[]
        for op in S.ops
            name = _IR.name(op)
            if name == "stablehlo.slice" && _isbatched(S, _IR.operand(op, 1))
                li = _intattr(op, "limit_indices")
                a = only(S.dom[_vkey(_IR.operand(op, 1))])
                if _intattr(op, "start_indices")[a.dim + 1] == 0 && li[a.dim + 1] == _shape(_IR.operand(op, 1))[a.dim + 1] && _intattr(op, "strides")[a.dim + 1] == 1
                    li[a.dim + 1] = a.outer * B2 * a.inner
                    _IR.setattr!(op, "limit_indices", _i64array(li))
                else
                    push!(slicers, (op, a))
                end
            elseif name == "stablehlo.dynamic_slice" && _isbatched(S, _IR.operand(op, 1))
                ss = _intattr(op, "slice_sizes")
                a = only(S.dom[_vkey(_IR.operand(op, 1))])
                ss[a.dim + 1] = a.outer * B2 * a.inner
                _IR.setattr!(op, "slice_sizes", _i64array(ss))
            elseif name == "stablehlo.gather" && _isbatched(S, _IR.operand(op, 1)) &&
                    !(only(S.dom[_vkey(_IR.operand(op, 1))]).dim in _field(string(_IR.getattr(op, "dimension_numbers")), "operand_batching_dims"))
                ss = _intattr(op, "slice_sizes")
                a = only(S.dom[_vkey(_IR.operand(op, 1))])
                ss[a.dim + 1] = a.outer * B2 * a.inner
                _IR.setattr!(op, "slice_sizes", _i64array(ss))
            end
        end
        # reshapes that move the batch between incompatible strides (source batch 1 only)
        movers = Tuple{Any, BatchAxis, BatchAxis}[]
        for op in S.ops
            _IR.name(op) == "stablehlo.reshape" && _isbatched(S, _IR.operand(op, 1)) || continue
            src, dst = _IR.operand(op, 1), _IR.result(op, 1)
            a, b = only(S.dom[_vkey(src)]), only(S.dom[_vkey(dst)])
            _rm_strict(a, b, _shape(src), _shape(dst)) || push!(movers, (op, a, b))
        end
        spreads = Tuple{Any, BatchAxis, BatchAxis}[]
        for op in S.ops
            _IR.name(op) == "stablehlo.broadcast_in_dim" && _isbatched(S, _IR.operand(op, 1)) || continue
            src, dst = _IR.operand(op, 1), _IR.result(op, 1)
            a, b = only(S.dom[_vkey(src)]), only(S.dom[_vkey(dst)])
            e = _intattr(op, "broadcast_dimensions")[a.dim + 1]
            (e == b.dim && _shape(src)[a.dim + 1] == _shape(dst)[b.dim + 1]) || push!(spreads, (op, a, b))
        end
        cache = Dict{Any, Any}()
        expanded = 0
        for (op, i, v, a) in demands
            w = _materialize(S, v, a, B2, op, cache)
            _IR.setoperand!(op, i, w)
        end
        expanded = length(cache)
        for k in S.order
            k in S.batched || continue
            v = S.vals[k]
            _API.mlirValueSetType(v, _ttype(_newshape(S, k, B2), _IR.eltype(_IR.type(v))))
        end
        for (op, a, b) in movers
            _fix_reshape!(op, a, b, B2)
        end
        for (op, a, b) in spreads
            _fix_bcast!(op, a, b, B2)
        end
        for (op, a) in slicers
            _fix_slice!(op, a, B2)
        end
        isempty(spreads) || push!(notes, "$(length(spreads)) broadcasts moved the size-1 batch to another unit dimension or spread it over a larger axis")
        isempty(movers) || push!(notes, "$(length(movers)) reshapes moved the size-1 batch between unit dimensions; each became reshape and transpose")
        term = _IR.terminator(entry)
        for (i, a, ts) in relayouts
            v = _relayout(term, _IR.operand(term, i), a, ts, BatchAxis(odim), B2)
            _IR.setoperand!(term, i, v)
        end
        ret = _operands(term)
        ins = [_IR.type(_IR.argument(entry, i)) for i in 1:nargs]
        rts = [_IR.type(v) for v in ret]
        _IR.setattr!(f, "function_type", _IR.Attribute(_IR.FunctionType(ins, rts)))
        _IR.verify(_IR.Operation(mod)) || throw(BatchResizeError("the rewritten module does not verify (a missing shape rule); refusing"))
        optimize && _run_passes!(mod, Reactant.Compiler.optimization_passes(Reactant.CompileOptions()))
        inputs = Union{Nothing, BatchAxis}[haskey(bargs, i) ? BatchAxis(bargs[i]) : nothing for i in 1:nargs]
        BatchResizeResult(string(_IR.Operation(mod)), :static, B, B2, inputs, outs, expanded, notes)
    end
end

function _run_passes!(mod, pipeline)
    Reactant.Compiler.run_pass_pipeline!(mod, pipeline, "resize_batch")
    return mod
end

# ── The vmap method (batch-1 sources) ──────────────────────────────────────────────────

_tstr(shape, elt) = isempty(shape) ? "tensor<$elt>" : "tensor<" * join(shape, "x") * "x$elt>"

function _resize_vmap(text, B2, bargs, odim, optimize, func, notes)
    return _with_module(text) do mod
        _run_passes!(mod, "inline,symbol-dce")
        f = _find_func(mod, func)
        entry = first(_IR.region(f, 1))
        nargs = _IR.nargs(entry)
        argsh = [_shape(_IR.argument(entry, i)) for i in 1:nargs]
        argel = [string(_IR.eltype(_IR.type(_IR.argument(entry, i)))) for i in 1:nargs]
        ret = _operands(_IR.terminator(entry))
        ressh = [_shape(v) for v in ret]
        resel = [string(_IR.eltype(_IR.type(v))) for v in ret]
        for (k, d) in bargs
            argsh[k][d + 1] == 1 || throw(BatchResizeError("method :vmap needs a batch-1 source; argument $k has batch $(argsh[k][d + 1])"))
        end
        inner = "__resize_batch_f1"
        _IR.setattr!(f, "sym_name", parse(_IR.Attribute, "\"$inner\""))
        _IR.setattr!(f, "sym_visibility", parse(_IR.Attribute, "\"private\""))
        lines = String[]; newargs = String[]; bvals = String[]; btys = String[]
        for i in 1:nargs
            s, e = argsh[i], argel[i]
            bt = _tstr(vcat(B2, s), e)
            if haskey(bargs, i)
                d = bargs[i]
                ns = copy(s); ns[d + 1] = B2
                push!(newargs, "%a$i: " * _tstr(ns, e))
                cur = "%a$i"; cs = ns
                if d != 0
                    perm = vcat(d, [j for j in 0:(length(s) - 1) if j != d])
                    ts = ns[perm .+ 1]
                    push!(lines, "%t$i = stablehlo.transpose %a$i, dims = [$(join(perm, ", "))] : ($(_tstr(ns, e))) -> $(_tstr(ts, e))")
                    cur = "%t$i"; cs = ts
                end
                push!(lines, "%b$i = stablehlo.reshape $cur : ($(_tstr(cs, e))) -> $bt")
            else
                push!(newargs, "%a$i: " * _tstr(s, e))
                push!(lines, "%b$i = stablehlo.broadcast_in_dim %a$i, dims = [$(join(1:length(s), ", "))] : ($(_tstr(s, e))) -> $bt")
            end
            push!(bvals, "%b$i"); push!(btys, bt)
        end
        bres = [_tstr(vcat(B2, ressh[j]), resel[j]) for j in eachindex(ret)]
        nres = length(ret)
        push!(lines, "%r:$nres = enzyme.batch @$inner($(join(bvals, ", "))) <batch_shape = [$B2]> : ($(join(btys, ", "))) -> ($(join(bres, ", ")))")
        outs = Union{Nothing, BatchAxis}[]; rvals = String[]; rtys = String[]
        for j in 1:nres
            s, e = ressh[j], resel[j]
            rv = nres == 1 ? "%r#0" : "%r#$(j - 1)"
            if odim === nothing || isempty(s)
                push!(rvals, rv); push!(rtys, bres[j]); push!(outs, BatchAxis(0))
                continue
            end
            (0 <= odim < length(s) && s[odim + 1] == 1) ||
                throw(BatchResizeError("output $j has no size-1 dimension $odim to carry the batch; pass output_batch_dim = nothing"))
            rest = [s[i] for i in eachindex(s) if i != odim + 1]
            push!(lines, "%m$j = stablehlo.reshape $rv : ($(bres[j])) -> $(_tstr(vcat(B2, rest), e))")
            cur = "%m$j"
            ns = copy(s); ns[odim + 1] = B2
            if odim != 0
                perm = vcat(collect(1:odim), 0, collect((odim + 1):(length(s) - 1)))
                push!(lines, "%p$j = stablehlo.transpose %m$j, dims = [$(join(perm, ", "))] : ($(_tstr(vcat(B2, rest), e))) -> $(_tstr(ns, e))")
                cur = "%p$j"
            end
            push!(rvals, cur); push!(rtys, _tstr(ns, e)); push!(outs, BatchAxis(odim))
        end
        main = "func.func @$func($(join(newargs, ", "))) -> ($(join(rtys, ", "))) {\n  " * join(lines, "\n  ") *
            "\n  return $(join(rvals, ", ")) : $(join(rtys, ", "))\n}"
        src = string(_IR.Operation(mod))
        src = src[1:(findlast('}', src) - 1)] * main * "\n}\n"
        out = _with_module(src) do m2
            _run_passes!(m2, "enzyme-batch,inline,symbol-dce,canonicalize")
            optimize && _run_passes!(m2, Reactant.Compiler.optimization_passes(Reactant.CompileOptions()))
            for op in _IR.body(m2)
                _IR.name(op) == "func.func" || continue
                occursin("enzyme.batch", sprint(show, op)) && throw(BatchResizeError("enzyme-batch left an unbatched call; an op has no batching rule"))
            end
            string(_IR.Operation(m2))
        end
        inputs = Union{Nothing, BatchAxis}[haskey(bargs, i) ? BatchAxis(bargs[i]) : nothing for i in 1:nargs]
        push!(notes, "vmap: every op gained a batch dimension through enzyme-batch; convolutions become grouped convolutions and while loops may run once per sample")
        BatchResizeResult(out, :vmap, 1, B2, inputs, outs, 0, notes)
    end
end

end # module BatchResize
