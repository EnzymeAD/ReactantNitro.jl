# FrozenFunction.jl
#
# `load_function`: a callable built from one checkpoint file, from the eval forward program the
# file embeds and the weights, state and `Device` values its record holds. No model package, no
# run directory and no trace of the model.

const _DTYPE_LIST = (
    Float16, Float32, Float64, Core.BFloat16, Bool,
    Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64,
)
const _DTYPES = Dict{String, DataType}(string(T) => T for T in _DTYPE_LIST)

_julia_type(dtype) = get(_DTYPES, dtype) do
    error("ReactantNitro: the embedded program uses element type `$dtype`, which `load_function` \
        does not map to a Julia type.")
end

# What a traced call needs, and nothing else: an immutable value Reactant can trace through.
struct _FrozenCall{S, O}
    code::String
    # Per program argument: `-i` is the i-th batch input, `+i` the i-th weight.
    slots::S
    outnames::O
end

"""
    FrozenFunction

What [`load_function`](@ref) returns: a checkpoint's eval forward program and the values its
record supplies, callable as `fn(batch)` on host arrays or `fn(batch, weights)` inside a trace.

- `path`, `program_id`, `batch_size`: the source file, the program's identity, and the batch the
  callable runs at (the program's own, or the one `load_function`'s `batch` resized it to)
- `inputs`, `outputs`: the batch fields it reads and the outputs it returns, each with `name`,
  `dtype` and Julia `shape`
- `weights`: the non-batch arguments in program order, as host arrays (a scalar as a
  zero-dimensional array); `frozen_weights(fn)` returns them
- `info`: the record's `run_id`, `run_url`, `epoch` and `step`, and the program's capture
  provenance
"""
struct FrozenFunction
    path::String
    program_id::String
    batch_size::Int
    inputs::Vector{NamedTuple}
    outputs::Vector{NamedTuple}
    weights::Tuple
    info::NamedTuple
    call::_FrozenCall
    resize::Union{Nothing, BatchResizeResult}
    eager::Dict{Any, Any}
end

function Base.show(io::IO, ::MIME"text/plain", f::FrozenFunction)
    println(io, "FrozenFunction ", first(f.program_id, 16), " from ", basename(f.path))
    println(io, "  batch ", f.batch_size, f.resize === nothing ? "" : " (resized from $(f.resize.from))")
    println(io, "  inputs:  ", join((i.name for i in f.inputs), ", "))
    println(io, "  outputs: ", join((o.name for o in f.outputs), ", "))
    return print(io, "  weights: ", length(f.weights), " arrays, trained by run ", something(f.info.run_id, "(none)"))
end

"""
    frozen_weights(fn::FrozenFunction) -> Tuple

The values `fn` supplies for every argument that is not a batch input (parameters, layer state,
`Device` values), in program order, as host arrays. Move them to the device and pass them as the
second argument to call `fn` inside a trace.
"""
frozen_weights(f::FrozenFunction) = f.weights

"""
    load_function(path; batch = nothing) -> FrozenFunction

A callable from one checkpoint file: the eval forward program the file embeds, with the weights,
layer state and `Device` values of its own record. The model package is not needed and nothing is
traced except a small wrapper around the program.

```julia
fn = load_function("runs/x/epoch-0042-step-9120-loss=0.0123.jld2")
y = fn((; x = x))                       # host arrays in, NamedTuple of host arrays out
fn8 = load_function(path; batch = 8)    # the same program, rewritten to batch 8
```

The program computes the run's eval batch size, `fn.batch_size`; a batch of another size is
refused. `batch = n` rewrites the program to batch `n` with [`resize_batch`](@ref)
(`method = :static`), which needs a source batch above 1 and a program that keeps samples
independent. Outputs are named by their keypath in `forward`'s return value, `output` for a bare
array.

Inside a trace, pass the weights as traced values: `fn(batch, ws)`, where `ws` is
[`frozen_weights`](@ref)`(fn)` moved to the device (for example as part of another model's
parameters or state). The program is inlined through `Reactant.Ops.hlo_call`, and gradients flow
through it. Calling `fn(batch)` with traced inputs is refused, since it would bake every weight
into the program as a constant.

A file written before checkpoints embedded programs, or by a run whose eval program was never
compiled, holds none; [`export_model`](@ref) builds a servable program for those weights by
tracing the model again.
"""
function load_function(path::AbstractString; batch::Union{Nothing, Integer} = nothing)
    isfile(path) || error("ReactantNitro: there is no checkpoint at `$path`.")
    programs = read_programs(path)
    fw = programs === nothing ? nothing : get(programs, "forward", nothing)
    why = programs === nothing ?
        "It was written before checkpoints embedded programs (ReactantNitro 0.2.6)." :
        "The run that wrote it had not compiled its eval program, or refused to embed it (its log says why)."
    fw === nothing && error(
        """
        ReactantNitro: `$path` embeds no forward program, so `load_function` has nothing to call.
        $(why)
        For these weights, build a program by tracing the model again: `export_model` (see the
        Export docs) writes a servable bundle from a `Nitro` loaded with `weights = "$path"`."""
    )
    get(fw, "format", 0) == PROGRAMS_FORMAT || error("ReactantNitro: `$path` embeds a program of \
        layout version $(get(fw, "format", "?")), and this ReactantNitro reads version $PROGRAMS_FORMAT.")
    record = _migrate_record(with_io_retry(() -> _load_record_quietly(path)), path)
    tree = Symbol(fw["weights_tree"])
    src = Dict(
        "params" => getfield(record, tree), "state" => record.st, "dev" => record.devices,
    )
    src["params"] === nothing && error("ReactantNitro: the program in `$path` reads the record's \
        `$tree`, which is empty.")

    args = fw["arguments"]
    slots, weights, inputs = Int[], Any[], NamedTuple[]
    for a in args
        if a.role == "batch"
            push!(inputs, a)
            push!(slots, -length(inputs))
        else
            push!(weights, _record_leaf(src[a.role], a, path))
            push!(slots, length(weights))
        end
    end
    outputs = NamedTuple[r for r in fw["results"]]

    text = _strip_barriers(BatchResize._module_text(fw["artifact"]))
    B = Int(fw["batch_size"])
    rz = nothing
    if batch !== nothing && Int(batch) != B
        batch_args = [i for (i, a) in enumerate(args) if a.role == "batch"]
        rz = resize_batch(text, Int(batch); batch_args, output_batch_dim = nothing, method = :static)
        text = rz.code
        inputs, outputs = _resized_specs(text, inputs, outputs, slots)
        B = Int(batch)
    end
    outnames = Tuple(Symbol(o.name) for o in outputs)
    info = (;
        run_id = record.run_id, run_url = record.run_url, epoch = record.epoch, step = record.step,
        provenance = get(fw, "provenance", nothing),
    )
    return FrozenFunction(
        String(path), fw["program_id"], B, inputs, outputs, Tuple(weights), info,
        _FrozenCall(text, Tuple(slots), outnames), rz, Dict{Any, Any}()
    )
end

# One non-batch argument, read from the record by the names the program recorded.
function _record_leaf(tree, a, path)
    x = tree
    for c in a.path
        x = c isa Symbol ? getproperty(x, c) : x[c]
    end
    T = _julia_type(a.dtype)
    v = x isa AbstractArray ? Array{T}(x) : fill(T(x))
    size(v) == Tuple(a.shape) || error("ReactantNitro: `$path` holds `$(a.name)` with shape \
        $(size(v)), and its program takes $(Tuple(a.shape)).")
    return v
end

# The shapes after a resize, read from the resized module.
function _resized_specs(text, inputs, outputs, slots)
    return with_module(text) do mod
        ft = _main_type(mod)
        ins = copy(inputs)
        for (i, s) in enumerate(slots)
            s < 0 && (ins[-s] = merge(ins[-s], (; shape = reverse(_mlir_shape(_IR.input(ft, i))))))
        end
        outs = [merge(o, (; shape = reverse(_mlir_shape(_IR.result(ft, k))))) for (k, o) in enumerate(outputs)]
        ins, outs
    end
end

# Each output leaves the program through an `optimization_barrier` (`program_out`), which would
# block fusion with whatever program calls this one. Replacing the barrier by its operands is a
# pure rewrite.
function _strip_barriers(text)
    return with_module(text) do mod
        for op in _all_ops(mod)
            _IR.name(op) == "stablehlo.optimization_barrier" || continue
            for i in 1:_IR.nresults(op)
                _API.mlirValueReplaceAllUsesOfWith(_IR.result(op, i), _IR.operand(op, i))
            end
            _erase!(op)
        end
        string(_IR.Operation(mod))
    end
end

# Julia arrays are column-major and a top-level StableHLO signature is row-major, so each array
# crosses `hlo_call` reversed; XLA cancels the transpose pairs.
_to_program(x) = x isa AbstractArray && ndims(x) >= 2 ? permutedims(x, ndims(x):-1:1) : x
_from_program(y) = y isa AbstractArray && ndims(y) >= 2 ? permutedims(y, ndims(y):-1:1) : y

function _run(c::_FrozenCall, xs::Tuple, ws::Tuple)
    ops = map(s -> _to_program(s < 0 ? xs[-s] : ws[s]), c.slots)
    outs = Reactant.Ops.hlo_call(c.code, ops...)
    return NamedTuple{c.outnames}(map(_from_program, outs))
end

_input(batch, a) = foldl((x, c) -> c isa Symbol ? getproperty(x, c) : x[c], a.path; init = batch)

_is_traced(x) = x isa Union{Reactant.AnyTracedRArray, Reactant.TracedRNumber}

function (f::FrozenFunction)(batch::NamedTuple, ws)
    xs = Tuple(_input(batch, a) for a in f.inputs)
    length(ws) == length(f.weights) || error("ReactantNitro: this program takes \
        $(length(f.weights)) weights in program order (`frozen_weights(fn)`); got $(length(ws)).")
    return _run(f.call, xs, Tuple(ws))
end

function (f::FrozenFunction)(batch::NamedTuple)
    raw = Tuple(_input(batch, a) for a in f.inputs)
    any(_is_traced, raw) && error(
        """
        ReactantNitro: this frozen function was called inside a trace without its weights, which
        would bake every weight into the program as a constant. Pass them as traced values:
        `fn(batch, ws)`, with `ws = frozen_weights(fn)` moved to the device."""
    )
    xs = map(raw, Tuple(f.inputs)) do x, a
        T = _julia_type(a.dtype)
        v = x isa AbstractArray ? Array{T}(x) : fill(T(x))
        size(v) == Tuple(a.shape) || error(
            """
            ReactantNitro: input `$(a.name)` has shape $(size(v)), and this program takes
            $(Tuple(a.shape)): it runs at batch $(f.batch_size). Call
            `load_function(path; batch = n)` for a callable at batch `n`."""
        )
        v
    end
    ent = get!(f.eager, :compiled) do
        wd = map(Reactant.to_rarray, f.weights)
        xd = map(Reactant.to_rarray, xs)
        (; thunk = Reactant.@compile(_run(f.call, xd, wd)), wd)
    end
    out = ent.thunk(f.call, map(Reactant.to_rarray, xs), ent.wd)
    return map(y -> y isa Reactant.AbstractConcreteNumber ? Reactant.to_number(y) : Array(y), out)
end
