# Programs.jl
#
# The compiled programs a checkpoint embeds beside its record: the eval forward program as a
# StableHLO portable artifact, with every argument and result named. The artifact is the module
# the run already compiled for evaluation (`serializable = true` keeps its text on the thunk); it
# is never traced a second time.

const _IR = Reactant.MLIR.IR
const _API = Reactant.MLIR.API

"The program slots of a record's `programs` key. Only `forward` is filled today."
const PROGRAM_SLOTS = ("forward", "grad", "optimizer", "accumulate", "ema", "train_step")

"The layout version of the `programs` key, independent of the record's `FORMAT_VERSION`."
const PROGRAMS_FORMAT = 1

# `fwd_program(ev, model, ps, st, batch, fwd_router, fwd_fn)`: the positional arguments a record
# can supply, by role. An array reached through any other argument has no home in a record.
const _FORWARD_ROLES = Dict(1 => "dev", 3 => "params", 4 => "state", 5 => "batch")

empty_programs() = Dict{String, Any}("format" => PROGRAMS_FORMAT, (s => nothing for s in PROGRAM_SLOTS)...)

# ── Names, from the paths Reactant linearized the arguments by ─────────────────────────

# Reactant generates the thunk's argument flattening from each linear argument's path, one
# `carg_i = traced_getfield(...getindex(args, k)..., p)` per `%arg(i-1)`. Reading those back
# names every argument from Reactant's own linearization, with no second trace.
function _thunk_arg_paths(thunk)
    C = Reactant.Compiler
    body = get(C.__thunk_fwd_body_cache, C.get_tag(thunk), nothing)
    body === nothing && error("Reactant kept no flattening code for this thunk.")
    found = Dict{Int, Vector{Any}}()
    walk(ex) = nothing
    function walk(ex::Expr)
        if ex.head === :(=) && ex.args[1] isa Symbol && startswith(String(ex.args[1]), "carg_")
            found[parse(Int, String(ex.args[1])[6:end])] = _flat_path(ex.args[2])
        else
            foreach(walk, ex.args)
        end
        return nothing
    end
    walk(body)
    n = length(found)
    sort(collect(keys(found))) == 1:n || error("Reactant's flattening code numbers its arguments \
        $(sort(collect(keys(found)))), not 1:$n.")
    return [found[i] for i in 1:n]
end

_unquote(q::QuoteNode) = q.value
_unquote(q::Expr) = q.head === :quote ? only(q.args) : error("unexpected path element $(q)")
_unquote(q) = q

function _flat_path(ex)
    ex isa Expr && ex.head === :call || error("unexpected flattening expression $(ex)")
    f = ex.args[1]
    if f === :getindex && ex.args[2] === :args
        return Any[_unquote(ex.args[3])]
    elseif f === :traced_getfield || (f isa GlobalRef && f.name === :traced_getfield)
        return push!(_flat_path(ex.args[2]), _unquote(ex.args[3]))
    end
    return error("unexpected flattening expression $(ex)")
end

# One path element as a name: a field name for a struct or NamedTuple, an index for a Tuple or an
# array. The names, not Reactant's field indices, are what a reader walks a host record by.
function _component(obj, q)
    q isa Symbol && return q
    (obj isa Tuple || obj isa AbstractArray) && return Int(q)
    return fieldname(typeof(obj), Int(q))
end

_is_leaf(x) = x isa Reactant.AbstractConcreteArray || x isa Reactant.AbstractConcreteNumber
_prog_eltype(x) = Reactant.unwrapped_eltype(typeof(x))
_prog_shape(x) = x isa Reactant.AbstractConcreteNumber ? Int[] : collect(Int, size(x))
_spec(name, role, path, x) =
    (; name, role, path = Any[path...], dtype = string(_prog_eltype(x)), shape = _prog_shape(x))

# The output leaves in the order Reactant linearizes a traced result: depth first, fields in
# order, each object once.
function _output_leaves!(out, x, path, seen)
    if _is_leaf(x)
        x in seen && return out
        push!(seen, x)
        push!(out, _spec(isempty(path) ? "output" : join(string.(path), "."), "output", path, x))
    elseif x isa Union{Tuple, NamedTuple} || (isstructtype(typeof(x)) && !(x isa AbstractArray))
        for i in 1:nfields(x)
            _output_leaves!(out, getfield(x, i), (path..., _component(x, i)), seen)
        end
    elseif x isa AbstractArray && !isbitstype(eltype(x))
        for i in eachindex(x)
            _output_leaves!(out, x[i], (path..., i), seen)
        end
    end
    return out
end

"""
    ReactantNitro.forward_signature(thunk, args, outputs) -> (; arguments, results)

Name every argument and result of the compiled eval forward program. Arguments are named from
Reactant's own linearization paths, read from the thunk: `dev.<field>` for an experiment `Device`
field, `params.<keypath>`, `state.<keypath>` and `batch.<field>`. Results are the output tree's
leaves in Reactant's result order, `output` for a bare array. Each entry holds `name`, `role`,
`path` (field names and indices), `dtype` and the Julia `shape`.
"""
function forward_signature(thunk, args, outputs)
    arguments = map(_thunk_arg_paths(thunk)) do p
        k = Int(p[1])
        role = get(_FORWARD_ROLES, k, nothing)
        role === nothing && error("the eval forward program reads an array held by argument $k of \
            `fwd_program` (the model, router or hook), which no checkpoint record holds.")
        obj, comps = args[k], Any[]
        for q in p[2:end]
            push!(comps, _component(obj, q))
            obj = Reactant.Compiler.traced_getfield(obj, q)
        end
        _is_leaf(obj) || error("argument path $(p) does not end at a device array.")
        if role == "dev" && (isempty(comps) || !(comps[1] in device_fields(typeof(args[1]))))
            error("the eval forward program reads experiment field $(join(string.(comps), ".")), \
                which is not a `Device` field.")
        end
        _spec(join([role; string.(comps)], "."), role, comps, obj)
    end
    results = _output_leaves!(NamedTuple[], outputs, (), Base.IdSet{Any}())
    return (; arguments, results)
end

"""
    ReactantNitro.note_forward_program!(nitro, thunk, args, outputs) -> nothing

Remember the eval forward program `eval_forward` just ran, with its argument and result names, so
the next checkpoint can embed it. A no-op when the thunk is the one already noted. Naming is
cheap host work; the artifact itself is built at the next checkpoint write
([`programs_record`](@ref)). A naming failure is kept as a message and reported there, since eval
must not fail over an artifact.
"""
function note_forward_program!(nitro, thunk, args, outputs)
    cur = get(nitro.frozen_programs, :forward, nothing)
    cur !== nothing && cur.thunk === thunk && return nothing
    sig = try
        forward_signature(thunk, args, outputs)
    catch err
        sprint(showerror, err)
    end
    tree = nitro.ema_weights !== nothing && nitro.eval_weights === :ema ? "ema" : "ps"
    nitro.frozen_programs[:forward] = (; thunk, sig, batch_size = nitro.batch_size, weights_tree = tree)
    delete!(nitro.frozen_programs, :forward_record)
    return nothing
end

"""
    ReactantNitro.programs_record(nitro) -> Dict{String, Any}

The `programs` key a checkpoint writes beside its record: every slot of [`PROGRAM_SLOTS`](@ref),
`nothing` except `forward`, which holds the eval forward program once one has been compiled. The
artifact is built at the first checkpoint after the eval compile and reused for every later one.
A program that cannot be embedded is refused with one warning per program, and the checkpoint is
written without it.
"""
function programs_record(nitro)
    out = empty_programs()
    cur = get(nitro.frozen_programs, :forward, nothing)
    cur === nothing && return out
    built = get(nitro.frozen_programs, :forward_record, nothing)
    if built === nothing || built.thunk !== cur.thunk
        rec = try
            cur.sig isa AbstractString && error(cur.sig)
            build_forward_record(cur, nitro)
        catch err
            @warn "ReactantNitro: checkpoints will not embed the eval forward program: \
                $(sprint(showerror, err))"
            nothing
        end
        built = (; thunk = cur.thunk, record = rec)
        nitro.frozen_programs[:forward_record] = built
    end
    out["forward"] = built.record
    return out
end

function build_forward_record(cur, nitro)
    text = cur.thunk.module_string
    isempty(text) && error("the eval program was compiled without `serializable = true`.")
    (; arguments, results) = cur.sig
    bytes, version = with_module(text) do mod
        _has_julia_callback(mod) && error(JULIA_CALLBACK_REFUSAL)
        jit = _jit_compiled_call(mod)
        jit === nothing || error(jit_compiled_refusal(jit))
        strip_sharding!(mod)
        Reactant.Compiler.run_pass_pipeline!(mod, "strip-debuginfo", "frozen_strip_debuginfo")
        check_signature(mod, arguments, results)
        serialize_portable(mod)
    end
    canon = join(
        (string(e.role, " ", e.name, " ", e.dtype, " ", join(e.shape, "x")) for e in [arguments; results]),
        "\n"
    )
    program_id = bytes2hex(SHA.sha256(vcat(bytes, Vector{UInt8}(codeunits(canon)))))
    return Dict{String, Any}(
        "format" => PROGRAMS_FORMAT,
        "program_id" => program_id,
        "artifact" => bytes,
        "stablehlo_version" => version,
        "batch_size" => cur.batch_size,
        "weights_tree" => cur.weights_tree,
        "arguments" => arguments,
        "results" => results,
        "provenance" => Dict{String, Any}(
            "framework_version" => framework_version(),
            "reactant_version" => string(pkgversion(Reactant)),
            "captured_by_run_id" => run_id(nitro.logger),
            "n_devs" => nitro.mesh === nothing ? 1 : length(nitro.mesh),
            "compile_options" => repr(get(nitro.frozen, :compile_options, (;))),
        ),
    )
end

# ── MLIR: checks, the sharding strip, serialization ────────────────────────────────────

with_module(f, text::AbstractString) = _IR.@with_context Reactant.ReactantContext() begin
    f(parse(_IR.Module, String(text)))
end

# Every operation under `op`, nested regions included, parents before children.
function _all_ops!(out, op::_IR.Operation)
    push!(out, op)
    for region in op, block in region, inner in block
        _all_ops!(out, inner)
    end
    return out
end
_all_ops(mod::_IR.Module) = foldl((acc, op) -> _all_ops!(acc, op), _IR.body(mod); init = _IR.Operation[])

# Copied from ReactantServerExport's `_has_julia_callback`: `Reactant.Ops.julia_callback` lowers to
# a `stablehlo.custom_call @reactant_julia_callback` whose `backend_config` holds a raw function
# pointer into the process that traced the program.
const JULIA_CALLBACK_TARGET = "reactant_julia_callback"

const JULIA_CALLBACK_REFUSAL = "the program calls `$JULIA_CALLBACK_TARGET`, which \
    `Reactant.Ops.julia_callback` emits with a function pointer valid only in the process that \
    traced it, so no other process can run it. Remove the `Ops.julia_callback` from `forward`."

function _has_julia_callback(op::_IR.Operation)
    if _IR.name(op) == "stablehlo.custom_call"
        t = _IR.getattr(op, "call_target_name")
        t !== nothing && _IR.isstring(t) && String(t) == JULIA_CALLBACK_TARGET && return true
    end
    for region in op, block in region, inner in block
        _has_julia_callback(inner) && return true
    end
    return false
end
_has_julia_callback(mod::_IR.Module) = any(_has_julia_callback, _IR.body(mod))

# Reactant's final lowering compiles some ops into this process and calls the machine code through
# `stablehlo.custom_call @enzymexla_compile_cpu` (or `_gpu`, each with a `_with_error` variant),
# whose `backend_config` is the code's address: LAPACK and BLAS wrappers on CPU (`lu`, `svd`, ...)
# and lowered kernels. Like a Julia callback, the address means nothing in any other process.
const JIT_COMPILED_PREFIX = "enzymexla_compile_"

jit_compiled_refusal(target) = "the program calls `$target`, a custom call whose `backend_config` \
    is the address of code Reactant compiled into the process that traced it (it lowers linear \
    algebra such as `lu` and `svd` on CPU, and kernels), so no other process can run it."

# The first `enzymexla_compile_*` target under `op`, or `nothing`.
function _jit_compiled_call(op::_IR.Operation)
    if _IR.name(op) == "stablehlo.custom_call"
        t = _IR.getattr(op, "call_target_name")
        if t !== nothing && _IR.isstring(t) && startswith(String(t), JIT_COMPILED_PREFIX)
            return String(t)
        end
    end
    for region in op, block in region, inner in block
        found = _jit_compiled_call(inner)
        found === nothing || return found
    end
    return nothing
end
function _jit_compiled_call(mod::_IR.Module)
    for op in _IR.body(mod)
        found = _jit_compiled_call(op)
        found === nothing || return found
    end
    return nothing
end

function _attr_name(na::_API.MlirNamedAttribute)
    s = _API.mlirIdentifierStr(na.name)
    return unsafe_string(pointer(s.data), s.length)
end

function _erase!(op)
    _API.mlirOperationRemoveFromParent(op)
    _API.mlirOperationDestroy(op)
    return nothing
end

# Rebuild a func's `arg_attrs` or `res_attrs` without its `sdy.*` entries.
function _drop_sdy_entries!(fn, key)
    a = _IR.getattr(fn, key)
    a === nothing && return nothing
    ctx = _IR.current_context()
    dicts = map(0:(_API.mlirArrayAttrGetNumElements(a) - 1)) do i
        d = _API.mlirArrayAttrGetElement(a, i)
        kept = _API.MlirNamedAttribute[]
        for j in 0:(_API.mlirDictionaryAttrGetNumElements(d) - 1)
            e = _API.mlirDictionaryAttrGetElement(d, j)
            startswith(_attr_name(e), "sdy.") || push!(kept, e)
        end
        _API.mlirDictionaryAttrGet(ctx, length(kept), kept)
    end
    # All empty is dropped, so the bytes match a module that never had the attribute.
    if all(d -> _API.mlirDictionaryAttrGetNumElements(d) == 0, dicts)
        _IR.rmattr!(fn, key)
    else
        _IR.setattr!(fn, key, _IR.Attribute(_API.mlirArrayAttrGet(ctx, length(dicts), dicts)))
    end
    return nothing
end

const _COLLECTIVES = Set(
    [
        "stablehlo.all_reduce", "stablehlo.all_gather", "stablehlo.all_to_all",
        "stablehlo.collective_permute", "stablehlo.collective_broadcast", "stablehlo.reduce_scatter",
        "stablehlo.partition_id", "stablehlo.replica_id",
    ]
)

"""
    ReactantNitro.strip_sharding!(mod) -> mod

Remove a mesh program's sharding annotations so the module computes the same global program on
one device: the `sdy.mesh` symbol, every `sdy.*` attribute on ops, arguments and results, the
module's `mhlo.num_partitions` and `mhlo.num_replicas`, and the layout-only
`sdy.sharding_constraint` and `sdy.reshard` (each replaced by its operand). Annotations carry no
computation, so the values are unchanged. A module that still holds a collective (an `sdy`
collective, a StableHLO one, or any other `sdy` op) is refused, since its meaning depends on the
partitioning.
"""
function strip_sharding!(mod::_IR.Module)
    top = _IR.Operation(mod)
    for a in ("mhlo.num_partitions", "mhlo.num_replicas")
        _IR.rmattr!(top, a)
    end
    for op in _all_ops(mod)
        n = _IR.name(op)
        if n == "sdy.mesh"
            _erase!(op)
        elseif n in ("sdy.sharding_constraint", "sdy.reshard")
            _API.mlirValueReplaceAllUsesOfWith(_IR.result(op, 1), _IR.operand(op, 1))
            _erase!(op)
        else
            names = [_attr_name(_API.mlirOperationGetAttribute(op, i - 1)) for i in 1:_IR.nattrs(op)]
            for a in names
                startswith(a, "sdy.") && _IR.rmattr!(op, a)
            end
            if n == "func.func"
                _drop_sdy_entries!(op, "arg_attrs")
                _drop_sdy_entries!(op, "res_attrs")
            end
        end
    end
    left = unique(
        _IR.name(op) for op in _all_ops(mod)
            if startswith(_IR.name(op), "sdy.") || _IR.name(op) in _COLLECTIVES
    )
    isempty(left) || error("the program holds $(join(("`" * o * "`" for o in left), ", ")) after \
        its sharding annotations are removed. A collective's result depends on how the program is \
        partitioned, so it cannot be embedded as a single-device program.")
    return mod
end

function _main(mod)
    for op in _IR.body(mod)
        _IR.name(op) == "func.func" && String(_IR.getattr(op, "sym_name")) == "main" && return op
    end
    return nothing
end

function _main_type(mod)
    fn = _main(mod)
    fn === nothing && error("the module has no `func.func @main`.")
    return _IR.Type(_IR.getattr(fn, "function_type"))
end

_mlir_shape(t) = collect(Int, size(t))
_mlir_eltype(t) = _IR.julia_type(eltype(t))

# The names were read from the thunk and the output tree; the module is the other witness.
function check_signature(mod, arguments, results)
    ft = _main_type(mod)
    _IR.ninputs(ft) == length(arguments) || error("the program takes $(_IR.ninputs(ft)) arguments \
        and $(length(arguments)) were named.")
    _IR.nresults(ft) == length(results) || error("the program returns $(_IR.nresults(ft)) results \
        and the output tree has $(length(results)) array leaves.")
    for (what, n, get, specs) in (
            ("argument", _IR.ninputs(ft), _IR.input, arguments),
            ("result", _IR.nresults(ft), _IR.result, results),
        )
        for i in 1:n
            t, s = get(ft, i), specs[i]
            (_mlir_shape(t) == reverse(s.shape) && string(_mlir_eltype(t)) == s.dtype) || error(
                "$what $i, named `$(s.name)`, is $(s.dtype) $(Tuple(s.shape)) on the host and \
                 $(t) in the program."
            )
        end
    end
    return nothing
end

function _capture_string(f)
    cb = @cfunction(_IR.print_callback, Cvoid, (_API.MlirStringRef, Any))
    ref = Ref(IOBuffer())
    res = f(cb, ref)
    return take!(ref[]), res
end

"""
    ReactantNitro.serialize_portable(mod) -> (bytes, version)

The module as a StableHLO portable artifact at the current StableHLO version, with other dialects
refused, so anything outside StableHLO and `func` fails here rather than at load.
"""
function serialize_portable(mod)
    vbytes, _ = _capture_string((cb, ref) -> _API.stablehloGetCurrentVersion(cb, ref))
    version = String(vbytes)
    bytes, res = _capture_string(
        (cb, ref) -> _API.stablehloSerializePortableArtifactFromModule(mod, version, cb, ref, false)
    )
    _IR.isfailure(_IR.LogicalResult(res)) && error("StableHLO could not serialize the program as a \
        portable artifact; it holds an op outside StableHLO and `func`.")
    return bytes, version
end

# ── Reading ────────────────────────────────────────────────────────────────────────────

"""
    ReactantNitro.read_programs(path) -> Dict or nothing

The `programs` key of a checkpoint file, without its record; `nothing` for a file written before
records embedded programs.
"""
read_programs(path::AbstractString) = with_io_retry() do
    JLD2.jldopen(path, "r") do f
        haskey(f, "programs") ? f["programs"] : nothing
    end
end

"""
    ReactantNitro.program_summary(programs) -> String or nothing

One line describing the embedded forward program, as [`checkpoint_info`](@ref) shows it.
"""
function program_summary(programs)
    programs === nothing && return nothing
    fw = get(programs, "forward", nothing)
    fw === nothing && return "no forward program"
    count(role) = Base.count(a -> a.role == role, fw["arguments"])
    return string(
        "forward: batch ", fw["batch_size"], ", ", count("batch"), " inputs, ",
        count("params"), " params, ", count("state"), " state, ", count("dev"), " device -> ",
        length(fw["results"]), " outputs, ", Base.format_bytes(length(fw["artifact"])),
        " StableHLO ", fw["stablehlo_version"], ", weights `", fw["weights_tree"], "`, id ",
        first(fw["program_id"], 16)
    )
end

"""
    ReactantNitro.averaged_programs(src::AverageSource) -> Dict

The `programs` key for an averaged record: the forward program of the averaged files when every
one of them carries the same `program_id`. Averaged weights live in `ps`, so `weights_tree` is
rewritten to `"ps"`. When the files disagree, or only some carry a program, it refuses to embed
one, with a warning: averaging across a program change pairs the weights with a program some of
them were never evaluated by.
"""
function averaged_programs(src::AverageSource)
    out = empty_programs()
    fws = map(src.files) do f
        p = read_programs(joinpath(src.dir, f))
        p === nothing ? nothing : get(p, "forward", nothing)
    end
    all(isnothing, fws) && return out
    ids = [fw === nothing ? "(none)" : first(fw["program_id"], 16) for fw in fws]
    if any(isnothing, fws) || !allequal(ids)
        @warn "ReactantNitro: the averaged record does not embed a forward program: the averaged \
            files do not all carry the same one ($(join(("$f: $i" for (f, i) in zip(src.files, ids)), ", ")))."
        return out
    end
    fw = copy(fws[something(findfirst(==(src.state_file), src.files), 1)])
    fw["weights_tree"] = "ps"
    out["forward"] = fw
    return out
end
