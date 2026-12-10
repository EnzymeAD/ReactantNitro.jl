# Frozen functions: every checkpoint embeds the eval forward program, and `load_function` calls it
# from the file alone.

@testsetup module FrozenKit

using ReactantNitro, Lux, Random, Statistics

export FrozMLP, froz_batches, FROZ_DATA, froz_run, froz_file, run_child

@experiment struct FrozMLP
    "Read by `forward`, so a record's `devices` change what the program computes."
    scale::Device{Float32} = 2.0f0
    width::GraphConst{Int} = 5
    max_epochs::Int = 2
end

froz_chain(w) = Lux.Chain(Lux.Dense(3 => w, tanh), Lux.Dense(w => 2))
ReactantNitro.build_model(e::FrozMLP, rng) = (m = froz_chain(e.width); (m, Lux.setup(rng, m)...))
function ReactantNitro.forward(e::FrozMLP, model, ps, st; x)
    ŷ, st = Lux.apply(model, x, ps, st)
    y = ŷ .* e.scale
    return (; y, s = sum(y; dims = 1)), st
end
ReactantNitro.loss(::FrozMLP, out; y) = mean(abs2, out.y .- y)

froz_batches(n; seed, b = 4) = (
    rng = Random.MersenneTwister(seed);
    [(; x = randn(rng, Float32, 3, b), y = randn(rng, Float32, 2, b)) for _ in 1:n]
)
const FROZ_DATA = (; train = froz_batches(3; seed = 1), val = froz_batches(2; seed = 2))

"A trained run with batch size 4, keeping its last three records."
function froz_run(; kw...)
    n = Nitro(
        FrozMLP(; kw...); run_dir = mktempdir(), data = FROZ_DATA, logger = nothing, seed = 3,
        checkpointer = Checkpointer(; keep = (Best(3), Last(3)))
    )
    train!(n)
    return n
end

froz_file(n, epoch) = joinpath(
    run_dir(n), only(e.file for e in read_manifest(run_dir(n)) if e.epoch == epoch)
)

"""
    run_child(code; env...) -> (ok, out)

Run `code` in a fresh process on this project with no test module loaded. `code` writes its
results to the path in `ENV["FROZ_OUT"]`; `out` is that path.
"""
function run_child(code; env...)
    out = joinpath(mktempdir(), "out.jld2")
    cmd = addenv(
        `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`,
        "FROZ_OUT" => out, "CUDA_VISIBLE_DEVICES" => "", env...
    )
    return success(pipeline(cmd; stdout = devnull)), out
end

end

@testitem "frozen function: capture and the record" setup = [FrozenKit] timeout = 1800 begin
    using Test, ReactantNitro, JLD2, Lux, Reactant
    using ReactantNitro: PROGRAM_SLOTS, compile_view, compile_with_context, fwd_program, eval_ps,
        hook_fn, hook_fns, read_programs, to_device_batch

    n = froz_run()
    path = froz_file(n, 2)
    probe = (; x = FROZ_DATA.val[1].x)

    @testset "eval outputs are unchanged by the capture" begin
        ev = compile_view(n.e)
        st = Lux.testmode(n.st)
        b = to_device_batch(probe, (; forward = n.routing.forward), n.mesh)
        args = (
            ev, n.model, eval_ps(n), st, NamedTuple{keys(n.routing.forward)}(b), n.routing.forward,
            hook_fn(hook_fns(n.routing), :forward, ReactantNitro.forward),
        )
        plain = compile_with_context(fwd_program, args)        # serializable = false
        @test isempty(plain.module_string)
        out = plain(args...)
        p = predict(n, probe)
        @test Array(out.y) == p.y && Array(out.s) == p.s
        @test !isempty(n.frozen_programs[:forward].thunk.module_string)
    end

    @testset "a record carries `programs` beside `record`" begin
        keys_on_disk = jldopen(keys, path)
        @test Set(keys_on_disk) == Set(["record", "programs"])
        progs = read_programs(path)
        @test all(s -> haskey(progs, s), PROGRAM_SLOTS)
        @test all(s -> progs[s] === nothing, filter(!=("forward"), PROGRAM_SLOTS))
        fw = progs["forward"]
        @test fw["batch_size"] == 4 && fw["weights_tree"] == "ps"
        @test length(fw["program_id"]) == 64 && !isempty(fw["artifact"])
        names = [a.name for a in fw["arguments"]]
        @test names == [
            "dev.scale", "params.layer_1.weight", "params.layer_1.bias", "params.layer_2.weight",
            "params.layer_2.bias", "batch.x",
        ]
        @test [r.name for r in fw["results"]] == ["y", "s"]
        @test fw["results"][2].shape == [1, 4]
        # Every record of the run carries the same program.
        @test read_programs(froz_file(n, 1))["forward"]["program_id"] == fw["program_id"]
        @test startswith(checkpoint_info(path).program, "forward: batch 4, 1 inputs, 4 params")
    end

    @testset "a reader of the existing format ignores the new key" begin
        # Every reader before this one loads `"record"` by name, as this does.
        rec = JLD2.load(path, "record")
        @test rec isa CheckpointRecord && rec.epoch == 2
        @test load_checkpoint(Checkpointer(), path).epoch == 2
        # And a file without the key, as every earlier release wrote, still reads.
        bare = joinpath(mktempdir(), "bare.jld2")
        ReactantNitro.write_record(bare, rec)
        @test jldopen(keys, bare) == ["record"]
        @test checkpoint_info(bare).program === nothing
        @test load_checkpoint(Checkpointer(), bare).epoch == 2
    end

    @testset "an old-format fixture still loads, and has no program" begin
        old = joinpath(@__DIR__, "fixtures", "old-format-record.jld2")
        @test load_checkpoint(Checkpointer(), old) isa CheckpointRecord
        @test checkpoint_info(old).program === nothing
        @test_throws "embeds no forward program" load_function(old)
        @test_throws "export_model" load_function(old)
    end

    @testset "`load_function` matches `predict`" begin
        fn = load_function(path)
        @test fn.batch_size == 4 && fn.program_id == read_programs(path)["forward"]["program_id"]
        y = fn(probe)
        p = predict(n, probe)
        @test keys(y) == (:y, :s)
        @test y.y ≈ p.y atol = 1.0e-6
        @test y.s ≈ p.s atol = 1.0e-6
        @test_throws "runs at batch 4" fn((; x = probe.x[:, 1:3]))
    end

    @testset "`Device` values come from the record" begin
        rec = load_checkpoint(Checkpointer(), path)
        @test rec.devices == (; scale = 2.0f0)
        swap(f) = f === :devices ? (; scale = 5.0f0) : getfield(rec, f)
        other = joinpath(mktempdir(), "scaled.jld2")
        ReactantNitro.write_record(
            other, CheckpointRecord(map(swap, fieldnames(CheckpointRecord))...);
            programs = read_programs(path)
        )
        a, b = load_function(path)(probe), load_function(other)(probe)
        @test b.y ≈ a.y .* 2.5f0 rtol = 1.0e-5
    end

    @testset "in a fresh process without the model package" begin
        x = probe.x
        inp = joinpath(mktempdir(), "in.jld2")
        jldsave(inp; x)
        ok, out = run_child(
            """
            using ReactantNitro, JLD2
            fn = load_function($(repr(path)))
            y = fn((; x = JLD2.load($(repr(inp)), "x")))
            jldsave(ENV["FROZ_OUT"]; y = y.y, s = y.s, has_model = isdefined(Main, :FrozMLP))
            """
        )
        @test ok
        got = JLD2.load(out)
        p = predict(n, probe)
        @test got["has_model"] == false
        @test got["y"] ≈ p.y atol = 1.0e-6
        @test got["s"] ≈ p.s atol = 1.0e-6
    end

    @testset "averaged files carry the program; mismatched programs are refused" begin
        dir = run_dir(n)
        avg = joinpath(mktempdir(), "avg.jld2")
        average_checkpoints(dir, :latest => Average(Last(2)); save = avg)
        fw = read_programs(avg)["forward"]
        @test fw["program_id"] == read_programs(path)["forward"]["program_id"]
        @test fw["weights_tree"] == "ps"
        m = Nitro(FrozMLP(); weights = avg, run_dir = mktempdir(), data = (;), logger = nothing)
        @test load_function(avg)(probe).y ≈ predict(m, probe).y atol = 1.0e-6

        # One source whose program differs: the average is written without one.
        f1 = froz_file(n, 1)
        rec1 = load_checkpoint(Checkpointer(), f1)
        progs = read_programs(f1)
        progs["forward"] = merge(progs["forward"], Dict("program_id" => "0"^64))
        ReactantNitro.write_record(f1, rec1; programs = progs)
        bad = joinpath(mktempdir(), "bad.jld2")
        @test_logs (:warn, r"does not embed a forward program") match_mode = :any average_checkpoints(
            dir, :latest => Average(Last(2)); save = bad
        )
        @test read_programs(bad)["forward"] === nothing
        @test_throws "embeds no forward program" load_function(bad)
    end

    @testset "resize from batch 4 to 1 and 7 matches `predict`" begin
        xs = reduce(hcat, (b.x for b in FROZ_DATA.train))[:, 1:7]
        ref = hcat(predict(n, (; x = xs[:, 1:4])).y, predict(n, (; x = xs[:, 5:7])).y)
        f1 = load_function(path; batch = 1)
        @test f1.batch_size == 1 && f1.resize.method === :static
        @test f1((; x = xs[:, 1:1])).y ≈ ref[:, 1:1] atol = 1.0e-5
        @test f1.outputs[2].shape == [1, 1]
        f7 = load_function(path; batch = 7)
        y7 = f7((; x = xs))
        @test y7.y ≈ ref atol = 1.0e-5
        @test size(y7.s) == (1, 7)
    end
end

@testitem "frozen function: traced calls and gradients" setup = [FrozenKit] timeout = 1800 begin
    using Test, ReactantNitro, Lux, Reactant, Enzyme

    n = froz_run()
    fn = load_function(froz_file(n, 2))
    x = FROZ_DATA.val[1].x
    W = Float32[1 2; -1 0.5; 0.25 3]
    model, ps, st = n.model, ReactantNitro.to_host(n.ps), Lux.testmode(ReactantNitro.to_host(n.st))
    scale = 2.0f0

    # A downstream model: a linear head on the frozen function's output.
    down(x, W, ws) = sum(abs2, W * fn((; x), ws).y)
    ref(x, W, ps) = sum(abs2, W * (first(Lux.apply(model, x, ps, st)) .* scale))

    xr, Wr = Reactant.to_rarray(x), Reactant.to_rarray(W)
    ws = map(Reactant.to_rarray, frozen_weights(fn))
    psr = Reactant.to_rarray(ps)

    @test Reactant.to_number(Reactant.@jit(down(xr, Wr, ws))) ≈
        Reactant.to_number(Reactant.@jit(ref(xr, Wr, psr))) rtol = 1.0e-5

    g = Reactant.@jit Enzyme.gradient(Enzyme.Reverse, down, xr, Wr, Enzyme.Const(ws))
    gref = Reactant.@jit Enzyme.gradient(Enzyme.Reverse, ref, xr, Wr, Enzyme.Const(psr))
    @test Array(g[1]) ≈ Array(gref[1]) rtol = 1.0e-4
    @test Array(g[2]) ≈ Array(gref[2]) rtol = 1.0e-4

    # The weights themselves, as a downstream would fine-tune them.
    gw = Reactant.@jit Enzyme.gradient(Enzyme.Reverse, down, Enzyme.Const(xr), Enzyme.Const(Wr), ws)
    gp = Reactant.@jit Enzyme.gradient(Enzyme.Reverse, ref, Enzyme.Const(xr), Enzyme.Const(Wr), psr)
    @test Array(gw[3][2]) ≈ Array(gp[3].layer_1.weight) rtol = 1.0e-4

    # Under a trace without its weights, the call is refused rather than baking them.
    baked(x) = fn((; x))
    @test_throws "without its weights" Reactant.@jit(baked(xr))
end

@testitem "frozen function: refusals and the sharding strip" setup = [FrozenKit] begin
    using Test, ReactantNitro, Reactant, LinearAlgebra
    using ReactantNitro: build_forward_record, strip_sharding!, with_module, _has_julia_callback,
        _jit_compiled_call

    callback = """
    module {
      func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
        %0 = stablehlo.custom_call @reactant_julia_callback(%arg0) {backend_config = "0x1234"} : (tensor<4xf32>) -> tensor<4xf32>
        return %0 : tensor<4xf32>
      }
    }
    """
    @test with_module(_has_julia_callback, callback)
    spec(name, role) = (; name, role, path = Any[], dtype = "Float32", shape = [4])
    cur = (;
        thunk = (; module_string = callback),
        sig = (; arguments = [spec("batch.x", "batch")], results = [spec("output", "output")]),
        batch_size = 4, weights_tree = "ps",
    )
    @test_throws "reactant_julia_callback" build_forward_record(cur, nothing)
    @test_throws "valid only in the process that traced it" build_forward_record(cur, nothing)

    for target in ("enzymexla_compile_cpu", "enzymexla_compile_gpu_with_error")
        jit = """
        module {
          func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
            %0 = stablehlo.custom_call @$target(%arg0) {backend_config = "0x7ec941ac4000"} : (tensor<4xf32>) -> tensor<4xf32>
            return %0 : tensor<4xf32>
          }
        }
        """
        @test with_module(_jit_compiled_call, jit) == target
        @test_throws target build_forward_record(merge(cur, (; thunk = (; module_string = jit))), nothing)
    end
    @test with_module(_jit_compiled_call, replace(callback, "reactant_julia_callback" => "other_target")) === nothing

    # What Reactant actually emits: on CPU, `lu` lowers to an `enzymexla_compile_cpu` call.
    lu_factors(A) = LinearAlgebra.lu(A).factors
    A = Reactant.to_rarray(rand(Float32, 4, 4) + 4 * LinearAlgebra.I)
    thunk = ReactantNitro.compile_with_context(lu_factors, (A,); phase = :eval, serializable = true)
    @test startswith(with_module(_jit_compiled_call, thunk.module_string), "enzymexla_compile_")

    sharded = """
    module attributes {mhlo.num_partitions = 2 : i64, mhlo.num_replicas = 1 : i64} {
      sdy.mesh @mesh = <["data"=2]>
      func.func @main(%arg0: tensor<4x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"data"}, {}]>}) -> (tensor<4x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"data"}, {}]>}) {
        %0 = sdy.sharding_constraint %arg0 <@mesh, [{"data"}, {}]> : tensor<4x3xf32>
        %1 = stablehlo.tanh %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"data"}, {}]>]>} : tensor<4x3xf32>
        return %1 : tensor<4x3xf32>
      }
    }
    """
    stripped = with_module(m -> string(ReactantNitro._IR.Operation(strip_sharding!(m))), sharded)
    @test !occursin("sdy", stripped) && !occursin("mhlo.num_partitions", stripped)
    @test occursin("stablehlo.tanh %arg0", stripped)

    collective = """
    module {
      func.func @main(%arg0: tensor<4xf32>) -> tensor<ui32> {
        %0 = stablehlo.partition_id : tensor<ui32>
        return %0 : tensor<ui32>
      }
    }
    """
    @test_throws "stablehlo.partition_id" with_module(strip_sharding!, collective)
end

@testitem "frozen function: two CPU devices capture the single-device program" setup = [MultiDevice] timeout = 1800 begin
    using Test

    ok, got = run_on_two_devices(
        raw"""
        @experiment struct DevMLP
            scale::Device{Float32} = 2.0f0
            max_epochs::Int = 1
        end
        ReactantNitro.build_model(::DevMLP, rng) = (m = Chain(Dense(4 => 5, tanh), Dense(5 => 2));
            (m, Lux.setup(rng, m)...))
        function ReactantNitro.forward(e::DevMLP, model, ps, st; x)
            y, st = Lux.apply(model, x, ps, st)
            return y .* e.scale, st
        end
        ReactantNitro.loss(::DevMLP, ŷ; y) = mean(abs2, ŷ .- y)
        const DATA = (; train = vectors(2; seed = 3), val = vectors(1; seed = 4))
        const PROBE = vectors(1; seed = 6)[1]
        function run!(; n_devs)
            n = Nitro(DevMLP(); run_dir = mktempdir(), n_devs, seed = 5, data = DATA, logger = nothing)
            train!(n)
            return n
        end
        latest(n) = ReactantNitro.find_latest(n.checkpointer, run_dir(n))
        try
            s1, s2 = run!(; n_devs = 1), run!(; n_devs = 2)
            f1, f2 = ReactantNitro.read_programs.(latest.((s1, s2)))
            record("same_id", f1["forward"]["program_id"] == f2["forward"]["program_id"])
            record("same_bytes", f1["forward"]["artifact"] == f2["forward"]["artifact"])
            record("n_devs", f2["forward"]["provenance"]["n_devs"])
            y = load_function(latest(s2))((; x = PROBE.x)).output
            record("load_maxdiff", maxdiff(y, predict(s2, (; x = PROBE.x))))
            record("capture", "ok")
        catch err
            record("capture", firstline(err))
        end
        """
    )
    @test ok
    @test get(got, "capture", "<missing>") == "ok"
    @test get(got, "same_id", "") == "true"
    @test get(got, "same_bytes", "") == "true"
    @test get(got, "n_devs", "") == "2"
    @test parse(Float64, get(got, "load_maxdiff", "NaN")) < 1.0e-5
end
