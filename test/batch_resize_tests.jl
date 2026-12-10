# Batch resize tests: a StableHLO module compiled at one batch size, rewritten for another, checked
# against an oracle that runs the original program on zero-padded chunks of its own batch size.
#
# The real exported bundle is opt-in: set REACTANTNITRO_BATCH_RESIZE_BUNDLE to a bundle directory
# (one holding model.b1.mlir and weights.safetensors). It is only read.

@testsetup module BatchResizeKit
using ReactantNitro, Reactant, Lux, Random, Functors
export rev, run_code, oracle_check, KIT_MODELS

Reactant.set_default_backend("cpu")

# Top-level signatures carry reversed shapes; the harness passes Julia arrays through reversed.
rev(a) = ndims(a) <= 1 ? a : permutedims(a, ntuple(i -> ndims(a) + 1 - i, ndims(a)))
callcode(code, xs...) = map(rev, Tuple(Reactant.Ops.hlo_call(code, map(rev, xs)...)))
run_code(code, xs...) = map(Array, Reactant.@jit callcode(code, map(Reactant.to_rarray, xs)...))

struct Fn{F} <: Lux.AbstractLuxLayer
    f::F
end
(l::Fn)(x, ps, st) = (l.f(x), st)

# Reshape and transpose heavy: a positional table, a feature merge and split, a per-sample
# softmax and cumsum, a slice, a batched matmul against a repeated weight, an iota-like constant.
struct RT <: Lux.AbstractLuxLayer end
Lux.initialparameters(rng::AbstractRNG, ::RT) =
    (; w = randn(rng, Float32, 12, 60), q = randn(rng, Float32, 5, 5), pe = randn(rng, Float32, 6, 10))
function (l::RT)(x, ps, st)                  # x: (6, 10, B)
    n = size(x, 3)
    x = x .+ ps.pe
    h = tanh.(ps.w * reshape(permutedims(x, (2, 1, 3)), 60, n))
    c = cumsum(Lux.NNlib.softmax(reshape(h, 4, 3, n); dims = 1); dims = 2)
    m = Lux.NNlib.batched_mul(x[2:5, 3:7, :], repeat(reshape(ps.q, 5, 5, 1), 1, 1, n))
    pos = sum(x .* reshape(Float32.(1:10), 1, 10, 1); dims = 2)
    return (; c, m, pos, cat = cat(c, m[:, 1:3, :]; dims = 1)), st
end

# A loop over samples, unrolled by the trace and concatenated back.
struct Unroll <: Lux.AbstractLuxLayer end
Lux.initialparameters(rng::AbstractRNG, ::Unroll) = (; w = randn(rng, Float32, 8, 16))
(l::Unroll)(x, ps, st) = (reduce(hcat, [ps.w * x[:, i:i] for i in 1:size(x, 2)]), st)

const KIT_MODELS = [
    "mlp" => (Chain(Dense(16 => 32, Lux.NNlib.gelu), Dense(32 => 8)), (16,)),
    "cnn_gn" => (
        Chain(
            Conv((3, 3), 3 => 8; pad = 1), GroupNorm(8, 2, relu), Conv((3, 3), 8 => 8; stride = 2, pad = 1),
            GroupNorm(8, 4, Lux.NNlib.gelu), MaxPool((2, 2)), FlattenLayer(), Dense(128 => 5)
        ), (16, 16, 3),
    ),
    "reshape_transpose" => (RT(), (6, 10)),
    "unroll" => (Unroll(), (16,)),
]

# Trace `model` at batch `B` (fully optimized, as an export stores it), resize to each of
# `targets`, and return the largest absolute error against the chunked original per target.
function oracle_check(model, xshape, B, targets; kw...)
    ps, st = Lux.setup(Random.Xoshiro(0), model)
    st = Lux.testmode(st)
    f(x, ps, st) = first(model(x, ps, st))
    xr = Reactant.to_rarray(randn(Random.Xoshiro(1), Float32, xshape..., B))
    psr, str = Reactant.to_rarray(ps), Reactant.to_rarray(st)
    code = string(Reactant.@code_hlo optimize = :all f(xr, psr, str))
    leaves = Any[l for l in Functors.fleaves((psr, str)) if l isa Reactant.ConcreteRArray]
    fB = Reactant.@compile f(xr, psr, str)
    out = []
    for n in targets
        r = resize_batch(code, n; kw...)
        X = randn(Random.Xoshiro(n), Float32, xshape..., n)
        got = map(Array, Reactant.@jit callcode(r.code, Reactant.to_rarray(X), leaves...))
        chunks = []
        for s in 1:B:n
            idx = s:min(s + B - 1, n)
            xc = zeros(Float32, xshape..., B)
            selectdim(xc, ndims(xc), 1:length(idx)) .= selectdim(X, ndims(X), idx)
            y = fB(Reactant.to_rarray(xc), psr, str)
            yt = y isa NamedTuple ? Tuple(values(y)) : (y,)
            push!(chunks, map(a -> collect(selectdim(Array(a), ndims(a), 1:length(idx))), yt))
        end
        ref = ntuple(j -> cat((c[j] for c in chunks)...; dims = ndims(chunks[1][j])), length(chunks[1]))
        push!(out, (; r, err = maximum(maximum(abs, got[j] .- ref[j]) for j in eachindex(ref))))
    end
    return out
end
end

@testitem "batch resize: synthetic models from batch 4" setup = [BatchResizeKit] begin
    using Test, ReactantNitro
    for (name, (model, xshape)) in KIT_MODELS, res in oracle_check(model, xshape, 4, (7, 1, 4); method = :static)
        @test res.r.method === :static
        @test res.err < 1.0e-5
        @test all(a -> a === nothing || a == BatchAxis(0), res.r.outputs)
    end
end

@testitem "batch resize: synthetic models from batch 1" setup = [BatchResizeKit] begin
    using Test, ReactantNitro
    for (name, (model, xshape)) in KIT_MODELS[1:3], method in (:static, :vmap)
        for res in oracle_check(model, xshape, 1, (3, 6); method)
            @test res.r.method === method
            @test res.err < 1.0e-5
        end
    end
end

@testitem "batch resize: gathers and loops" setup = [BatchResizeKit] begin
    using Test, ReactantNitro, Random
    embed = """
    module {
      func.func @main(%idx: tensor<4x3xi64>, %w: tensor<10x5xf32>) -> tensor<4x3x5xf32> {
        %0 = "stablehlo.gather"(%w, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1, 5>}> : (tensor<10x5xf32>, tensor<4x3xi64>) -> tensor<4x3x5xf32>
        return %0 : tensor<4x3x5xf32>
      }
    }"""
    pairgather = """
    module {
      func.func @main(%x: tensor<4x6x5xf32>, %idx: tensor<4x3x1xi64>) -> tensor<4x3x5xf32> {
        %0 = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1, 5>}> : (tensor<4x6x5xf32>, tensor<4x3x1xi64>) -> tensor<4x3x5xf32>
        return %0 : tensor<4x3x5xf32>
      }
    }"""
    whileloop = """
    module {
      func.func @main(%x: tensor<4x3xf32>) -> tensor<4x3xf32> {
        %c0 = stablehlo.constant dense<0> : tensor<i64>
        %c1 = stablehlo.constant dense<1> : tensor<i64>
        %c5 = stablehlo.constant dense<5> : tensor<i64>
        %z = stablehlo.constant dense<0.0> : tensor<4x3xf32>
        %r:2 = stablehlo.while(%i = %c0, %acc = %z) : tensor<i64>, tensor<4x3xf32>
        cond {
          %p = stablehlo.compare LT, %i, %c5 : (tensor<i64>, tensor<i64>) -> tensor<i1>
          stablehlo.return %p : tensor<i1>
        } do {
          %t = stablehlo.tanh %x : tensor<4x3xf32>
          %n = stablehlo.add %acc, %t : tensor<4x3xf32>
          %i1 = stablehlo.add %i, %c1 : tensor<i64>
          stablehlo.return %i1, %n : tensor<i64>, tensor<4x3xf32>
        }
        return %r#1 : tensor<4x3xf32>
      }
    }"""
    rng = Random.Xoshiro(0)
    w = randn(rng, Float32, 5, 10)
    for n in (7, 1)
        r = resize_batch(embed, n)
        idx = rand(rng, 0:9, 3, n)
        ref = cat([only(run_code(embed, cat(idx[:, b:b], zeros(Int, 3, 3); dims = 2), w))[:, :, 1:1] for b in 1:n]...; dims = 3)
        @test only(run_code(r.code, idx, w)) == ref
        @test r.inputs == [BatchAxis(0), nothing]
    end
    for n in (7, 2)
        r = resize_batch(pairgather, n; batch_args = [1, 2])
        x = randn(rng, Float32, 5, 6, n)
        idx = rand(rng, 0:5, 1, 3, n)
        ref = cat([only(run_code(pairgather, repeat(x[:, :, b:b], 1, 1, 4), repeat(idx[:, :, b:b], 1, 1, 4)))[:, :, 1:1] for b in 1:n]...; dims = 3)
        @test only(run_code(r.code, x, idx)) == ref
    end
    r = resize_batch(whileloop, 6)
    x = randn(rng, Float32, 3, 6)
    @test maximum(abs, only(run_code(r.code, x)) .- 5 .* tanh.(x)) < 1.0e-5
    @test r.expanded == 1      # the zero accumulator is batch-shaped and was rebuilt at the new size
end

@testitem "batch resize: refusals" setup = [BatchResizeKit] begin
    using Test, ReactantNitro, Statistics, Lux
    mixing = [
        "batch_mean" => (x -> x .- mean(x; dims = 2), "reduces over the batch"),
        "gram" => (x -> x' * x, "mixes samples"),
        "sort_batch" => (x -> sort(x; dims = 2), "sorts along the batch"),
        "cumsum_batch" => (x -> cumsum(x; dims = 2), "across samples"),
        "softmax_batch" => (x -> Lux.NNlib.softmax(x; dims = 2), "reduces over the batch"),
        "position_scale" => (x -> reduce(hcat, [x[:, i] .* Float32(i) for i in 1:size(x, 2)]), ""),
    ]
    for (name, (f, why)) in mixing
        err = try
            oracle_check(BatchResizeKit.Fn(f), (7,), 4, (6,); method = :static)
            nothing
        catch e
            e
        end
        @test err isa BatchResizeError
        isempty(why) || @test occursin(why, err.msg)
    end
    batchcond = """
    module {
      func.func @main(%x: tensor<4x3xf32>) -> tensor<4x3xf32> {
        %c0 = stablehlo.constant dense<0.0> : tensor<f32>
        %r = stablehlo.while(%acc = %x) : tensor<4x3xf32>
        cond {
          %s = stablehlo.reduce(%acc init: %c0) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x3xf32>, tensor<f32>) -> tensor<f32>
          %p = stablehlo.compare LT, %s, %c0 : (tensor<f32>, tensor<f32>) -> tensor<i1>
          stablehlo.return %p : tensor<i1>
        } do {
          %n = stablehlo.add %acc, %acc : tensor<4x3xf32>
          stablehlo.return %n : tensor<4x3xf32>
        }
        return %r : tensor<4x3xf32>
      }
    }"""
    customcall = """
    module {
      func.func @main(%x: tensor<4x3xf32>) -> tensor<4x3xf32> {
        %0 = stablehlo.custom_call @foo(%x) : (tensor<4x3xf32>) -> tensor<4x3xf32>
        return %0 : tensor<4x3xf32>
      }
    }"""
    gatheracross = """
    module {
      func.func @main(%x: tensor<4x5xf32>, %idx: tensor<2x1xi64>) -> tensor<2x5xf32> {
        %0 = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 5>}> : (tensor<4x5xf32>, tensor<2x1xi64>) -> tensor<2x5xf32>
        return %0 : tensor<2x5xf32>
      }
    }"""
    for (code, why) in ((batchcond, "condition"), (customcall, "custom_call"), (gatheracross, "gathers across"))
        err = try
            resize_batch(code, 6)
            nothing
        catch e
            e
        end
        @test err isa BatchResizeError
        @test occursin(why, err.msg)
    end
    # :vmap needs a batch-1 source, and :auto never falls back from a source above 1
    @test_throws BatchResizeError resize_batch(customcall, 6; method = :vmap)
    @test_throws BatchResizeError resize_batch(customcall, 6; method = :auto)
    @test_throws ArgumentError resize_batch(customcall, 0)
    @test_throws ArgumentError resize_batch(customcall, 2; method = :jit)
end

@testitem "batch resize: exported bundle (opt-in)" setup = [BatchResizeKit] begin
    using Test, ReactantNitro, Reactant, JSON, Random
    dir = get(ENV, "REACTANTNITRO_BATCH_RESIZE_BUNDLE", "")
    if isempty(dir)
        @test_skip "set REACTANTNITRO_BATCH_RESIZE_BUNDLE to a bundle directory to run"
    else
        wpath = joinpath(dir, "weights.safetensors")
        n = open(io -> read(io, UInt64), wpath)
        h = JSON.parse(String(open(io -> (seek(io, 8); read(io, n)), wpath)))
        data = open(io -> (seek(io, 8 + n); read(io)), wpath)
        ws = map(JSON.parse(h["__metadata__"]["argument_order"])) do k
            shp = Int.(h[k]["shape"])
            a, b = h[k]["data_offsets"]
            raw = reinterpret(Float32, data[(a + 1):b])
            Reactant.to_rarray(length(shp) <= 1 ? collect(raw) : copy(reshape(raw, Tuple(reverse(shp)))))
        end
        art = read(joinpath(dir, "model.b1.mlir"))
        src = ReactantNitro.BatchResize._module_text(art)
        f(code, x, w...) = Reactant.Ops.hlo_call(code, x, w...)   # program layout throughout
        sample = only(match(r"@main\(%arg0: tensor<([0-9x]+)x", src).captures)
        shp = parse.(Int, split(sample, "x"))
        rng = Random.Xoshiro(3)
        imgs = [rand(rng, UInt8, shp...) for _ in 1:7]
        f1 = Reactant.@compile f(src, Reactant.to_rarray(imgs[1]), ws...)
        ref = [map(Array, f1(src, Reactant.to_rarray(im), ws...)) for im in imgs]
        for m in (4, 7)
            r = resize_batch(art, m)
            x = Reactant.to_rarray(cat(imgs[1:m]...; dims = 1))
            out = map(Array, Reactant.@jit f(r.code, x, ws...))
            for j in eachindex(out)
                want = cat((o[j] for o in ref[1:m])...; dims = 1)
                @test isapprox(out[j], want; rtol = 1.0e-3, atol = 1.0e-3)
            end
        end
    end
end
