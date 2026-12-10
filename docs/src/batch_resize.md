# Batch resize

A frozen program is a StableHLO module traced once, at one batch size. `resize_batch` rewrites it
for another batch size without a second trace, so a program traced at the training eval batch can
be served at batch 1, 8 or 64. New in 0.2.6.

```julia
r = resize_batch(read("model.b1.mlir"), 8)       # text or a portable artifact
r.method                                          # :static or :vmap
r.outputs                                         # where each result carries the batch
y = Reactant.@jit Reactant.Ops.hlo_call(r.code, x, ws...)
```

## What it does

`:static` follows the batch from the batched arguments through the program by dataflow and works
out, for every value, which dimension carries it. A reshape can merge the batch with features, so a
position is a dimension plus the factors around the batch inside it ([`BatchAxis`](@ref)). Each op
has a rule that relates its operands' positions to its results'; the positions are solved together,
then the types and the attributes that spell a shape (slice limits, gather slice sizes) are
rewritten. Weights and other batch-independent values are untouched, and a constant that happens to
be batch-shaped is rebuilt at the new size only if it is provably the same for every sample.

`:vmap` handles batch-1 sources that `:static` cannot place. It wraps the program in `enzyme.batch`
and lets Enzyme-JAX's batching pass add a batch dimension to every op. It is always correct, but
convolutions become grouped convolutions and loops run once per sample, so it is slower to run.
`:auto` (the default) tries `:static` first and records why it fell back in `r.notes`.

## What it refuses

Every refusal is a [`BatchResizeError`](@ref) naming the op. Nothing is guessed.

- an op that mixes samples: a reduction, sort, cumulative op or contraction over the batch, a gather
  across it, a convolution with the batch outside its batch dimension
- per-sample slicing or concatenation along the batch, as left by a loop unrolled over samples
- a loop whose trip count depends on per-sample data
- any `custom_call`, and any op without a rule
- a batch-shaped constant that differs between samples

A batch-1 source cannot be checked for mixing, because one sample cannot be mixed with another; the
resized program computes the source program once per sample, which is what a resize means.

## Layout

Top-level signatures carry reversed shapes, so ReactantNitro's batch-last Julia axis is MLIR
dimension 0, the default `batch_dim` and `output_batch_dim`. Arguments other than `batch_args` are
treated as batch-independent.
