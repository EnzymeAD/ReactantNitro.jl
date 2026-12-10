# Frozen functions

Every checkpoint embeds the run's eval forward program, the StableHLO module `validate`, `evaluate`
and `predict` already compile, beside its weights. [`load_function`](@ref) turns one checkpoint file
into a callable: no model package, no run directory, and no trace of the model. New in 0.2.6.

```julia
fn = load_function("runs/my_run/epoch-0042-step-9120-loss=0.0123.jld2")
y = fn((; x = x))                       # host arrays in, NamedTuple of host arrays out
y.y, y.s                                # outputs named by their keypath in `forward`'s return

fn8 = load_function(path; batch = 8)    # the same program rewritten to batch 8
```

## What the file holds

A checkpoint file has two JLD2 keys: `record`, the [`CheckpointRecord`](@ref) as before, and
`programs`, a `Dict` with one slot per program: `forward`, `grad`, `optimizer`, `accumulate`, `ema`
and `train_step`. Only `forward` is filled today; the others are `nothing`. The record format is
unchanged, so a reader that loads `record` by name never sees the new key, and a file written before
0.2.6 has no `programs` key at all.

`forward` holds:

- `artifact`: the program as a StableHLO portable artifact, and `stablehlo_version`
- `program_id`: a SHA-256 over the artifact and the names, types and shapes below
- `arguments` and `results`: per argument and per result, `name`, `role`, `path`, `dtype` and the
  Julia `shape`. Arguments are `dev.<field>` (a `Device` field), `params.<keypath>`,
  `state.<keypath>` and `batch.<field>`; results are the leaves of `forward`'s return value
- `batch_size`: the run's eval batch, which the program computes
- `weights_tree`: `"ema"` when evaluation read the EMA, else `"ps"`
- `provenance`: framework and Reactant versions, the capturing run, `n_devs` and `compile_options`

[`checkpoint_info`](@ref) shows a one-line summary as its `program` field.

## How it is captured

The eval forward program is compiled with `serializable = true`, which keeps the module text on the
compiled thunk at no cost to the executable. Argument names come from the paths Reactant linearized
the arguments by; result names from `forward`'s output tree, in Reactant's result order; both are
checked against the module's signature. The first checkpoint written after the eval compile
serializes the program and every later checkpoint reuses the bytes. Nothing is traced a second time.

`Device` fields are arguments of the program, not constants, so each record supplies its own values.

Before serializing, the program is made a single-device program: the `sdy` mesh, every sharding
annotation and the layout-only `sdy.sharding_constraint` and `sdy.reshard` are removed. A run on two
devices therefore embeds the same artifact as a run on one. Debug locations are stripped too.

A program that cannot be embedded is refused with one warning, and the checkpoint is written without
it:

- a `stablehlo.custom_call @reactant_julia_callback`, which `Reactant.Ops.julia_callback` emits with
  a function pointer valid only in the process that traced it
- a `stablehlo.custom_call @enzymexla_compile_cpu` or `@enzymexla_compile_gpu` (or its
  `_with_error` variant), whose `backend_config` is the address of code Reactant compiled into the
  tracing process: on CPU, linear algebra such as `lu` and `svd` lowers to one, as do kernels
- a collective (an `sdy` collective, `stablehlo.all_reduce` and its kin, `partition_id`,
  `replica_id`), whose meaning depends on how the program is partitioned
- an array the program reads from somewhere a record does not hold, such as the model struct

## Calling it

`fn(batch)` takes the batch fields `forward` declares, as host arrays, and returns a `NamedTuple` of
host arrays: one entry per output leaf, `output` for a bare array. It runs at `fn.batch_size`; a batch
of another size is refused. `load_function(path; batch = n)` rewrites the program to batch `n` with
[`resize_batch`](@ref) (`method = :static`), which needs a program traced at a batch above 1 that
keeps samples independent; see [Batch resize](batch_resize.md).

Inside a trace, pass the weights as traced values. [`frozen_weights`](@ref) returns them in program
order as host arrays; move them to the device with the rest of a model's parameters or state:

```julia
ws = map(Reactant.to_rarray, frozen_weights(fn))
head(x, W, ws) = sum(abs2, W * fn((; x), ws).y)
g = Reactant.@jit Enzyme.gradient(Enzyme.Reverse, head, x, W, Enzyme.Const(ws))
```

The program is inlined through `Reactant.Ops.hlo_call`, with its output barriers removed so it fuses
with the caller, and gradients flow through it. `fn(batch)` with traced inputs is refused, because it
would bake every weight into the caller's program as a constant.

## Averaged files

[`average_checkpoints`](@ref) with `save` embeds the averaged files' forward program when they all
carry the same `program_id`, with `weights_tree = "ps"`, since the average lives in `ps`. When they
do not, it warns and writes the averaged record without a program: those weights were never
evaluated by one program.

## Files without a program

A file written before 0.2.6, or by a run that never compiled its eval program, holds none.
`load_function` says so; [`export_model`](@ref) builds a servable program for those weights by
tracing the model again.
