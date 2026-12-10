# API reference

Every exported name that carries a docstring appears below. The guide pages give worked examples:
[Tutorial](tutorial.md), [Experiments](experiments.md), [Recompilation](recompilation.md),
[Compile options](compile_options.md), [Optimization](optimization.md), and
[Schedules](schedules.md).

```@autodocs
Modules = [ReactantNitro]
Public = true
Private = false
```

## Compile cache internals

`cache_stats` and `cache_reset!` are unexported; call them qualified, as
`ReactantNitro.cache_stats()`.

```@docs
ReactantNitro.cache_stats
ReactantNitro.cache_reset!
ReactantNitro.check_compile_options
```

## Batch resize

These live in the `ReactantNitro.BatchResize` submodule and are exported from `ReactantNitro`. See
[Batch resize](batch_resize.md).

```@docs
ReactantNitro.BatchResize.resize_batch
ReactantNitro.BatchResize.BatchAxis
ReactantNitro.BatchResize.BatchResizeResult
ReactantNitro.BatchResize.BatchResizeError
```

## Embedded programs internals

See [Frozen functions](frozen_functions.md).

```@docs
ReactantNitro.programs_record
ReactantNitro.PROGRAM_SLOTS
ReactantNitro.forward_signature
ReactantNitro.note_forward_program!
ReactantNitro.strip_sharding!
ReactantNitro.serialize_portable
ReactantNitro.read_programs
ReactantNitro.program_summary
ReactantNitro.averaged_programs
```

## Export internals

```@docs
ReactantNitro.git_provenance
```

## The data-source trait

`batch_at` and `begin_epoch!` are exported and appear above. The rest of the trait is extended
qualified, as `ReactantNitro.epoch_token(::MySource)`, and is documented here.

```@docs
ReactantNitro.epoch_token
ReactantNitro.delegates_parallelism
ReactantNitro.check_source_options
ReactantNitro.release!
```

## Progress reporting

`progress_note!` and `with_progress_note` are exported and appear above. The reporter contract
they feed is called qualified, as `ReactantNitro.progress_reporter!(f)`.

```@docs
ReactantNitro.progress_reporter!
ReactantNitro.default_progress_reporter
ReactantNitro.progress_bar_reporter
ReactantNitro.progress_log_reporter
```

## Internals referenced by the docstrings

Internal helpers that public docstrings link to. They are implementation details and may change
without a breaking release.

```@docs
ReactantNitro.MetricHistory
ReactantNitro.history_table
ReactantNitro.history_series
ReactantNitro.thin_rows
ReactantNitro.StrippedHost
ReactantNitro.publish_phase
ReactantNitro.work_in_flight
ReactantNitro.set_phase!
ReactantNitro.graphconst_field_hash
ReactantNitro.assert_graphconst_hashable
ReactantNitro.check_config_compatible
ReactantNitro.restore_trees
ReactantNitro._stripped_error
ReactantNitro.check_control_readback
ReactantNitro.with_io_retry
ReactantNitro.PrefetchStream
ReactantNitro.auto_prefetch
ReactantNitro.batch_stream
ReactantNitro.eval_stream
ReactantNitro.check_batch_at
ReactantNitro.close_stream!
ReactantNitro.fanout_capable
ReactantNitro.prefetch_config
ReactantNitro.strip_rules
ReactantNitro.merge_rules
ReactantNitro.RunSummary
ReactantNitro.check_source
ReactantNitro.resolve_source
ReactantNitro.resume_path
ReactantNitro.resolve_checkpoint
ReactantNitro.warn_mixed_metrics
ReactantNitro.find_latest
ReactantNitro.selected_checkpoint
```
