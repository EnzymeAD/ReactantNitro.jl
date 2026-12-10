# Setup.jl
#
# The setup sequence, the `Nitro` constructor, and the accelerator and distribution surface. The
# sequence is written out in `_build_nitro` itself, since a description kept apart from the code
# it orders drifts from it.

# `Starting` is published before the build, through the module-level monitors, because `build_data`
# can start and compile a data server and this was the longest undeclared stretch there was.
# Construction counts as work in flight, so an idle reconciler does not rewrite `Starting` to `Repl`
# mid-build. It publishes no `Repl` on exit: the verb that usually follows declares its own phases.
"""
    Nitro(e; seed, resume, run_dir, data, n_devs, weights, accum, max_epochs, schedules,
             gradient_clip_norm, check_divergence, autolog_schedules, log_every_n_steps, logger,
             checkpointer, early_stop, monitor, eval_loss, ema, run_ref, w0, restore_optimizer, restore_best,
             eval_weights, load_ema, compile_options) -> Nitro

Build a handle for experiment `e` by running the setup sequence below. Nothing is trained or
compiled.

Sixteen keywords default to the accessor of the same name: [`seed`](@ref), [`run_dir`](@ref),
[`n_devs`](@ref), [`accum`](@ref), [`max_epochs`](@ref), [`schedules`](@ref),
[`gradient_clip_norm`](@ref), [`check_divergence`](@ref), [`autolog_schedules`](@ref),
[`log_every_n_steps`](@ref), [`logger`](@ref), [`checkpointer`](@ref), [`early_stop`](@ref),
[`monitor`](@ref), [`eval_loss`](@ref) and [`ema`](@ref).
Passing one replaces the accessor's value for this run; omitting it calls the accessor, before
step 1. `data`, `weights`, `resume` and `run_ref` have no accessor, since each names a fact about
this construction: `data` supplies the collection and skips `build_data`, and `run_ref`, a `Ref`,
receives the handle when construction finishes. `compile_options` passes Reactant compile keywords
to every program the handle compiles (see [`ReactantNitro.check_compile_options`](@ref)).

## The fresh sequence

| # | Step | Why here |
| --- | --- | --- |
| 1 | Validate config: `accum` and `log_every_n_steps` ranges, driver-only field markers, `learning_rate(e) != 0`, the clip type, metric residencies | Cheapest failures first |
| 2 | Seed the global rng | Before anything that draws (3 and 6) |
| 3 | `build_data(e, dist)` | `derive` needs data |
| 4 | `derive(e, data)`, merged into `e` | Returns host values, so before conversion; may change the architecture, so before `build_model` |
| 4.5 | `setup_devices` | Conversion places values on the mesh |
| 5 | Convert `Device` fields to device; **`e`'s type changes here** | After every hook that produces config, before every hook that is traced |
| 6 | `build_model(e, rng)` | Sees the post-conversion `e` |
| 7 | Capture `w0` | Immediately after, before any restore or step |
| 8 | Param groups, the flat permutation, the per-group ranges | Needs `ps`; unconditional, since the resume path validates against it |
| 9 | **Training only.** Flatten `ps`, build optimizer state, normalize it to device residency | Needs the layout |
| 10 | Resolve routing against `typeof(compile_view(e))` from the first batch | Needs the batch schema and the hooks |
| 11 | **Training only.** Check `length(train) % accum == 0`; resolve the horizon and call each schedule factory once | Needs `length(train)`, `accum`, `max_epochs` |
| 12 | Reattach the logger on resume (never on a weights-only load); log the parameters and the seed | Before the first compile, which can crash |

Steps 9 and 11 run after step 10. Each program is traced and compiled, against `compile_view(e)`,
by the first verb that runs it.

`build_data` and `derive` see the pre-conversion experiment, where `Device` fields hold host values;
every other hook sees the post-conversion one.

**Resume** adds steps: before 1, locate and load the checkpoint; at 2, take `seed` from the
record, with a warning if it differs, since a seed sweep sharing one `run_dir` would otherwise
become N identical runs without notice; after 4, check config compatibility; after 7, restore `ps`
and `st`, keeping the fresh `w0` capture to verify against the record's `anchor_checksum`; after 8,
refuse a flat permutation or anchor checksum that differs; at 9, restore `opt_state` and
re-normalize it to device residency, without which a resumed run trains at the wrong point of its
optimizer's bias correction with no error. `step` and `epoch` come from the record.

**Checkpoint sources.** `weights` and `resume` name a checkpoint the same way: a path, or
`run => checkpoint`, resolved to a file through the manifest ([`resolve_source`](@ref)).

| Run (left) | Means |
| --- | --- |
| `:latest` | the most recent run in `run_dir`: the run of the entry written last (legacy entries count as oldest) |
| `"<id>"` | that run; [`runs`](@ref)`(run_dir)` lists the ids, [`checkpoint_run`](@ref)`(n)` is a handle's own, `"legacy"` the unnamed run of an old manifest |
| `:all` | every run in `run_dir`, only as `:all => :best` |
| `other::Nitro` | that handle's own run, in its own run directory |

| Checkpoint (right) | Means |
| --- | --- |
| `:best` | the run's best record by the current checkpointer's `metric` and `mode` (for `other`, its checkpointer's) |
| `:latest` | the run's newest retained record |
| `:current` | a live handle's in-memory state; only as `weights = other => :current` |
| `Average(sel)` | the run's checkpoints [`Average`](@ref) picks, averaged; only for `weights` |

`Best(1)` and `Last(1)` are the same as `:best` and `:latest`; any other [`Selector`](@ref) may pick
several checkpoints, so a source takes it only inside `Average`.

Bare `:best` and `:latest` are refused, naming the pair to use (`weights = :latest => :best`), as
is `:all => :latest`, which is `:latest => :latest`. A source that cannot be found raises, naming
the directory and the runs it holds. `:best` selects among entries scored under the current metric
and mode only, warns when the run also holds entries under another, and raises when it holds none
under the current one, listing the ones it has.

**`resume`** is always exact continuation: parameters, layer state, optimizer state, step, epoch
and schedule position, under the compatibility checks. It is `false` (the default), a path,
`run => :latest | :best` with any run above including `other`, or `:auto`, which is exactly
`:latest => :latest` and logs what it resolved to, except that a directory with nothing to resume
starts a fresh run with a warning (`:latest => :latest` raises there). One `run_dir` can hold
several runs, each with its own id in the manifest; see [`Checkpointer`](@ref). Resuming a
run's newest record continues that run: its id is adopted and later checkpoints join it. Resuming
anything else (an earlier record such as `:best`, `:all => :best`, or a file this directory's
manifest does not list) branches into a new run, so the original run's later epochs are never
overwritten, and logs that it does. Under a checkpointer with no [`Last`](@ref) in `keep` (what
`keep_latest = false` builds) a run's latest record is its most recent kept epoch rather than
where it stopped, and the epochs after it are trained again.
`resume = other` and `other => :current`, a continuation from the handle's in-memory state, are
not supported yet; `weights = other` takes the parameters.

**`weights`** names where the initial parameters come from, and takes no training position: no
step, no epoch, no schedule position, and no optimizer state unless `restore_optimizer` asks. A
handle built this way that trains is a new run in `run_dir`, and a directory already holding
checkpoints keeps them (under the default retention `scope = :run`). It never reattaches the
logger: a record's `logger_state` is read by `resume` only, so the handle logs to its own logger's
run, whatever logger type wrote the record, and the source run's `run_id` and `run_url` are kept
as the weights' provenance (`trained_run_id` in an export) rather than as this run's identity.

- `weights = path` or `run => :best | :latest` restores `ps` and `st` from a checkpoint record, and
  the derived values with them, so `derive` is skipped and the construction works with no
  training data. An older record holds no list of derived keys, so for it `derive` runs and the
  record's `Device` values override what it returns. Reloading a finished run's best weights needs
  no file name:

  ```julia
  n = Nitro(MyExp, :baseline; run_dir = "runs/my_run", weights = :latest => :best, logger = nothing)
  ```

- `weights = run => Average(sel)` restores the average of the run's checkpoints `sel` picks, with
  `st` and the derived values from one of them (see [`Average`](@ref)), and records what it
  averaged in `averaged_from`. [`average_checkpoints`](@ref) writes the same record to a file.

- `weights = other::Nitro`, or `other => :current`, is a warm start from a handle in this process:
  `ps` and `st` are taken after step 7, through host memory, and otherwise the fresh sequence runs.
  The trees must match leaf for leaf.

**`restore_optimizer = true`** also restores the optimizer state of a `weights` record (a path or
any `run => :best | :latest`), normalized to device residency as a resume normalizes it and checked
against the optimizer this run builds (rule and group layout; a mismatch is refused), while step, epoch
and the schedule start fresh: a new run with a new schedule and `max_epochs`. It refuses a source
that is not a record (none, a bare `Nitro`, `other => :current`: restoring a live handle's
optimizer is not supported yet), refuses alongside `resume`, which restores the optimizer anyway,
and refuses on a handle with no `train` split, which has no optimizer to restore into.

**`strict = false`** loads a `weights` source whose tree differs from this model's, as PyTorch's
`load_state_dict(strict = False)` does: leaves of `ps` and `st` are matched by keypath, one the
source lacks keeps its fresh initialization, and one this model lacks is dropped. Both warn with
the list of leaves. A parameter held at different sizes refuses either way. A layer-state leaf that
does not fit only warns and keeps its fresh initialization, under either setting. A partial load refuses
`restore_optimizer`, and `resume` refuses `strict = false`.

**`restore_best = true`** ends every `train!` that does not fail (completion, early stop, a
requested stop) by loading this run's own best checkpoint, under the current metric, into `ps` and
`st`; step, epoch, `history` and the last metrics stay as training ended. `checkpoint_source`
becomes that file, so export provenance names it, and `show` says the handle holds it. With no
scored checkpoint it warns and keeps the final weights. A handle restored this way refuses a later
`train!`, and the error shows the three constructions that continue from the best checkpoint.

**`restore_best = Average(sel)`** ends `train!` holding the average of the run's own checkpoints
that `sel` picks instead, exactly as `weights = run => Average(sel)` would load them. Setup refuses
a checkpointer whose `keep` cannot hold that selection; a run that ends before it has enough
(an early stop, say) warns and keeps its final weights.

**`eval_weights`** is `:ema` (the default with an [`EMA`](@ref)) or `:raw` (the default without
one), and says which weights validation, checkpoint selection, `predict` and export read.
**`load_ema = true`** loads the `weights` source's EMA in place of its weights: a record's, an
average of records' (`run => Average(sel)`), or another handle's. A source without one is refused.

`w0` says what `decay_anchor = :w0` anchors to: `:build_model` (the default), `:weights` (the
transferred parameters, for L2-SP fine-tuning), or a parameter tree.

`checkpoint = path` is the deprecated spelling of `weights = path`. It still works, warns once, and
will be removed in a later release.

**Without a `train` split** steps 9 and 11 are skipped. Routing falls back to the first batch of
whichever split exists; with no split at all it is deferred to the first `predict` call.

**Progress.** The sequence is reported as one `"setup"` stretch of unknown length, with the current
step as its phase (`setup [building data]`), closing as `setup done`. See
[`progress_reporter!`](@ref).
"""
Nitro(e; kwargs...) = _off_interactive() do
    repl_enter!()
    return try
        publish_phase(Starting())
        try
            n = with_progress_stretch(() -> _build_nitro(e; kwargs...), "setup", 0, 0, 0)
            progress_done!("setup done")
            n
        catch
            progress_done!("setup failed")
            rethrow()
        end
    finally
        repl_exit!()
    end
end

# Split out so the public constructor can move it off the interactive thread: construction blocks
# for a minute or more, and on the interactive thread that starves an external supervisor's
# heartbeat. The keyword defaults live here, on the function that reads `e`.
function _build_nitro(
        e;
        # Sixteen keywords default to an accessor of the same name, so an experiment
        # declares what it IS and a caller passes only what this run changes.
        seed::Integer = ReactantNitro.seed(e),
        run_dir::AbstractString = ReactantNitro.run_dir(e),
        n_devs::Integer = ReactantNitro.n_devs(e),
        accum::Integer = ReactantNitro.accum(e),
        max_epochs::Integer = ReactantNitro.max_epochs(e),
        schedules = ReactantNitro.schedules(e),
        gradient_clip_norm = ReactantNitro.gradient_clip_norm(e),
        check_divergence::Bool = ReactantNitro.check_divergence(e),
        autolog_schedules::Bool = ReactantNitro.autolog_schedules(e),
        log_every_n_steps::Integer = ReactantNitro.log_every_n_steps(e),
        logger = ReactantNitro.logger(e),
        checkpointer = ReactantNitro.checkpointer(e),
        early_stop = ReactantNitro.early_stop(e),
        monitor = ReactantNitro.monitor(e),
        eval_loss::Bool = ReactantNitro.eval_loss(e),
        ema = ReactantNitro.ema(e),
        # A preset name is a fact about how this handle was built; `Nitro(E, :name)` sets it.
        preset::Union{Symbol, Nothing} = nothing,
        # Four stay keyword-only, because each names a fact about THIS INVOCATION rather than
        # a property of the experiment. `data`'s accessor exists and is called `build_data`.
        resume = false,
        data = nothing,
        run_ref = nothing,
        # Where the initial parameters come from (a path, `run => checkpoint`, or another
        # `Nitro`), and what `:w0` anchoring means for them.
        weights = nothing,
        w0 = :build_model,
        # Whether a `weights` record's optimizer state comes with its parameters.
        restore_optimizer::Bool = false,
        # Whether a `weights` source must hold exactly this model's leaves.
        strict::Bool = true,
        # Whether `train!` ends by loading this run's best checkpoint into the handle.
        restore_best = false,
        # Which weights evaluation reads: `:ema` when there is an average, else `:raw`.
        eval_weights = nothing,
        # Whether a `weights` source's average is loaded in place of its weights.
        load_ema::Bool = false,
        # DEPRECATED spelling of `weights = path`; to be removed in a later release.
        checkpoint = nothing,
        # PROTOTYPE: hooks supplied as values shadow the method of the same name (Hooks.jl).
        hooks = (;),
        # Reactant compile keywords applied to every program this handle compiles: the
        # Enzyme-JAX pass switches and, through `xla_debug_options`, XLA's per-compile flags.
        # See `check_compile_options`.
        compile_options = (;)
    )
    check_hooks(hooks)
    monitor === nothing || (monitor = check_monitor(monitor))
    # Resolved before anything ranks, `weights = run => :best` included; whether `metrics` is
    # defined is a fact about methods, so no data is needed.
    monitor = resolve_monitor(
        monitor, declared(hook_fn(hooks, :metrics, metrics), Tuple{typeof(e), Any}) !== nothing,
        eval_loss
    )
    compile_options = check_compile_options(compile_options)
    eval_weights = check_ema(ema, eval_weights, load_ema, weights)
    if checkpoint !== nothing
        warn_checkpoint_keyword()
        weights === nothing || error(
            "ReactantNitro: `checkpoint = ` is the deprecated spelling of `weights = `, and both were \
             given. Pass `weights` only."
        )
        weights, checkpoint = checkpoint, nothing
    end
    check_weights_kwargs(weights, w0; resume, restore_optimizer, strict)
    check_restore_average(restore_best, checkpointer)

    # ── before step 2: locate a checkpoint (the resume path) ───────────────────────
    # `run_dir` is the one path concept in the framework, so a checkpointer constructed without an
    # explicit `dir` adopts it here. An explicit `dir` pins it and is never overwritten.
    checkpointer isa Checkpointer && checkpointer.dir === nothing &&
        (checkpointer.dir = String(run_dir))
    # Every setup, so a checkpointer reused across handles follows the current one's `monitor`.
    checkpointer isa Checkpointer && (checkpointer.monitor = monitor)
    # The filename hook is bound here too, as a closure calling the generic function, so
    # `save_checkpoint!` never receives `e` (an object full of device leaves handed to the
    # serializer) and a revised `checkpoint_filename` takes effect on the next write.
    checkpointer isa Checkpointer && checkpointer.name === nothing &&
        (checkpointer.name = (; kwargs...) -> ReactantNitro.checkpoint_filename(e; kwargs...))
    # The default logger adopts the run directory the same way; a wrapper around it (the gate
    # extension's RecordingLogger) forwards the pin, and a user's own logger is untouched.
    logger = _adopt_logger!(logger, run_dir)

    # Weights from a file: a path, or `run => :best | :latest`, which names a record through a
    # manifest and is resolved to its path here, after the checkpointer has adopted `run_dir`, so
    # everything below (the compatibility check, `checkpoint_source`, the exported provenance) sees
    # the actual file. `other => :current` is the bare `other`, a `Nitro` source that stays in
    # `weights` and is transferred after step 7.
    weights = resolve_source(checkpointer, run_dir, weights, :weights)
    weights_file = averaged = nothing
    if weights isa AbstractString
        weights_file, weights = String(weights), nothing
    elseif weights isa AverageSource
        averaged, weights = weights, nothing
    end
    resume_file = resume_path(resume, checkpointer, run_dir)
    (weights_file !== nothing || resume_file !== nothing || averaged !== nothing) &&
        progress_phase!("loading checkpoint")
    record, source = nothing, nothing
    if weights_file !== nothing
        # `load_checkpoint` dispatches on the checkpointer, so `checkpointer = nothing` has no
        # loader and an explicit `weights = path` would otherwise load nothing and answer with
        # fresh weights.
        checkpointer === nothing && error(
            """
            ReactantNitro: `weights = $(repr(weights_file))` asks for a checkpoint to be loaded and
            `checkpointer = nothing` has no loader, since `load_checkpoint` dispatches on the
            checkpointer rather than on the path.
            Pass the checkpointer that wrote it, or leave the keyword off to take the default
            `Checkpointer`, which reads the format the framework writes. Disabling checkpointing
            is about WRITING; nothing is written by a `Nitro` that is never trained."""
        )
        record, source = load_checkpoint(checkpointer, weights_file), weights_file
        load_ema && (record = ema_as_weights(record, source))
    elseif averaged !== nothing
        record = average_records(checkpointer, averaged; field = load_ema ? :ema : :ps)
        source = describe(averaged)
    elseif resume_file !== nothing
        record, source = load_checkpoint(checkpointer, resume_file), resume_file
    end
    # Two restores, one compatibility check: `weights = path` takes the derived values from the
    # record (an evaluation process may lack the training data), `resume` recomputes them.
    weights_only = record !== nothing && (weights_file !== nothing || averaged !== nothing)

    # This run's identity in the manifest, assigned every time, even to a checkpointer object the
    # caller reuses: retention, top-K and the handle's own selection are all per run. A resume
    # continues the run whose newest record it restores and branches from anything else
    # (`resumed_run`); everything else, a weights-only start included, is a new run.
    occupied = false
    if checkpointer isa Checkpointer
        if record !== nothing && !weights_only
            id = resumed_run(checkpointer, source)
            if id.from !== nothing
                what = isempty(id.from) ? "which `$(checkpointer.dir)`'s manifest does not list" :
                    "epoch $(id.from.epoch) of $(run_label(id.from.run)), whose newest record is \
                     epoch $(id.from.newest)"
                @info "ReactantNitro: resuming from `$(source)`, $(what), so this run branches as \
                       a new run `$(id.run)`. The source run's checkpoints are kept."
            end
            checkpointer.run, checkpointer.parent = id.run, id.parent
        else
            checkpointer.run, checkpointer.parent = new_run_id(), nothing
            occupied = !isempty(run_scope(checkpointer.dir, :recent).entries)
        end
    end

    # ── 1. validate config, cheapest failures first ────────────────────────────────
    validate_config(e; accum, gradient_clip_norm, log_every_n_steps)

    # Manual mode is selected by a `train_step` method and frozen into the handle; flipping it on
    # an existing handle is reported by `fixed_config_report` rather than applied.
    manual = manual_training(e)
    manual && (grad_level2(e) || !(grad_rule(e) isa SingleGrad)) && error(
        "ReactantNitro: manual mode (`train_step` defined) supports `grad_rule(e) = SingleGrad()` \
         only, and this experiment defines another gradient rule. The closure owns its own \
         backward passes and can run them at perturbed parameters itself."
    )
    if manual && accum > 1
        error(
            """
            ReactantNitro: manual mode (`train_step` defined) does not support `accum > 1`.
            The closure is called once per optimizer step on one batch;
            accumulation is the automatic loop's mechanism, and the closure owns its own multi-batch
            work instead: loop inside `train_step` if you want several updates per call. Set
            `accum = 1`."""
        )
    end

    # ── 2. seed, before anything that draws ────────────────────────────────────────
    # The seed is restored from the record, with a warning: restoring is what makes `w0`
    # reproducible, and a silent override would make a seed sweep N identical runs.
    if record !== nothing && record.seed != seed
        @warn "ReactantNitro: restoring `seed = $(record.seed)` from the checkpoint, overriding the \
               requested `seed = $seed`. A rebuild must reproduce the same initialization: the \
               resume check verifies the decay anchor against a freshly captured `w0`."
        seed = record.seed
    end
    Random.seed!(seed)
    rng = Random.default_rng()

    # ── 3. data. `build_data` sees the PRE-conversion experiment ───────────────────
    progress_phase!("building data")
    collection = data === nothing ? hook_fn(hooks, :build_data, build_data)(e, nothing) : data
    collection isa NamedTuple || error("ReactantNitro: `build_data` must return a NAMED collection, \
        `(; train, val)` or `(; train, val, test)`, and returned a `$(typeof(collection))`. Named and \
        extensible, so `evaluate` with no `test` supplied is a clear error rather than a positional \
        mistake.")
    for name in keys(collection)
        # Through the wrapper, so the error names the loader the user wrote.
        check_data_source(prefetch_source(getproperty(collection, name)), name)
    end
    training = haskey(collection, :train)
    restore_optimizer && !training && error(
        "ReactantNitro: `restore_optimizer = true` restores a record's optimizer state for training, \
         and this handle has no `train` split, so it builds no optimizer to restore into. Drop \
         `restore_optimizer`: an evaluation or export handle takes the parameters alone."
    )
    # Said once, for a run that will write: a directory that already holds checkpoints is
    # shared from here on, and under `scope = :run` nothing of the earlier runs is rotated away.
    # Under `scope = :dir` that is not so, and `warn_retention_scope` below says what may go.
    training && occupied && checkpointer.scope === :run && @info "ReactantNitro: `$(checkpointer.dir)` already holds checkpoints \
        of $(length(manifest_runs(read_manifest(checkpointer.dir)))) earlier run(s). They are kept: \
        this is a new run, `$(checkpointer.run)`, and retention ranks and rotates its own \
        checkpoints only."

    # ── 4. derive, still pre-conversion, so it returns host values ─────────────────
    # `weights = path` restores derived values from the record, since an evaluation process may
    # lack the data `derive` reads. A record without `derived` falls back to `derive`, keeping the
    # record's `Device` values. `resume` recomputes, so the config check compares fresh values.
    progress_phase!("deriving")
    from_record = weights_only && record.derived !== nothing
    derived = from_record ? restored_graphconsts(record, e) : derive(e, collection)
    derived_keys = from_record ? Tuple(record.derived) : keys(derived)
    weights_only && (derived = merge(derived, restored_devices(record, e)))
    e = merge_derived(e, derived)

    # `GraphConst` values must hash and compare by content. Asserted before the comparison below,
    # which would otherwise print a diff whose two sides look identical. Here because `derive` has
    # merged, so derived fields are finally in the struct.
    assert_graphconst_hashable(e)

    # Here rather than between steps 1 and 2 because the field set is not final until `derive`
    # has merged.
    record === nothing || check_config_compatible(record, e, source; weights_only)

    # ── 4.5 devices, before conversion places values on the mesh ───────────────────
    progress_phase!("setting up devices")
    mesh = setup_devices(n_devs)

    # ── 5. convert Device fields. `e`'s TYPE CHANGES HERE ─────────────────────────
    progress_phase!("building model")
    e = to_device_config(e, mesh)
    ev = compile_view(e)

    # ── 6, 7. build the model, then capture w0 immediately ─────────────────────────
    model, ps, st = hook_fn(hooks, :build_model, build_model)(e, rng)
    # Parameters and layer state are replicated on a mesh; only the batch is sharded.
    ps = place_replicated(ps, mesh)
    st = place_replicated(st, mesh)
    w0_tree = deepcopy(ps)            # step 7: before any restore or step

    # Step 6's rebuild happens before the restore, in spite of being thrown away, because the
    # anchor checksum is verified against a fresh `w0` and the record's tree against its layout.
    # A partial load (`strict = false`) restores no run's layout, so the permutation and anchor
    # checks below have nothing to compare.
    partial = false
    if record !== nothing
        ps, st, partial = restore_trees(ps, st, record.ps, record.st, "the checkpoint at `$source`"; strict)
        partial && restore_optimizer && error(
            "ReactantNitro: `restore_optimizer = true` with a partial `strict = false` load: the \
             record's optimizer state follows its own leaves, not this model's. Drop one of the two."
        )
        ps, st = place_replicated(ps, mesh), place_replicated(st, mesh)
    end

    # Through host memory, so the source may live on another mesh.
    if weights !== nothing
        load_ema && weights.ema_weights === nothing && error(
            "ReactantNitro: `load_ema = true`, and the `Nitro` passed as `weights` keeps no EMA."
        )
        src = load_ema ? weights.ema_weights : weights.ps
        ps, st, _ = restore_trees(
            ps, st, src, weights.st, "`weights = Nitro($(nameof(typeof(weights.e))))`"; strict
        )
        ps, st = place_replicated(ps, mesh), place_replicated(st, mesh)
    end
    w0_tree = resolve_w0(w0, w0_tree, ps, e, mesh)

    # ── 8. the flat layout. UNCONDITIONAL, including for an evaluation Nitro ───────
    layout = build_layout(e, ps)
    anchors = decay_anchors(e, w0_tree, layout, mesh)
    checksums = anchor_checksums(anchors)

    # ── after 8: the permutation and the decay anchor, both refusals ───────────────
    if record !== nothing
        partial || check_permutation_compatible(record, layout, source)
        partial || check_anchors_compatible(record, layout, anchors, source)
        # `weights_only` continues no run, so declining the logger drops no history.
        check_logger_compatible(record, logger, source; weights_only)
    end

    # ── 10. routing, resolved against typeof(compile_view(e)) ──────────────────────
    # The first batch of `train`, else of whichever split exists, else nothing, in which case
    # routing defers to the first `predict` call. `opt_state` is declared here for manual mode.
    routing, batch_size, schema = (nothing, nothing, nothing)
    opt_state = nothing
    if !isempty(keys(collection))
        schema_split = training ? :train : first(keys(collection))
        # Through the source; the wrapper's `iterate` is a passthrough so it is the same batch.
        progress_phase!("reading first batch")
        probe = first(prefetch_source(getproperty(collection, schema_split)))
        routing = resolve_routing(ev, probe; model, ps, st, hooks)
        if training && manual
            # Manual mode builds its optimizer state here, before `batch_size_of`, because the
            # closure's router must be part of the routing the batch size is inferred from. The
            # result is normalized to device residency and asserted on every leaf's STATE.
            opt_state = setup_optimizers(e, model, ps, st, mesh)
            opt_state = to_device_leaf(opt_state; mesh)
            assert_opt_state_device(opt_state)
            # A restore constructs nothing, so it is re-normalized as the automatic path does at
            # step 9. Weights-only constructions keep a fresh optimizer unless `restore_optimizer`
            # asks for the record's, which must fit the one just built.
            if record !== nothing && (!weights_only || restore_optimizer)
                weights_only && check_optimizer_compatible(record, opt_state, source)
                weights_only || check_resume_rules(record.opt_state, opt_state, source; manual)
                opt_state = to_device_leaf(record.opt_state; mesh)
                assert_opt_state_device(opt_state)
            end
            ks = route_keys(
                declared(train_step, Tuple{typeof(ev), typeof(model), typeof(ps), typeof(opt_state), typeof(st)}),
                keys(probe), :train_step
            )
            routing = ks === nothing ? routing : merge(routing, (; train_step = Router{ks}()))
        end
        validate_batch(probe, routing)
        batch_size = batch_size_of(probe, routing)
        schema = keys(probe)
        # A legible setup error here rather than an XLA shape complaint at the first transfer.
        check_shardable_batch(batch_size, n_devs)
    end

    # ── after 10. prefetch, applied by the framework rather than requested ──────────
    #
    # Wrapped here, after every structural check has seen the collection exactly as `build_data`
    # returned it. Every split is wrapped, eval ones included (they stream through `eval_stream`).
    collection = auto_prefetch(collection)
    # Source-option checks run on the resolved pipeline, for every split: some options are only
    # wrong when a producer runs ahead, others (a training loader keeping its partial final batch)
    # are wrong regardless, and `cfg` lets the hook tell the two apart.
    for nm in keys(collection)
        split = getproperty(collection, nm)
        check_source_options(prefetch_source(split), nm, prefetch_config(split))
    end
    training && warn_no_concurrency(collection.train)

    # Here because both need the split collection and the resolved routing: a policy with no `val`
    # split, or naming a metric the experiment cannot emit, is a configuration error.
    check_monitor_emitted(monitor, collection, routing)
    training && check_monitor_needed(monitor, checkpointer, early_stop, nothing)
    early_stop = setup_early_stop(
        early_stop, record !== nothing && !weights_only ? record.early_stop : nothing, monitor
    )
    check_early_stop(early_stop, collection, routing)
    check_checkpointer(checkpointer, collection, routing)
    training && warn_keep_latest(checkpointer, resume)
    training && warn_retention_scope(checkpointer)

    # ── 9, 11. training only ───────────────────────────────────────────────────────
    # Manual mode flattens nothing: the closure owns the optimizer state, the masks and the
    # accumulator, so `()` / `nothing` is correct rather than a placeholder.
    training && progress_phase!("building optimizer")
    flat = manual ? () : flatten(ps, layout, mesh)
    resolved, total = nothing, nothing
    # Hoisted so the freeze below can see it. `()` for a no-train `Nitro` and for manual mode,
    # whose rules enter the compile key through `worlds_manual` instead.
    chains = ()
    bindings = (; fields = (), slots = (), level2 = ())
    # The automatic loop's rule type, checked again at every step; `nothing` without training.
    grad_rule_type = nothing
    # Resolved once, here: `no_decay` is a user hook, and recomputing it at `train!` would let a
    # revision take effect on a frozen handle. Training-only and skipped in manual mode.
    masks = training && !manual ? map(m -> place_replicated(m, mesh), no_decay_masks(e, ps, layout)) : nothing
    perturb = training && !manual ?
        map(m -> place_replicated(m, mesh), no_perturb_masks(e, ps, layout)) : nothing
    # ASAM's per-leaf scaling, built below once the rule is known; `nothing` for any other rule.
    adaptive = nothing
    # The EMA starts from the weights training starts from; a resume continues the record's.
    resumed = record !== nothing && !weights_only
    ema_weights = if !training || ema === nothing
        nothing
    elseif resumed && record.ema !== nothing
        place_replicated(from_host(to_host(record.ema)), mesh)
    else
        resumed && @info "ReactantNitro: the record being resumed keeps no EMA, so the average \
                          starts again from its weights."
        ema_copy(ps, mesh)
    end
    if training
        n_batches = length(collection.train)
        check_train_divisibility(n_batches, accum)
        total = max_epochs * div(n_batches, accum)
        if manual
            # `opt` schedules are path-bound into the user's `opt_state` and applied by the driver's
            # per-step rebuild; device-keyed schedules resolve as in the automatic loop.
            resolved = resolve_manual_schedules(
                e, schedules, total;
                opt_state, accessor = ReactantNitro.schedules(e)
            )
        else
            # `hp` carries every scheduled rule field from the first factory call.
            svs = ntuple(gi -> setup_schedule_values(e, schedules, layout.groups[gi]), n_groups(layout))
            opt_state = build_opt_state(e, flat, layout; svs, anchors, masks, mesh)
            # Re-normalize a RESTORED `opt_state`. Step 9's normalization applies to state the
            # framework constructed; a restore constructs nothing, and without this RAdam's `t`
            # stays host, never advances under trace, and the run silently trains at the wrong
            # point of its bias correction. A weights-only construction keeps a fresh optimizer
            # unless `restore_optimizer` asks for the record's, which must fit the one just built.
            if record !== nothing && (!weights_only || restore_optimizer)
                weights_only && check_optimizer_compatible(record, opt_state, source)
                groups = layout.groups
                weights_only || check_resume_rules(
                    NamedTuple{groups}(record.opt_state), NamedTuple{groups}(opt_state), source
                )
                opt_state = to_device_leaf(record.opt_state; mesh)
                for gi in 1:n_groups(layout)
                    assert_device_state(
                        opt_state[gi].state;
                        context = "RESTORED optimizer state for group \
                                                           $(repr(layout.groups[gi]))"
                    )
                end
            end
            chains = map(
                gi -> build_chain(e, layout.groups[gi], setup_hp(e, layout, gi, svs[gi])),
                ntuple(identity, n_groups(layout))
            )
            # `rebuild_rules` moves only the VALUES each step; the rule types, and so the `apply!`
            # methods, are these, so resolving the rule worlds here covers the whole run.
            rule0 = build_grad_rule(e, grad_setup_hp(schedules))
            rule0 isa ASAM &&
                (adaptive = map(m -> place_replicated(m, mesh), adaptive_masks(e, ps, layout)))
            grad_rule_type = typeof(rule0)
            resolved = resolve_schedules(
                e, schedules, total;
                chains, accessor = ReactantNitro.schedules(e),
                groups = layout.groups, grad_fields = schedulable_grad_fields(rule0)
            )
            bindings = schedule_bindings(e, layout, resolved, chains; anchors, masks)
            landed = check_grad_bindings(e, resolved, bindings.landed)
            bindings = merge(bindings, (; landed))
        end
        check_monitor_needed(monitor, nothing, nothing, resolved)
        follow_monitor!(resolved, monitor)
        check_plateaus(resolved, collection, routing)
        resumed && restore_plateaus!(resolved, record.schedule_state)
    end

    # ── 12. the logger, BEFORE the first compile, which can crash ──────────────────
    # Reattachment before any metric is logged, so a backend continues one history rather than
    # opening a second experiment. A resume only: a weights-only load (`weights = path`,
    # `run => :best | :latest`, `run => Average(sel)`, `load_ema`) continues no run, and
    # reattaching it would write this run's whole history into the source run's experiment.
    progress_phase!("starting logger")
    resumed && record.logger_state !== nothing && reattach!(logger, record.logger_state)
    # The preset name is logged with the config it produced, omitted when none. The resolved
    # prefetch settings are hyperparameters: `workers` derives from `-t`, and two runs of identical
    # code at different `-t` get a different partition of each epoch into accumulation groups.
    pf = training ? prefetch_config(collection.train) :
        (; device_batches = 0, host_batches = 0, workers = 0, ordered = true)
    cfg = config_params(
        e; seed, accum, max_epochs, gradient_clip_norm, check_divergence,
        prefetch_workers = pf.workers, prefetch_device_batches = pf.device_batches,
        prefetch_host_batches = pf.host_batches, prefetch_ordered = pf.ordered
    )
    log_params!(logger, preset === nothing ? cfg : merge(cfg, (; preset)))

    # `step` is restored, never derived: deriving it from `epoch` is wrong whenever steps per epoch
    # changed, and restoring it puts every stateless schedule back exactly.
    step0, epoch0 = (record === nothing || weights_only) ? (0, 0) : (record.step, record.epoch)

    # A resume into a finished run says so rather than returning instantly.
    if !weights_only && record !== nothing && record.stop_reason !== nothing &&
            (record.stop_reason !== :error && epoch0 >= max_epochs)
        @warn "ReactantNitro: the checkpoint being resumed ended at epoch $epoch0 with \
               `stop_reason = $(repr(record.stop_reason))`, and `max_epochs` is $max_epochs, so \
               `train!` will return without running an epoch. Raise `max_epochs` \
               to continue it, or pass `resume = false` to start over."
    end

    nitro = Nitro(
        e, model, ps, st, w0_tree, layout, opt_state, collection, routing, schema, mesh,
        Dict{Any, Any}(), resolved, total, batch_size, logger, nothing, checksums, preset,
        derived_keys,
        source === nothing ? nothing : String(source),
        # The training run's identity, kept because it cannot be recovered later. Provenance of
        # the weights only (export stamps it as `trained_run_id`); this handle's own identity is
        # its logger's, which a weights-only load never reattaches.
        record === nothing ? nothing : record.run_id,
        record === nothing ? nothing : record.run_url,
        String(run_dir), Int(seed), Int(accum), Int(max_epochs), gradient_clip_norm,
        check_divergence, autolog_schedules, Int(log_every_n_steps), checkpointer, early_stop,
        monitor, eval_loss,
        probe_accessors(e),
        # The compile options ride with the dispatch freeze: both are compile-cache key components
        # fixed at construction (Cache.jl `compile_cached`).
        merge(
            frozen_dispatch(e, model, ps, st, routing, chains; manual, opt_state),
            (; compile_options, grad_rule_type)
        ),
        (; masks, anchors, perturb, adaptive), bindings,
        map(zero, flat), RegisteredMonitor[], Int(step0), Int(epoch0), Starting(),
        false, nothing,
        # No metrics and no elapsed time yet, even for a restored handle.
        (;), nothing, nothing,
        weights === nothing ? nothing : weights_origin(weights),
        NamedTuple[],
        false,
        restore_best, nothing,
        record !== nothing && weights_only ? record.averaged_from : nothing,
        ema, ema_weights, eval_weights, Dict{Symbol, Any}()
    )
    training && warn_split_prefixes(watchers(nitro))
    # Two builds from one set of pieces: the text goes to `log_other!` so the record says where
    # every value bound, and the sections are what `show(nitro)` appends to the handle's display.
    # Nothing is printed here; a constructor that printed its return value would display the
    # handle twice in the REPL.
    nitro.sections = build_binding_sections(nitro)
    log_other!(logger, "binding_report", build_binding_report(nitro))
    run_ref === nothing || (run_ref[] = nitro)
    # Adopted here as well as at `train!` (idempotent), because a handle that is only validated,
    # predicted from or rendered never reaches `train!`, and its eval compile is what a watchdog
    # most needs to hear about.
    adopt_monitors!(nitro)
    # No `Repl` here: a constructor that reported itself idle would hand the card back between the
    # build and the first verb. `Starting` was declared at the top of `Nitro`.
    return nitro
end

"""
    ReactantNitro.check_weights_kwargs(weights, w0; resume, restore_optimizer = false, strict = true) -> nothing

The weight-source keywords, validated before anything is built. `weights` and `resume` are each a
checkpoint source ([`check_source`](@ref)); `weights` may also be a `Nitro` and `resume` also
`false` or `:auto`. At most one of the two may be given.
`restore_optimizer` needs a checkpoint record in `weights`, a path or `run => :best | :latest`,
and is meaningless with `resume`, which always restores the optimizer. `w0` is `:build_model`,
`:weights`, or a parameter tree, and `:weights` needs a `weights` to point at. `strict = false`
needs a `weights` too: a resume continues one run, which always matches.
"""
function check_weights_kwargs(weights, w0; resume, restore_optimizer::Bool = false, strict::Bool = true)
    check_source(weights, :weights)
    check_source(resume, :resume)
    resuming = resume !== false && resume !== nothing
    weights !== nothing && resuming && error(
        "ReactantNitro: `weights = ` names where the initial parameters come from, and `resume` \
         names a checkpoint to continue training from, weights and all. Two sources for one set \
         of weights; pass one. `resume` also restores the optimizer state and the step, which \
         `weights` never does."
    )
    strict || weights !== nothing || error(
        "ReactantNitro: `strict = false` loads a `weights` source partially, and \
         $(resuming ? "`resume` continues a run, whose checkpoint always matches it" : "no `weights` was given"). \
         Drop `strict`$(resuming ? ", or start a new run with `weights = <source>, strict = false`" : "")."
    )
    if restore_optimizer
        resuming && error(
            "ReactantNitro: `restore_optimizer = true` is meaningless with `resume`: a resume always \
             restores the optimizer state, together with the step, epoch and schedule position. \
             Drop `restore_optimizer`, or use `weights = <source>, restore_optimizer = true` for a \
             record's parameters and optimizer state under a fresh schedule."
        )
        weights isa Pair && last(weights) isa Average && error(
            "ReactantNitro: `restore_optimizer = true` with `weights = $(source_repr(weights))`: \
             averaged parameters carry no optimizer state. Drop `restore_optimizer`."
        )
        record = weights isa AbstractString ||
            (weights isa Pair && source_sugar(last(weights)) in (:best, :latest))
        record || error(
            "ReactantNitro: `restore_optimizer = true` restores the optimizer state of a checkpoint \
             RECORD, so it needs `weights` to name one: a path, or `run => :best | :latest` \
             (`:latest => :best`, `\"<run id>\" => :best`, `:all => :best`, `other => :best`). It \
             was given $(weights === nothing ? "no `weights`" : "`weights = " * source_repr(weights) * "`"), \
             which carries no optimizer state; restoring a live handle's optimizer state is not \
             supported yet."
        )
    end
    w0 === :build_model || w0 === :weights || w0 isa NamedTuple || error(
        "ReactantNitro: `w0` is `:build_model` (the freshly initialized parameters, the default), \
         `:weights` (the parameters taken through `weights = `), or a parameter tree to anchor \
         `decay_anchor = :w0` groups to; got `$(repr(w0))`."
    )
    w0 === :weights && weights === nothing && error(
        "ReactantNitro: `w0 = :weights` anchors to the parameters taken through `weights = `, and no \
         `weights = ` was given."
    )
    return nothing
end

# `restore_best = Average(sel)` reads the run's own manifest, so the checkpointer must keep `sel`.
function check_restore_average(rb, ckpt)
    rb isa Bool && return nothing
    rb isa Average || error(
        "ReactantNitro: `restore_best` is `true`, `false`, or an `Average` of the run's own \
         checkpoints (`restore_best = Average(Last(10))`); got a `$(typeof(rb))`."
    )
    ckpt isa Checkpointer || error(
        "ReactantNitro: `restore_best = $(rb)` averages this run's checkpoints, and \
         $(ckpt === nothing ? "`checkpointer = nothing` writes none" : "a `$(typeof(ckpt))` records no manifest")."
    )
    need = rb.sel isa Best && rb.sel.among !== nothing ? rb.sel.among : rb.sel
    covers(ckpt.keep, rb.sel) === false && error(
        "ReactantNitro: `restore_best = $(rb)`, and the checkpointer keeps \
         $(join(map(repr, ckpt.keep), ", ")), which cannot hold everything `$(rb.sel)` picks. \
         Keep it: `Checkpointer(; keep = (Best(3), $(need)))`."
    )
    return nothing
end

# How a source is named in a message: the handle as `other`, everything else as written.
source_repr(src::Pair) = _source_side(first(src)) * " => " * repr(last(src))
source_repr(src) = _source_side(src)
_source_side(::Nitro) = "other"
_source_side(x) = repr(x)

# The grammar, once, for the messages that teach it.
const SOURCE_FORMS = "a checkpoint path, or `run => checkpoint`: the run is `:latest` (the most \
    recent run in `run_dir`), a run id string (`runs(run_dir)` lists them), `:all` (every run, \
    with `:best`) or another `Nitro` (its own run), and the checkpoint is `:best` or `Best(1)` (the \
    best by the checkpointer's current metric), `:latest` or `Last(1)` (the run's latest record), \
    for `weights` an `Average` of several (`Average(Last(10))`) or, for a `Nitro`, `:current` (its \
    parameters now, in memory)"

# `Best(1)` and `Last(1)` name the same record as `:best` and `:latest`.
source_sugar(w) = w isa Best && w.k == 1 && w.among === nothing ? :best :
    w isa Last && w.n == 1 ? :latest : w

"""
    ReactantNitro.check_source(src, kw) -> nothing

The shape of a checkpoint source, checked before anything is built, for `kw` in `:weights` and
`:resume`: `nothing`, a path, or `run => checkpoint`. The run is `:latest`, `:all`, a run id, or a
`Nitro`; the checkpoint is `:best`, `:latest`, or `:current` (a `Nitro`'s in-memory state).
`weights` also takes a bare `Nitro` (the same as `other => :current`), and `resume` takes `false`
and `:auto`. Refused with the form to use instead: bare `:best` and `:latest` (no run named),
`:all => :latest` (that is `:latest => :latest`), `:current` without a `Nitro`, and for `resume` a
bare `Nitro` and `other => :current`, a continuation from memory, which is not supported yet.
"""
function check_source(src, kw::Symbol)
    (src === nothing || src isa AbstractString) && return nothing
    kw === :resume && (src === false || src === :auto) && return nothing
    if src isa Symbol && src in (:best, :latest)
        error(
            "ReactantNitro: `$(kw) = :$(src)` names a checkpoint and not the run it belongs to. Use \
             `$(kw) = :latest => :$(src)` for the most recent run in `run_dir`, `$(kw) = \"<run \
             id>\" => :$(src)` for another (`runs(run_dir)` lists them)$(src === :best ? ", or \
             `$(kw) = :all => :best` for the best across every run" : "")."
        )
    end
    if src isa Nitro
        kw === :weights && return nothing
        error(
            "ReactantNitro: `resume = other` would continue from another handle's in-memory state, \
             optimizer and step included, and that is not supported yet. For its parameters alone \
             pass `weights = other` (a warm start with a fresh optimizer); to continue its run from \
             a record pass `resume = other => :latest` or `resume = other => :best`."
        )
    end
    takes = kw === :weights ?
        "`weights` takes $(SOURCE_FORMS); or a bare `Nitro`, the same as `other => :current`" :
        "`resume` takes `false` (the default, a fresh start), `:auto` (the same as `:latest => \
         :latest`, starting fresh when there is nothing to resume), $(SOURCE_FORMS)"
    src isa Pair || error("ReactantNitro: $(takes). Got `$(repr(src))`.")
    run, which = src
    (run isa Union{Nitro, AbstractString} || run === :latest || run === :all) || error(
        "ReactantNitro: `$(kw) = $(source_repr(src))` names no run: $(repr(run)) is not `:latest`, \
         `:all`, a run id string or a `Nitro`. $(takes)."
    )
    which = source_sugar(which)
    if which isa Average
        kw === :resume && error(
            "ReactantNitro: `resume = $(source_repr(src))`: a resume continues one record, optimizer \
             and step included, and an average has neither. Use `weights = $(source_repr(src))` for \
             the averaged parameters with a fresh optimizer."
        )
        run === :all && error(
            "ReactantNitro: `$(kw) = $(source_repr(src))` averages across every run in the \
             directory. Averaging across runs (model soups) is planned and not supported yet: it \
             needs a shared initialization and a layout check across runs. Name one run."
        )
        return nothing
    end
    which isa Selector && error(
        "ReactantNitro: `$(kw) = $(source_repr(src))`: `$(which)` may pick several checkpoints, \
         and a source names one record. Average them, `$(kw) = $(repr(run)) => \
         Average($(which))`, or pick one with `Best(1)` or `Last(1)`."
    )
    which in (:best, :latest, :current) || error(
        "ReactantNitro: `$(kw) = $(source_repr(src))` names no checkpoint of the run: \
         $(repr(which)) is not `:best`, `:latest` or `:current`. $(takes)."
    )
    if which === :current
        run isa Nitro || error(
            "ReactantNitro: `$(kw) = $(source_repr(src))`: `:current` is a live handle's parameters \
             in memory, so it needs a `Nitro` on the left (`weights = other => :current`). A run in \
             `run_dir` has records, `:best` and `:latest`."
        )
        kw === :resume && error(
            "ReactantNitro: `resume = other => :current` would continue from another handle's \
             in-memory state, optimizer and step included, and that is not supported yet. For its \
             parameters alone pass `weights = other` (a warm start with a fresh optimizer); to \
             continue its run from a record pass `resume = other => :latest` or `resume = other => \
             :best`."
        )
    end
    (run === :all && which === :latest) && error(
        "ReactantNitro: `$(kw) = :all => :latest` would be the newest record across every run, \
         which is the most recent run's newest: use `$(kw) = :latest => :latest`."
    )
    return nothing
end

"""
    ReactantNitro.resolve_source(ckpt, run_dir, src, kw) -> path, `Nitro`, or nothing

The one resolver for a `weights` or `resume` source that [`check_source`](@ref) accepted: a path
is itself, a `Nitro` and `other => :current` are the handle (the in-memory warm start), and every
other `run => checkpoint` names a record, resolved to its file through the manifest by
[`resolve_checkpoint`](@ref). `run` is `:latest`, `:all` or a run id of `run_dir` read by this
run's checkpointer, whose current metric decides `:best`; `other::Nitro` is that handle's own run,
read in its own run directory through its own checkpointer, whatever else has written there since.
Raises when a record cannot be found, rather than falling back to fresh weights.
`resume = :auto` is resolved by [`resume_path`](@ref), not here.
"""
function resolve_source(ckpt, run_dir, src, kw::Symbol)
    src === nothing && return nothing
    src isa AbstractString && return String(src)
    src isa Nitro && return src
    run, which = src
    which = source_sugar(which)
    which === :current && return run
    what = "`$(kw) = $(source_repr(src))`"
    which isa Average && return resolve_average_source(ckpt, run_dir, run, which; what)
    run isa Nitro || return resolve_checkpoint(ckpt, run_dir, run, which; what).path
    ck = run.checkpointer
    has = ck === nothing ? "`checkpointer = nothing`" : "a `$(typeof(ck))`"
    ck isa Checkpointer || error(
        "ReactantNitro: $(what) names one of `other`'s checkpoint records, and `other` has no \
         checkpointer whose manifest can be read ($(has)), so there is no record to name. \
         `weights = other` takes its parameters from memory."
    )
    return resolve_checkpoint(ck, run.run_dir, run_key(ck.run), which; what).path
end

# An `Average` source: the run's own checkpointer for another handle, which also lets setup check
# its `keep` can supply the selection before reading the manifest.
function resolve_average_source(ckpt, run_dir, run, avg; what)
    if run isa Nitro
        ck = run.checkpointer
        ck isa Checkpointer || error(
            "ReactantNitro: $(what) averages `other`'s checkpoint records, and `other` has no \
             `Checkpointer` whose manifest can be read."
        )
        need = avg.sel isa Best && avg.sel.among !== nothing ? avg.sel.among : avg.sel
        covers(ck.keep, avg.sel) === false && error(
            "ReactantNitro: $(what): `other`'s checkpointer keeps \
             $(join(map(repr, ck.keep), ", ")), which cannot hold everything `$(avg.sel)` \
             picks. Keep it while training, for example \
             `Checkpointer(; keep = (Best(3), $(need)))`."
        )
        return resolve_average(ck, run.run_dir, run_key(ck.run), avg; what)
    end
    has = ckpt === nothing ? "`checkpointer = nothing` has none" : "a `$(typeof(ckpt))` records none"
    ckpt isa Checkpointer || error(
        "ReactantNitro: $(what) is looked up through the checkpointer's manifest, and $(has). \
         Leave `checkpointer` at its default to read the run directory the framework writes."
    )
    return resolve_average(ckpt, run_dir, run, avg; what)
end

"""
    ReactantNitro.resume_path(resume, ckpt, run_dir) -> path or nothing

The checkpoint `resume` names, or `nothing` for a fresh start. `false` (and `nothing`) resume
nothing; a path is itself; `run => :latest | :best` is resolved by [`resolve_source`](@ref).
`:auto` is exactly `:latest => :latest`, the newest record of the directory's most recent run,
announced with an `@info` naming the run and epoch it continues, except that a directory with
nothing to resume in it is a fresh run with a `@warn` rather than an error, so `:auto` can stay
set in a script that both starts and restarts runs. `resumed_run` decides which run the resumed
handle joins.
"""
function resume_path(resume, ckpt, run_dir)
    (resume === false || resume === nothing) && return nothing
    resume === :auto || return resolve_source(ckpt, run_dir, resume, :resume)
    if ckpt isa Checkpointer
        dir = lookup_dir(ckpt, run_dir)
        if isempty(isdir(dir) ? read_manifest(dir) : ManifestEntry[])
            @warn "ReactantNitro: `resume = :auto` found nothing to resume in `$(dir)`, so this \
                   handle starts a fresh run. `resume = :latest => :latest` raises instead where \
                   there is nothing to resume."
            return nothing
        end
        found = resolve_checkpoint(ckpt, run_dir, :latest, :latest; what = "`resume = :auto`")
        @info "ReactantNitro: `resume = :auto`: continuing `:latest => :latest`, \
               $(run_label(found.run)), epoch $(found.epoch), from `$(found.path)`."
        return found.path
    end
    # `checkpointer = nothing` reads nothing; a checkpointer of the user's own answers through its
    # own `find_latest` method.
    found = find_latest(ckpt, run_dir)
    if found === nothing
        @warn "ReactantNitro: `resume = :auto` found nothing to resume in `$(run_dir)`$(ckpt === nothing ? " (`checkpointer = nothing` reads no manifest)" : ""), \
               so this handle starts a fresh run."
    else
        @info "ReactantNitro: `resume = :auto`: continuing from `$(found)`."
    end
    return found
end

"""
    ReactantNitro.warn_checkpoint_keyword() -> nothing

The deprecation notice for `Nitro(...; checkpoint = path)`, logged once per session.
"""
function warn_checkpoint_keyword()
    @warn "ReactantNitro: `Nitro(...; checkpoint = path)` is deprecated and will be removed in \
           a later release. Use `weights = path`, which loads the same parameters, or `weights = :latest => \
           :best` / `weights = :latest => :latest` for a checkpoint of `run_dir`." maxlog = 1
    return nothing
end

# What `show` and the export provenance say about a warm start. Taken at construction, since the
# source handle may train on afterwards.
weights_origin(src::Nitro) = (;
    experiment = nameof(typeof(src.e)), epoch = src.epoch, step = src.step,
    run_dir = src.run_dir,
)

# The shared diff: two permutations compared on keypath and size, and `msg(diff)` composes the
# error around the lines. Six lines then an ellipsis, as the resume check prints.
function _check_tree_fits(msg, was, now)
    same = length(was) == length(now) &&
        all(a.keypath == b.keypath && a.size == b.size for (a, b) in zip(was, now))
    same && return nothing
    diff = String[]
    length(was) == length(now) || push!(
        diff, "  the source has $(length(was)) parameter leaves and this model has $(length(now))"
    )
    for (a, b) in zip(was, now)
        (a.keypath == b.keypath && a.size == b.size) && continue
        push!(diff, "  $(a.keypath) size $(a.size) -> $(b.keypath) size $(b.size)")
        length(diff) >= 6 && (push!(diff, "  ..."); break)
    end
    error(msg(join(diff, "\n")))
end

"""
    ReactantNitro.resolve_w0(w0, fresh, ps, e, mesh) -> tree

The anchor `decay_anchor = :w0` groups decay toward, per the `w0` keyword: `fresh` is step 7's
capture, `ps` the parameters after any transfer, and a tree is placed and checked against `ps`.
"""
function resolve_w0(w0, fresh, ps, e, mesh)
    w0 === :build_model && return fresh
    w0 === :weights && return deepcopy(ps)
    tree = place_replicated(from_host(to_host(w0)), mesh)
    _check_tree_fits(build_layout(e, tree).permutation, build_layout(e, ps).permutation) do diff
        """
        ReactantNitro: the `w0 = ` tree does not match this model's parameters:
        $diff
        A `:w0` anchor is subtracted leaf for leaf, so the tree must agree with `ps` on every
        keypath and size."""
    end
    return tree
end

"""
    ReactantNitro.warn_no_concurrency(train_split) -> nothing

One `@warn` at setup when the training split resolved to no host-side concurrency, naming what to
implement, since a single producer can starve the device with no other sign.

It warns rather than raises: a single producer trains correctly, some sources cannot be indexed,
and `NoPrefetch` is a legitimate choice. `:fanout`, `:fanout_unordered`, `:delegated` (the source
parallelizes itself) and `:materialized` (a `Vector` of already-built batches, so no host work to
spread) say nothing.
"""
function warn_no_concurrency(train_split)
    cfg = prefetch_config(train_split)
    src = prefetch_source(train_split)
    if cfg.path === :single_no_trait
        @warn """
        ReactantNitro: the `train` split runs ONE producer task and leaves \
        $(prefetch_workers(train_split)) workers idle, because `$(typeof(src))` implements \
        neither half of the index-addressable trait. Buffering is lookahead, not concurrency: a \
        slow producer starves the device at any `device_batches`; watch `data_wait_frac`. \
        Implement BOTH `ReactantNitro.batch_at(src, i)` (`i` is a BATCH index) and \
        `ReactantNitro.begin_epoch!(src)`."""
    elseif cfg.path === :inline
        @warn """
        ReactantNitro: the `train` split is `NoPrefetch`, so its host data path runs inline on the \
        training task and overlaps nothing; watch `data_wait_frac` to see what it costs."""
    elseif cfg.path === :single
        @warn """
        ReactantNitro: the `train` split runs ONE producer task because `workers = 1` was \
        requested; watch `data_wait_frac`."""
    end
    return nothing
end

const DRIVER_ONLY_FIELDS = (
    :seed, :max_epochs, :run_dir, :n_devs, :logger, :checkpointer,
    :early_stop, :monitor, :eval_loss, :check_divergence, :autolog_schedules, :log_every_n_steps,
)

"""
    ReactantNitro.check_driver_fields(e) -> nothing

A driver-only value (`seed`, `max_epochs`, `run_dir`, ...) declared as a `GraphConst` field is a
setup error. A `GraphConst` bakes as a trace-time constant and enters the compile cache key, so a
`GraphConst` `seed` would recompile per seed and a seed sweep could not share one program. Leave
these fields unmarked, which makes them [`Host`](@ref). `accum` and `gradient_clip_norm` do bake
and are not checked.
"""
function check_driver_fields(e)
    T = typeof(e)
    df, hf = device_fields(T), host_fields(T)
    offenders = [
        f for f in fieldnames(T)
            if f in DRIVER_ONLY_FIELDS && !(f in df) && !(f in hf)
    ]
    isempty(offenders) && return nothing
    error(
        """
        ReactantNitro: $(join(("`$f`" for f in offenders), ", ")) $(
            length(offenders) == 1 ?
                "is declared as a GraphConst field" : "are declared as GraphConst fields"
        ) on $(nameof(T)), and
        $(length(offenders) == 1 ? "it is" : "they are") driver-only.
        A GraphConst field BAKES as a trace-time constant and enters the compile cache key, so
        every distinct value compiles a fresh program. For `seed` that is precisely what the
        seeding rule rules out: a seed sweep is meant to share one compiled program, and a
        `GraphConst` `seed` field recompiles per seed.
        Leave $(length(offenders) == 1 ? "it" : "them") unmarked: an unmarked field is `Host` by
        default, which is what that category is for, or write the marker explicitly as
        $(join(("$f::Host{...}" for f in offenders), ", "))."""
    )
end

"""
    ReactantNitro.config_params(e; kwargs...) -> NamedTuple

The flat hyperparameter table setup step 12 logs: the experiment's configured values plus the run
keywords that are hyperparameters (`seed`, `accum`, ...). It logs values rather than declared
defaults, which would be the same for every run of a sweep.

`Device` fields are read back to host numbers; anything not scalar-ish is logged as a descriptor
rather than splatted into the flat table; `Host` fields are included only when scalar-ish, because
a `Host` field may be a materialized dataset.
"""
function config_params(e; kwargs...)
    T = typeof(e)
    hf = host_fields(T)
    names, vals = Symbol[], Any[]
    for f in fieldnames(T)
        v = param_value(getfield(e, f))
        (f in hf && !(v isa Union{Number, Symbol, AbstractString, Bool})) && continue
        push!(names, f)
        push!(vals, v)
    end
    return merge(NamedTuple{Tuple(names)}(Tuple(vals)), NamedTuple(kwargs))
end

param_value(x::Reactant.RNumber) = Reactant.to_number(x)
param_value(x::Union{Number, Symbol, AbstractString, Bool}) = x
param_value(x::AbstractArray) = string(nameof(typeof(x)), size(x))
param_value(x::StrippedHost) = x
param_value(x) = string(nameof(typeof(x)))

"""
    ReactantNitro.default_run_dir(e) -> String

`joinpath("runs", string(nameof(typeof(e))))`, relative to the working directory: the default
[`run_dir`](@ref). Checkpoints, the manifest and `resume = :auto` all resolve against the run
directory.
"""
default_run_dir(e) = joinpath("runs", string(nameof(typeof(e))))

"""
    ReactantNitro.decay_anchors(e, w0, layout, mesh = nothing) -> NTuple{G} or nothing

The per-group decay anchor as a flat device slice, or `nothing` for a group decaying toward zero.
`nothing` is type-level, so a `:zero` group's chain emits no subtraction and carries no buffer.
`w0` is the parameters as `build_model` returned them at step 7.
"""
function decay_anchors(e, w0, layout::FlatLayout{G}, mesh = nothing) where {G}
    any(g -> decay_anchor(e, Val(g)) !== :zero, layout.groups) || return nothing
    flat_w0 = flatten(w0, layout, mesh)
    return ntuple(Val(G)) do gi
        a = decay_anchor(e, Val(layout.groups[gi]))
        a === :zero ? nothing :
            a === :w0 ? flat_w0[gi] :
            a isa AbstractArray ? place_replicated(a, mesh) :
            error("ReactantNitro: `decay_anchor(e, Val($(repr(layout.groups[gi]))))` returned \
               `$(repr(a))`. It accepts `:zero`, `:w0`, or an explicit array aligned with that \
               group's slice.")
    end
end

"""
    ReactantNitro.check_compile_options(opts) -> NamedTuple

Validate the `compile_options` keyword of [`Nitro`](@ref). It is normalized to the keywords every
program's `Reactant.Compiler.compile` call receives: either a `NamedTuple` of Reactant's compile keywords
(`optimize`, `cudnn_hlo_optimize`, `transpose_propagate`, `xla_debug_options`, ...) or a
`Reactant.CompileOptions`, which becomes `(; compile_options = opts)`. The keywords are exactly
those `Reactant.Compiler.compile` accepts; the remaining `CompileOptions` fields (the pass switches)
need a `CompileOptions` value.

```julia
Nitro(e; compile_options = (; xla_debug_options = (; xla_gpu_exhaustive_tiling_search = true)))
Nitro(e; compile_options = (; cudnn_hlo_optimize = true, transpose_propagate = :down))
Nitro(e; compile_options = Reactant.CompileOptions(; disable_slice_to_batch_passes = false))
```

An unknown keyword is refused here rather than minutes later at the first compile, as is an
unknown field of `xla_debug_options`, `xla_executable_build_options` or `xla_compile_options`. So is
`donated_args` other than `:auto`: the gradient accumulator and the parameters are written in place
and must be donated, or every superseded buffer waits for the GC.
"""
function check_compile_options(opts)
    if opts isa Reactant.CompileOptions
        opts.donated_args === :auto || _refuse_donation(opts.donated_args)
        _check_xla_fields(opts)
        return (; compile_options = opts)
    end
    opts isa NamedTuple || error(
        "ReactantNitro: `compile_options` is a NamedTuple of Reactant's compile keywords or a \
         `Reactant.CompileOptions`, not a `$(typeof(opts))`."
    )
    # Exactly the keywords `Reactant.Compiler.compile` takes; anything else would fall through to
    # an inner call and fail at the first compile. The rest of `CompileOptions` (the pass switches
    # such as `disable_slice_to_batch_passes`) is reachable only through a `CompileOptions` value.
    known = _reactant_compile_keywords()
    unknown = [k for k in keys(opts) if k ∉ known]
    isempty(unknown) || error(
        "ReactantNitro: `compile_options` keyword(s) $(join(unknown, ", ")) are not keywords of \
         `Reactant.Compiler.compile`, which takes: $(join(sort(collect(known)), ", ")). Other \
         `Reactant.CompileOptions` fields are set by passing a `Reactant.CompileOptions(; ...)` \
         as `compile_options`, or as its `compile_options` keyword."
    )
    get(opts, :donated_args, :auto) === :auto || _refuse_donation(opts.donated_args)
    co = get(opts, :compile_options, nothing)
    co === nothing || co.donated_args === :auto || _refuse_donation(co.donated_args)
    _check_xla_fields(opts)
    co === nothing || _check_xla_fields(co)
    return opts
end

# Reactant copies these onto XLA protos field by field at the first compile; checked here instead.
const _XLA_PROTOS = (
    xla_debug_options = :DebugOptions,
    xla_executable_build_options = :ExecutableBuildOptionsProto,
    xla_compile_options = :CompileOptionsProto,
)

function _check_xla_fields(opts)
    for (kw, proto) in pairs(_XLA_PROTOS)
        hasproperty(opts, kw) || continue
        known = fieldnames(getfield(Reactant.Proto.xla, proto))
        unknown = [k for k in keys(getproperty(opts, kw)) if k ∉ known]
        isempty(unknown) || error(
            "ReactantNitro: `compile_options.$kw` field(s) $(join(unknown, ", ")) are not fields \
             of XLA's `$proto`."
        )
    end
    return nothing
end

_reactant_compile_keywords() = Tuple(
    k for k in
        Base.kwarg_decl(only(methods(Reactant.Compiler.__get_compile_options_and_kwargs)))
        if !endswith(String(k), "...")
)

_refuse_donation(d) = error(
    "ReactantNitro: `compile_options` sets `donated_args = $(repr(d))`. The gradient accumulator and \
     the parameters are written in place and rely on `:auto` donation; without it every superseded \
     buffer stays allocated until a GC collection, which exhausts device memory under a data source \
     that allocates little on the host."
)

"""
    ReactantNitro.validate_config(e; kwargs...) -> nothing

Setup step 1, the cheapest checks, run before anything is built: `accum >= 1`,
`log_every_n_steps >= 1`, no driver-only field marked `GraphConst` (`check_driver_fields`),
`learning_rate(e) != 0`, a real `gradient_clip_norm`, and both [`metrics_residency`](@ref) values.
"""
function validate_config(e; accum = 1, gradient_clip_norm = 0.0f0, log_every_n_steps = 1)
    accum >= 1 || error("ReactantNitro: `accum` must be at least 1, and is $accum.")
    log_every_n_steps >= 1 ||
        error("ReactantNitro: `log_every_n_steps` must be at least 1, and is $log_every_n_steps.")
    check_driver_fields(e)
    lr = learning_rate(e)
    iszero(lr) && error(
        """
        ReactantNitro: `learning_rate(e)` is 0, which is a setup error. Per-group accessors
        define RATIOS against it, so a zero base makes every group's ratio undefined."""
    )
    gradient_clip_norm isa Real || error("ReactantNitro: `gradient_clip_norm` must be a real host \
        number and is a `$(typeof(gradient_clip_norm))`. It is a TRACE-TIME HOST CONSTANT, not a \
        `Device` and not schedulable.")
    # Both residency hooks here: a typo would otherwise silently select the default.
    check_residency(e, :metrics)
    check_residency(e, :train_metrics)
    return nothing
end

"""
    Nitro(E::Type, preset::Symbol; kwargs...) -> Nitro

Build the experiment from [`from_preset`](@ref)`(E, preset)` and record which named recipe the run
claimed, so the name reaches the checkpoint record and `log_params!`.

```julia
n = Nitro(MyExp, :baseline; max_epochs = 40, aug_rotate_deg = 9.0)
#                              ^ run keyword    ^ field, so it overrides the recipe
```

Keywords are split by one rule: a `Nitro` keyword goes to `Nitro`, and anything else must be a
field of `E` and goes to the recipe. A name that is both, such as `max_epochs` or `seed`, is the run
keyword. A name that is neither is an error listing both sets. `data` is refused in this form,
since the collection would come from a different instance than the one built here; use the longer
spelling below.

This is shorthand for `Nitro(from_preset(MyExp, :baseline; ...); preset = :baseline)`, which still
works but names the preset twice, and nothing checks that the two agree.
"""
function Nitro(E::Type, preset::Symbol; kwargs...)
    nitro_kw, field_kw = _split_preset_kwargs(E, preset, kwargs)
    return Nitro(from_preset(E, preset; field_kw...); preset, nitro_kw...)
end

"""
    ReactantNitro._split_preset_kwargs(E, preset, kwargs) -> (nitro_kw, field_kw)

The preset keyword routing, separate so it is testable without constructing a `Nitro`. A `Nitro`
keyword goes to `Nitro`, and anything else must be a field of `E` and goes to the recipe; a name
that is both goes to `Nitro`. `preset` as a keyword and `data` are refused.
"""
function _split_preset_kwargs(E::Type, preset::Symbol, kwargs)
    nkw, fields = _nitro_keywords(), fieldnames(E)
    nitro_kw, field_kw = Pair{Symbol, Any}[], Pair{Symbol, Any}[]
    saw_data = false
    for (k, v) in pairs(kwargs)
        k === :preset && error(
            "ReactantNitro: `preset` is given positionally to `Nitro(E, name)`, so passing it \
             again as a keyword would be two answers to one question."
        )
        if k === :data
            # Deferred past the loop so the error's suggested `from_preset` call carries every
            # field override.
            saw_data = true
        elseif k in nkw
            push!(nitro_kw, k => v)          # a run keyword, even when it is also a field
        elseif k in fields
            push!(field_kw, k => v)          # a field, so the recipe carries it
        else
            error(
                """
                ReactantNitro: `$k` is neither a `Nitro` keyword nor a field of $(nameof(E)).
                `Nitro` keywords: $(join(map(string, nkw), ", ")).
                $(nameof(E))'s fields: $(join(map(string, fields), ", "))."""
            )
        end
    end
    saw_data && _refuse_data(E, preset, field_kw)
    return nitro_kw, field_kw
end

# Refused because it silently trains on the wrong thing: `data` skips `build_data`, but this form
# builds `e` itself, so the caller's collection came from a different instance and anything
# `build_data` populates on the experiment stays empty for `derive` to read. (`weights`,
# `resume` and `run_ref` skip nothing and are not refused.) The suggestion carries the field
# overrides, since a copy-pasteable fix that dropped them would build the wrong model.
@noinline function _refuse_data(E::Type, preset::Symbol, field_kw)
    ov = isempty(field_kw) ? "" :
        "; " * join(("$k = $(_short_repr(v))" for (k, v) in field_kw), ", ")
    return error(
        """
        ReactantNitro: `Nitro(E, preset; data = ...)` is refused.

        Supplying `data` skips `build_data` at setup step 3, but this form builds the experiment for
        you, so your collection came from a DIFFERENT instance than the one being constructed.
        Anything `build_data` populates on the experiment stays empty here, and `derive` reads it
        without complaining.

        If you are supplying the data you own the experiment, so build it explicitly:

            Nitro(from_preset($(nameof(E)), $(repr(preset))$ov); data = ..., preset = $(repr(preset)))

        which is the one place the two-name form is the right spelling rather than a leftover."""
    )
end

# A field override may be an array, and a suggestion is useless as a screenful.
_short_repr(v) = (s = repr(v); length(s) <= 40 ? s : "<$(nameof(typeof(v)))>")

# Derived from the constructor's own declaration rather than a literal list that could go stale.
# Read off `_build_nitro`, not `Nitro`: the public wrapper's declaration is a bare keyword sink,
# and while this pointed at it every preset keyword was classified as unknown. The sink check is
# what catches the body being split out from under this a second time.
function _nitro_keywords()
    kw = Base.kwarg_decl(which(_build_nitro, Tuple{Any}))
    has_sink(kw) && error(
        "ReactantNitro: `_nitro_keywords` resolved to a method whose declaration is a keyword sink, \
         so the preset keyword routing has no names to route by. It must name the method \
         that DECLARES the run keywords, which is `_build_nitro`, not a wrapper forwarding them."
    )
    return kw
end

"""
    ReactantNitro.setup_devices(n_devs) -> mesh

Setup step 4.5: a 1-D `Reactant.Sharding.Mesh` with a single `:data` axis over the requested local
devices, sharding the batch along it and replicating everything else (see
[`place_replicated`](@ref) and [`place_batch`](@ref)). `n_devs == 1` skips the mesh entirely, since
a one-device mesh is a no-op Reactant warns about.

The scope is one node and one process with one or more devices: XLA partitions one compiled
program over the mesh, which does not compose with MPI or NCCL. `n_devs` counts visible devices, so
`CUDA_VISIBLE_DEVICES` is the way to restrict a run, and asking for more than are visible is an
error.
"""
function setup_devices(n_devs::Integer)
    n_devs >= 1 || error("ReactantNitro: `n_devs` must be at least 1, and is $n_devs.")
    n_devs == 1 && return nothing            # one device skips the mesh entirely
    devs = Reactant.devices()
    n_devs <= length(devs) || error(
        """
        ReactantNitro: `n_devs = $n_devs` but Reactant sees $(length(devs)) device(s).
        `n_devs` counts LOCAL, VISIBLE devices and the default is all of them, so this is either a
        hand-set value that is too large or a `CUDA_VISIBLE_DEVICES` narrower than you meant.
        Note the backend matters: with no GPU visible, Reactant reports a single CPU device."""
    )
    return Reactant.Sharding.Mesh(reshape(collect(devs)[1:n_devs], n_devs), (:data,))
end

# ── Process-level accelerator configuration ────────────────────────────────────────────
#
# One code path for choosing the session's accelerator: a REPL calls `setup_devices!`, the Kaimon
# tool `nitro_setup` wraps the same function. It writes `_PINNED_N_DEVS` (Interface.jl).

"""
    ReactantNitro.setup_devices!(; backend = nothing, n_devs = nothing) -> NamedTuple

Configure this process's accelerator for every subsequent run and report what is in effect, as
`(; backend, visible, n_devs, pinned)`. The Kaimon tool `nitro_setup` is exactly this function.

Optional: a session that never calls it runs on Reactant's default backend with `n_devs` equal to
every visible device. `backend` passes through to `Reactant.set_default_backend` (`"cpu"`,
`"gpu"`, `"cuda"`, `"rocm"`, `"tpu"`). `n_devs` pins the device count for the process, validated
against the visible devices; the pin beats an experiment's declared `n_devs`, and an explicit
`n_devs` keyword on `Nitro` still wins for that one run.

The XLA client is initialized once per process and `n_devs` only takes a prefix of the visible
devices, so to choose which GPUs a session sees, set `CUDA_VISIBLE_DEVICES` before starting the
process. The batch size is global and is split across the mesh, so adding devices buys throughput
without changing the effective batch. Called with no arguments, this only reports.

```julia
ReactantNitro.setup_devices!()                      # report
ReactantNitro.setup_devices!(backend = "cpu")       # run everything on CPU
ReactantNitro.setup_devices!(backend = "cuda", n_devs = 2)  # two of the visible CUDA devices
```
"""
function setup_devices!(; backend = nothing, n_devs = nothing)
    # A friendlier error than the KeyError an unknown backend name would surface.
    if backend !== nothing
        backend isa AbstractString || throw(
            ArgumentError(
                "ReactantNitro: `backend` must be a backend name string, got $(repr(backend))."
            )
        )
        try
            Reactant.set_default_backend(backend)
        catch err
            throw(
                ArgumentError(
                    "ReactantNitro: `set_default_backend(\"$(backend)\")` failed: " *
                        sprint(showerror, err) *
                        " Known backend names: \"cpu\", \"gpu\", \"cuda\", \"rocm\", \"tpu\" " *
                        "(and \"tt\" where supported)."
                )
            )
        end
    end
    # Validated through `setup_devices`, so the `n_devs` contract has one authority.
    if n_devs !== nothing
        setup_devices(n_devs)
        _PINNED_N_DEVS[] = n_devs
    end
    # 3. Report what is now in effect.
    devs = Reactant.devices()
    pinned = _PINNED_N_DEVS[]
    return (;
        backend = Reactant.XLA.platform_name(Reactant.XLA.default_backend()),
        visible = length(devs),
        n_devs = pinned === nothing ? length(devs) : pinned,
        pinned = pinned !== nothing,
    )
end

"""
    ReactantNitro.place_replicated(x, mesh) -> x_device
    ReactantNitro.place_batch(x, mesh) -> x_device

The two placements: everything is replicated except the batch, which is sharded on its last
dimension along the `:data` axis; the batch contract puts the sample axis last. `mesh === nothing`
is the single-device path, where both fall through to `to_rarray`.

Adding devices adds throughput without changing the batch: `batch_size = 32` on four devices puts 8
samples on each, with the numerics of a 32-sample batch.

Every `ReactantRNG` is switched to `"PHILOX"`, at any device count, so one seed draws the same
masks on one device or many and the device count stays throughput only. On a mesh its seed is a
fresh replicated buffer, never a `copyto!` into one, which would update one replica only.
"""
place_replicated(x, ::Nothing; kwargs...) = philox(Reactant.to_rarray(x; kwargs...))
place_replicated(x, mesh; kwargs...) =
    philox(Reactant.to_rarray(x; sharding = Reactant.Sharding.Replicated(mesh), kwargs...))

philox(r::Reactant.ReactantRNG) = Reactant.ReactantRNG(r.seed, "PHILOX")
philox(x::Union{Tuple, NamedTuple}) = map(philox, x)
philox(x) = x

place_batch(x, ::Nothing) = Reactant.to_rarray(x)
place_batch(x, mesh) = Reactant.to_rarray(
    x; sharding = Reactant.Sharding.NamedSharding(mesh, _batch_spec(ndims(x)))
)

# The batch axis is `:data`; every other axis is replicated. `nothing` in a partition spec is
# Reactant's spelling for "not partitioned along any mesh axis".
@inline _batch_spec(n::Integer) = ntuple(i -> i == n ? :data : nothing, n)

"""
    ReactantNitro.check_shardable_batch(batch_size, n_devs) -> nothing

Raise unless the global batch size divides evenly across `n_devs` devices. XLA would otherwise pad
or refuse without naming the batch size.
"""
function check_shardable_batch(batch_size::Integer, n_devs::Integer)
    n_devs == 1 && return nothing
    batch_size % n_devs == 0 || error(
        """
        ReactantNitro: batch size $batch_size does not divide across $n_devs devices.
        The batch is sharded on the `:data` mesh axis, so each device takes
        $batch_size / $n_devs = $(batch_size / n_devs) samples, which has to be a whole number.
        Pick a batch size divisible by $n_devs, or set `n_devs` to a divisor of $batch_size.
        Note the batch size is the GLOBAL one: the devices split it rather than each taking a full
        copy, so adding devices buys throughput and does not change the effective batch."""
    )
    return nothing
end

"""
    ReactantNitro.to_device_config(e, mesh = nothing) -> e_converted

Setup step 5: convert every [`Device`](@ref) leaf through [`to_device`](@ref) and rebuild the
experiment, which changes its type. Conversion happens here and, per optimizer step, for the
scheduled entries only; nothing converts inside the traced step, so a setup-fixed entry of any size
is converted once and reused by reference.
"""
function to_device_config(e, mesh = nothing)
    T = typeof(e)
    df = device_fields(T)
    isempty(df) && return e
    return Base.typename(T).wrapper(
        map(fieldnames(T)) do f
            v = getfield(e, f)
            f in df ? to_device(v; mesh) : v
        end...
    )
end

"""
    device_value(nitro, name) -> value

The host value of a [`Device`](@ref) field of the live experiment, which holds device values after
setup step 5. The counterpart to [`set_device!`](@ref). Errors on a field that is not `Device`,
since a `Host` or `GraphConst` field is already a host value.
"""
function device_value(nitro::Nitro, name::Symbol)
    e = nitro.e
    _check_device(e, name, "device_value")
    return to_host(getfield(e, name))
end

"""
    set_device!(nitro, name, value) -> nitro
    set_device!(nitro; name = value, ...) -> nitro

Write a new value into a [`Device`](@ref) field of a live handle without recompiling, so a sweep
over a device value or a changed inference threshold reuses the compiled programs.

The cache key skips `device_fields` when hashing and seeds on the type name rather than the
parameterized type, so a new device value leaves every key component unchanged; the function
asserts both before committing. Refused: a field that is not `Device` (a `GraphConst` change is a
different program, and a `Host` field reaches no trace), a value of a different element type or
size (the type would move the key; the size would not, and would fail inside XLA instead), and a
scheduled field (the per-step rebuild would overwrite the write).

```julia
n = Nitro(e; weights = "runs/MyExp/best.jld2")      # weights-only, skips `derive`
for thr in (0.3f0, 0.5f0, 0.7f0)
    set_device!(n; threshold = thr)
    out = predict(n, batch)                         # no recompile
end
```
"""
function set_device!(nitro::Nitro, name::Symbol, value)
    e = nitro.e
    T = typeof(e)
    _check_device(e, name, "set_device!")

    # The schedule owns a scheduled field: a write here would vanish at the next optimizer step.
    sched = nitro.schedules
    if sched !== nothing && haskey(sched.device, name)
        error("ReactantNitro: `$name` is scheduled, so the per-step rebuild owns \
            its value and a write here would be overwritten once that rebuild runs. Drop `$name` \
            from `schedules` to set it directly, or change the schedule instead.")
    end

    old = getfield(e, name)
    host_old = to_host(old)
    H = typeof(host_old)
    host_new = try
        convert(H, value)
    catch
        error("ReactantNitro: `set_device!` cannot convert a `$(typeof(value))` to `$H`, which is \
            `$name`'s host type. The type must match exactly: a `Device` field carries its own type \
            PARAMETER, so `typeof(compile_view(e))` is part of the compile key through `args[1]`, \
            and a changed element type would recompile rather than reuse the program.")
    end
    if host_old isa AbstractArray && size(host_new) != size(host_old)
        error("ReactantNitro: `set_device!` was handed a value of size $(size(host_new)) for \
            `$name`, which holds $(size(host_old)). Size is NOT in the compile key, so this \
            would not recompile: it would hit the existing program and fail inside XLA on the \
            shape mismatch. \
            Rebuild the `Nitro` to change a Device's shape.")
    end

    ev_before = compile_view(e)
    e_new = Base.typename(T).wrapper(
        map(
            f -> f === name ? to_device(host_new; mesh = nitro.mesh) :
                getfield(e, f), fieldnames(T)
        )...
    )
    ev_after = compile_view(e_new)
    # The cache key's promise, checked rather than trusted; both halves have failed in review.
    typeof(ev_after) === typeof(ev_before) || error("ReactantNitro internal: `set_device!($name)` \
        moved `typeof(compile_view(e))` from $(typeof(ev_before)) to $(typeof(ev_after)), which is \
        `args[1]`'s type at every trace site and therefore part of the compile key. Refusing \
        rather than recompiling silently; please report this.")
    graphconst_field_hash(ev_after) == graphconst_field_hash(ev_before) ||
        error("ReactantNitro internal: `set_device!($name)` moved `graphconst_field_hash`, so \
            `$name` is being hashed into the compile key despite `device_fields($T)` listing it. \
            Refusing rather than recompiling silently; please report this.")

    nitro.e = e_new
    return nitro
end

function set_device!(nitro::Nitro; kwargs...)
    isempty(kwargs) && error("ReactantNitro: `set_device!(nitro; name = value, ...)` needs at \
        least one field to set.")
    for (k, v) in pairs(kwargs)
        set_device!(nitro, k, v)
    end
    return nitro
end

# Shared by the getter and the setter so the two cannot disagree about what is settable.
function _check_device(e, name::Symbol, fn::AbstractString)
    T = typeof(e)
    hasfield(T, name) || error("ReactantNitro: `$name` is not a field of $(nameof(T)). Its fields \
        are $(fieldnames(T)).")
    name in device_fields(T) && return nothing
    if name in host_fields(T)
        error("ReactantNitro: `$name` is a `Host` field, which `compile_view` strips and no trace \
            ever sees, so `$fn` would change nothing about any compiled program. Host fields \
            are read host-side from the stored experiment; rebuild the `Nitro` to change one.")
    end
    error("ReactantNitro: `$name` is a `GraphConst` field, which bakes as a trace-time constant and is \
        hashed into the compile key, so changing it IS a different program and `$fn` cannot do it \
        without recompiling. Rebuild instead: `Nitro(e2; data = nitro.data)`. That is cheaper than \
        it sounds, because the compile cache is MODULE-LEVEL, so the new handle reuses every \
        compiled program the change does not invalidate. Mark `$name` `Device` if you meant it to \
        be settable at runtime.")
end

"""
    ReactantNitro.CONFIG_REPORT

Whether the entry points print [`fixed_config_report`](@ref). `true` by default;
`set_config_report!(false)` silences it for a driver calling `validate` in a loop. A property of the
session's console rather than of the run, so not a `Nitro` keyword.
"""
const CONFIG_REPORT = Ref(true)

"Set whether the entry points print [`fixed_config_report`](@ref). Returns the previous value."
function set_config_report!(on::Bool)
    prev = CONFIG_REPORT[]
    CONFIG_REPORT[] = on
    return prev
end

# The run knobs whose accessors are pure and safe to re-probe. `logger`, `checkpointer`,
# `early_stop` and `schedules` are constructors called exactly once at setup, so probing them would
# fire their side effects and compare by identity anyway; a revised one is not detected here.
const _PROBED = (
    :seed, :accum, :max_epochs, :gradient_clip_norm, :check_divergence, :autolog_schedules,
    :log_every_n_steps, :run_dir, :monitor, :eval_loss,
)

"""
    ReactantNitro.frozen_dispatch(ev, model, ps, st, routing, chains) -> NamedTuple

Every component of the compile-cache key that comes from live method dispatch, resolved once at
construction, so the programs a `Nitro` uses are determined when it is built and a redefinition
cannot make an existing handle silently recompile between two `train!` calls.
[`fixed_config_report`](@ref) is what tells the user the handle is stale instead.

| Entry | Covers | Consumed by |
| --- | --- | --- |
| `worlds_train` | the hooks, resolved against a train-mode `st` | `grad_program` |
| `worlds_opt` | the same, plus every rule's `apply!` | `opt_program` |
| `worlds_eval` | the hooks, resolved against an eval-mode `st` | `fwd_program`, `eval_metric_program` |
| `graphconst_hash` | the experiment-derived key component | every `compile_cached`, as `gc_hash` |

The rules go in `worlds_opt` only, so a rule edit stays off the expensive gradient program. The two
`st` modes matter for a model whose train and eval state types differ and which dispatches
`forward` on them.
"""
function frozen_dispatch(e, model, ps, st, routing, chains; manual = false, opt_state = nothing)
    # `ev` for the worlds, since that is what every trace site passes; the full `e` for the
    # residencies, since that is what the call sites this replaced passed.
    ev = compile_view(e)
    st_train, st_eval = Lux.trainmode(st), Lux.testmode(st)
    return (;
        worlds_train = hook_worlds(ev; model, ps, st = st_train),
        worlds_opt = hook_worlds(ev; model, ps, st = st_train, chains),
        worlds_eval = hook_worlds(ev; model, ps, st = st_eval),
        # An experiment with no `train_metrics` stays on the `:device` program whatever the
        # accessor says.
        tm_residency = routing === nothing || routing.train_metrics === nothing ? :device :
            check_residency(e, :train_metrics),
        metrics_residency = check_residency(e, :metrics),
        # Hoisted once: `set_device!` errors if a rebuild moves this hash, so it cannot change
        # within a run. Argument types and shapes are still computed on every call, since
        # Reactant's guard covers types but not shapes. Worth little per lookup, but a large
        # `GraphConst` array hashed per micro-batch was hundreds of ms per epoch.
        graphconst_hash = graphconst_field_hash(ev),
        # Manual mode: `worlds_manual` is the closure program's key component (the hooks plus the
        # closure's own method world). `worlds_setup` is staleness-only, since `setup_optimizers`
        # is not traced by the closure and does not belong in the compile key.
        manual = manual,
        worlds_manual = manual ? (
                hook_worlds(ev; model, ps, st = st_train)...,
                method_world(train_step, Tuple{typeof(ev), typeof(model), typeof(ps), typeof(opt_state), typeof(st)}),
            ) : (),
        worlds_setup = manual ? (method_world(setup_optimizers, Tuple{typeof(ev), typeof(model), typeof(ps), typeof(st), Any}),) : (),
    )
end

"""
    ReactantNitro.stale_hooks(nitro) -> Vector{Symbol}

Which frozen world tuples no longer match live dispatch, as [`fixed_config_report`](@ref) prints
them; usually empty. A handle keeps its programs after a redefinition, and this is how it reports
that they are stale, at the cost of a few `which` calls per entry-point call. A new `Nitro` always
resolves current dispatch.
"""
function stale_hooks(nitro::Nitro)
    f = nitro.frozen
    f === nothing && return Symbol[]
    live = frozen_dispatch(
        nitro.e, nitro.model, nitro.ps, nitro.st, nitro.routing,
        frozen_chains(nitro); manual = get(f, :manual, false),
        opt_state = nitro.opt_state
    )
    # Only the dispatch keys have a live counterpart; `compile_options` is fixed by construction.
    return Symbol[k for k in keys(f) if hasproperty(live, k) && getproperty(live, k) != getproperty(f, k)]
end

# Rebuilt rather than stored, since only the rule TYPES matter and storing the construction-time
# chains would pin their device scalars alive. Manual mode has no framework chains.
frozen_chains(nitro::Nitro) =
    get(nitro.frozen, :manual, false) ? () :
    nitro.opt_state === nothing ? () : map(l -> l.rule, nitro.opt_state)

"""
    ReactantNitro.probe_accessors(e) -> NamedTuple

What each of `_PROBED`'s accessors returns right now. Captured once at construction into
`nitro.accessors_at_setup` so [`fixed_config_report`](@ref) can compare the accessor's value then
and now, which is the only comparison that tells a redefinition from a keyword override.
An accessor that throws records `nothing` and is simply not probed later.
"""
probe_accessors(e) = NamedTuple{_PROBED}(
    map(_PROBED) do f
        try
            getfield(ReactantNitro, f)(e)
        catch
            nothing
        end
    end
)

"""
    ReactantNitro.fixed_config_report(nitro; entry = :train) -> String

What has been redefined since this handle froze it, and is therefore not in effect. Empty when
nothing has, which is why the entry points are silent about it. It does not list the handle's
values; `show(nitro)` does that.

Setup resolves the accessor-defaulted keywords once into the handle's fields, so revising
`accum(::MyExp)` and calling `train!` on an existing handle changes nothing, and this report is what
says so. The handle's values always apply: `accum` and `max_epochs` determine the schedule horizon,
so applying one alone would leave the schedules resolved against a horizon that no longer
exists. The fix is a rebuild, which reuses every compiled program the change does not invalidate.
`entry` selects the relevant set, since `validate` and `predict` read neither `accum` nor the clip.
"""
function fixed_config_report(nitro::Nitro; entry::Symbol = :train)
    e = nitro.e
    io = IOBuffer()
    # Drift only. The handle's fixed values are `show(nitro)`'s job; printing them at the top of
    # every entry point was noise. Empty when nothing drifted, and then nothing is printed.
    then = nitro.accessors_at_setup
    for f in _PROBED
        entry === :train || f in (:seed, :run_dir) || continue
        was = then === nothing ? nothing : get(then, f, nothing)
        was === nothing && continue                  # not probeable at setup, so not comparable now
        now = try
            getfield(ReactantNitro, f)(e)
        catch
            continue          # an accessor that throws is the user's business, not this report's
        end
        # Accessor-THEN against accessor-NOW; the stored field would flag every keyword override.
        now == was && continue
        # One string: a `\` continuation keeps the next line's indentation.
        println(
            io, "  ! `$f(e)` was redefined: it returned $was at construction and returns $now ",
            "now. This handle still uses $(getfield(nitro, f)); rebuild to pick up $now."
        )
    end
    # The accessor lines cover configuration; this covers code.
    stale = stale_hooks(nitro)
    isempty(stale) || println(
        io, "  ! hooks were redefined after this `Nitro` was built ",
        "($(join(stale, ", "))). It will keep running the programs it was ",
        "built with; rebuild the `Nitro` to pick up the new code. The compile ",
        "cache is module-level, so a rebuild recompiles only what actually ",
        "changed."
    )
    # The world-closure guard poisons module entries so new handles recompile; this tells the
    # handle when its own programs were among them.
    staleness = LAST_WORLD_STALENESS[]
    mine = isempty(staleness.poisoned) ? nothing :
        findfirst(p -> haskey(nitro.programs, p), staleness.poisoned)
    mine === nothing || println(
        io, "  ! this handle's compiled programs had dependency methods redefined ",
        "($(join(unique(staleness.drifted), ", "))). This handle keeps its programs, now stale; ",
        "rebuild the `Nitro` to recompile against current dispatch. New `Nitro`s already ",
        "recompile."
    )
    body = String(take!(io))
    isempty(body) && return ""
    # Built last so "nothing drifted" can be the empty string.
    title = "ReactantNitro: $(nameof(typeof(e))) has values fixed at construction that have \
             since been redefined. This handle keeps what it froze; rebuild the `Nitro` to pick \
             up the new ones, and see `show(nitro)` for what it is currently holding."
    return title * "\n" * body
end

# Printed rather than `@info`-ed (a report, not a diagnostic), and only when there is something to
# say.
function report_fixed_config(nitro::Nitro, entry::Symbol)
    CONFIG_REPORT[] || return nothing
    txt = fixed_config_report(nitro; entry)
    isempty(txt) || print(stdout, txt)
    return nothing
end

"""
    ReactantNitro.merge_derived(e, derived) -> e

Setup step 4: merge [`derive`](@ref)'s result into the experiment. A derived [`Device`](@ref)
becomes a device value excluded from the cache key; a derived `GraphConst` becomes a baked constant
included in it. A large derived value should be `Device`, since a `GraphConst` array is walked by
the tracer.
"""
function merge_derived(e, derived::NamedTuple)
    isempty(derived) && return e
    T = typeof(e)
    for k in keys(derived)
        hasfield(T, k) || error("ReactantNitro: `derive` returned `$k`, which is not a field of \
            $(nameof(T)). Derived values are MERGED into the experiment, so every key must name an \
            existing field; a user who already knows a value omits that key and \
            sets it in config instead.")
    end
    return Base.typename(T).wrapper(map(f -> get(derived, f, getfield(e, f)), fieldnames(T))...)
end

# ── Distribution stubs, kept non-breaking ───────────────────────────────────────────
#
# Interfaces that would need a distribution handle keep the parameter now, untyped and unused, so a
# real handle later breaks nobody. Rank gating is the driver's job, never the logger's; it reaches
# phase monitors as `info.is_rank0`, always `true` today.

"""
    rank(dist) -> Int

This process's rank. `dist` is always `nothing` today and `rank(nothing) == 0`.
"""
rank(::Nothing) = 0

"""
    world_size(dist) -> Int

The number of processes. `dist` is always `nothing` today and `world_size(nothing) == 1`.
"""
world_size(::Nothing) = 1
