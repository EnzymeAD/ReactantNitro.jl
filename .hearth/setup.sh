#!/usr/bin/env bash
# Run by Hearth, inside its sandbox, whenever this file changes.
# Raise the version with each release, so that the package matches the skills.
set -euo pipefail

julia --startup-file=no -e '
    using Pkg
    Pkg.activate("reactant-nitro"; shared = true)
    Pkg.add([PackageSpec(name = "ReactantNitro", version = "0.2.6"), PackageSpec(name = "Lux")])
    using ReactantNitro, Lux
'
