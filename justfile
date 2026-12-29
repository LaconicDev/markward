default: verify

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all -- --check

clippy:
    cargo clippy --workspace --all-targets -- -D warnings

check:
    cargo check --workspace --all-targets

shaders:
    #!/usr/bin/env bash
    set -euo pipefail
    mapfile -t wgsl_files < <(find . -path ./target -prune -o -name '*.wgsl' -print)
    if (( ${#wgsl_files[@]} == 0 )); then
        echo "No .wgsl shaders to validate."
    else
        naga --bulk-validate "${wgsl_files[@]}"
    fi

verify: fmt-check clippy check shaders

build:
    cargo build --workspace

doc crate:
    cargo doc --no-deps -p {{crate}}

worldmap *args:
    cargo run --release -p markward-worldmap -- {{args}}
