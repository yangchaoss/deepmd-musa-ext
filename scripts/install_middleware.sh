#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-3.0-or-later
#
# One-shot installer for the DPA4C-Nano MUSA `pt_expt` middleware stack:
# clone deepmd-kit + deepmd-musa-ext + dpa-accel-replay + dpa-accel-csr,
# install them in order, compile both native build trees, then print the
# environment variables and verification commands. Run with --help for options.
set -euo pipefail

ORGANISATION="${DPA_MUSA_ORG:-yangchaoss}"
GITHUB_BASE="${DPA_MUSA_GITHUB:-https://github.com}"
WORKDIR="${DPA_MUSA_WORKDIR:-$PWD/dpa-musa-middleware}"
PYTHON="${DPA_MUSA_PYTHON:-python3}"
PIP_PREFIX=""
VENV_DIR=""

BRANCH_KIT="${DPA_MUSA_BRANCH_KIT:-master}"
BRANCH_EXT="${DPA_MUSA_BRANCH_EXT:-main}"
BRANCH_REPLAY="${DPA_MUSA_BRANCH_REPLAY:-main}"
BRANCH_CSR="${DPA_MUSA_BRANCH_CSR:-main}"

SKIP_BUILD=0
SKIP_CLONE=0
VERIFY=0

log() { printf '[install-middleware] %s\n' "$*"; }
die() { printf '[install-middleware] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'USAGE'
One-shot installer for the DPA4C-Nano MUSA `pt_expt` middleware stack.

It clones the four coordinated source repositories, installs them into the
active Python environment in the correct order, compiles the two private
native build trees that the `fast_nano` engine and the R3-H HybridMuon
orthogonalizer load at runtime, and finally prints the environment variables
and the CLI commands that select and exercise the accelerated route.

  deepmd-kit       host `dp --pt-expt` CLI + accelerator SPI v1 (branch master)
  deepmd-musa-ext  fast_nano engine, MUSA device/workspace, AOTI freeze (main)
  dpa-accel-replay eval_graph_replay SPI + R3-H C++ HybridMuon NS5 kernels (main)
  dpa-accel-csr    V22 dense neighbours + deterministic CSR operators (main)

Usage:
  scripts/install_middleware.sh [options]

Options:
  --workdir DIR        checkout/build root (default: $PWD/dpa-musa-middleware)
  --python PATH        Python interpreter to install into (default: python3)
  --prefix DIR         pass DIR to `pip install --prefix DIR` (default: none)
  --venv DIR           create and use a virtual environment at DIR
  --org NAME           GitHub org/user that hosts the four repos (default: yangchaoss)
  --github URL         GitHub base URL (default: https://github.com)
  --branch-kit REF     deepmd-kit ref (default: master)
  --branch-ext REF     deepmd-musa-ext ref (default: main)
  --branch-replay REF  dpa-accel-replay ref (default: main)
  --branch-csr REF     dpa-accel-csr ref (default: main)
  --skip-build         install wheels only; do not compile `native/`
  --skip-clone         reuse existing checkouts under --workdir
  --verify             after install, check entry points, native artifacts and run
                       the pure-CPU unit tests
  -h, --help           print this help

Native build trees (override the defaults with these environment variables):
  DP_MUSA_FUSED_BUILD      dir with libdpa4c_train.so + dpa4c_train_kernels.mubin
  DP_MUSA_HYBRIDMUON_BUILD dir with hybridmuon_ns5.mubin + libmusa_driver_bridge.so
USAGE
}

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --workdir) WORKDIR="$2"; shift 2 ;;
            --python) PYTHON="$2"; shift 2 ;;
            --prefix) PIP_PREFIX="$2"; shift 2 ;;
            --venv) VENV_DIR="$2"; shift 2 ;;
            --org) ORGANISATION="$2"; shift 2 ;;
            --github) GITHUB_BASE="$2"; shift 2 ;;
            --branch-kit) BRANCH_KIT="$2"; shift 2 ;;
            --branch-ext) BRANCH_EXT="$2"; shift 2 ;;
            --branch-replay) BRANCH_REPLAY="$2"; shift 2 ;;
            --branch-csr) BRANCH_CSR="$2"; shift 2 ;;
            --skip-build) SKIP_BUILD=1; shift ;;
            --skip-clone) SKIP_CLONE=1; shift ;;
            --verify) VERIFY=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) die "unknown argument: $1 (try --help)" ;;
        esac
    done
}

clone_repo() {
    # clone_repo <name> <branch>
    local name="$1" branch="$2" dst="$WORKDIR/$1"
    if [ -d "$dst/.git" ]; then
        log "reuse existing checkout $dst"
        return 0
    fi
    log "clone $ORGANISATION/$name@$branch -> $dst"
    git clone --depth 1 --branch "$branch" \
        "$GITHUB_BASE/$ORGANISATION/$name.git" "$dst"
}

pip_install() {
    # pip_install <path>
    local path="$1"
    local args=("$PYTHON" -m pip install --no-deps)
    [ -n "$PIP_PREFIX" ] && args+=(--prefix "$PIP_PREFIX")
    log "pip install $path"
    "${args[@]}" "$path"
}

build_fused() {
    # Stage-2 multi-frame fused C++ core (deepmd-musa-ext/native).
    local out="${DP_MUSA_FUSED_BUILD:-$WORKDIR/build/fused}"
    mkdir -p "$out"
    log "compile deepmd-musa-ext/native -> $out"
    ( cd "$WORKDIR/deepmd-musa-ext" && bash native/build.sh "$out" )
}

build_hybridmuon() {
    # R3-H C++ HybridMuon NS5 kernels + MUSA driver bridge (dpa-accel-replay/native).
    local out="${DP_MUSA_HYBRIDMUON_BUILD:-$WORKDIR/build/hybridmuon}"
    mkdir -p "$out"
    log "compile dpa-accel-replay/native -> $out"
    (
        cd "$WORKDIR/dpa-accel-replay"
        CXX="${CXX:-/opt/ub/bin/g++}" \
        MUSA_DEVICE_TOOLKIT="${MUSA_DEVICE_TOOLKIT:-/opt/dpa-fast/musa}" \
        MUSA_RUNTIME_DIR="${MUSA_RUNTIME_DIR:-/usr/local/musa/lib}" \
        MUSA_RTC_INCLUDE="${MUSA_RTC_INCLUDE:-/opt/ub-musa/include}" \
        MUSA_DRIVER_INCLUDE="${MUSA_DRIVER_INCLUDE:-/opt/dpa-fast/musa/include}" \
        MUSA_DRIVER_LIBRARY_DIR="${MUSA_DRIVER_LIBRARY_DIR:-/usr/lib/x86_64-linux-gnu}" \
        R3_BUILD_DIR="$out" \
        sh native/build_probe.sh
    )
}

emit_env() {
    local fused="${DP_MUSA_FUSED_BUILD:-$WORKDIR/build/fused}"
    local hybrid="${DP_MUSA_HYBRIDMUON_BUILD:-$WORKDIR/build/hybridmuon}"
    local envfile="$WORKDIR/middleware-env.sh"
    cat > "$envfile" <<EOF
# Source this file to select the accelerated route.
export DP_DEVICE_PROVIDER=musa
export DP_INTERFACE_PREC=low
export DP_MUSA_FUSED_BUILD=$fused
export DP_MUSA_HYBRIDMUON_BUILD=$hybrid
EOF
    log "wrote environment file $envfile"
    cat <<EOF

Add these to your shell (or 'source $envfile'):

  export DP_DEVICE_PROVIDER=musa
  export DP_INTERFACE_PREC=low
  export DP_MUSA_FUSED_BUILD=$fused
  export DP_MUSA_HYBRIDMUON_BUILD=$hybrid

Verification commands:

  # A01 auto:1024 + HybridMuon, fail-closed required:
  DP_DEVICE_PROVIDER=musa dp --pt-expt train input.json

  # portable AOTI freeze:
  dpa-musa-freeze CHECKPOINT model.pt2

  # independent 112-frame science check with required graph replay:
  DP_PT_EXPT_EVAL_GRAPH_REPLAY=required \\
      DP_DEVICE_PROVIDER=musa dp --pt-expt test model.pt2 -s system -n 112

  # pure-CPU unit tests (no MUSA device required):
  PYTHONPATH="$WORKDIR/deepmd-musa-ext" $PYTHON -m pytest -q "$WORKDIR/deepmd-musa-ext/tests"
EOF
}

verify_install() {
    local fused="${DP_MUSA_FUSED_BUILD:-$WORKDIR/build/fused}"
    local hybrid="${DP_MUSA_HYBRIDMUON_BUILD:-$WORKDIR/build/hybridmuon}"
    log "verify entry points and native artifacts"
    "$PYTHON" - "$fused" "$hybrid" <<'PY'
import importlib.metadata as md
import sys
from pathlib import Path

fused, hybrid = map(Path, sys.argv[1:3])
expected = {
    "deepmd.pt_expt": {"musa"},
    "deepmd.pt_expt.training_engine": {"fast_nano"},
    "deepmd.pt_expt.eval_graph_replay": {"musa"},
}
failed = False
for group, wanted in expected.items():
    found = {ep.name for ep in md.entry_points(group=group)}
    ok = wanted <= found
    print(f"  entry point {group}: {sorted(found)} -> {'OK' if ok else 'MISSING'}")
    failed |= not ok

required = {
    fused: ("libdpa4c_train.so", "dpa4c_train_kernels.mubin"),
    hybrid: ("hybridmuon_ns5.mubin", "libmusa_driver_bridge.so"),
}
for base, files in required.items():
    for name in files:
        ok = (base / name).is_file()
        print(f"  native {base}/{name}: {'OK' if ok else 'MISSING'}")
        failed |= not ok
sys.exit(1 if failed else 0)
PY
    log "run pure-CPU unit tests"
    PYTHONPATH="$WORKDIR/deepmd-musa-ext" "$PYTHON" -m pytest -q \
        "$WORKDIR/deepmd-musa-ext/tests"
    log "verification passed"
}

main() {
    parse_args "$@"
    command -v git >/dev/null 2>&1 || die "git is required"
    mkdir -p "$WORKDIR"

    if [ -n "$VENV_DIR" ]; then
        log "create virtual environment $VENV_DIR"
        "$PYTHON" -m venv "$VENV_DIR"
        PYTHON="$VENV_DIR/bin/python"
    fi

    if [ "$SKIP_CLONE" -eq 0 ]; then
        clone_repo deepmd-kit "$BRANCH_KIT"
        clone_repo deepmd-musa-ext "$BRANCH_EXT"
        clone_repo dpa-accel-replay "$BRANCH_REPLAY"
        clone_repo dpa-accel-csr "$BRANCH_CSR"
    fi

    # Install order matters: the replay wheel depends on deepmd-musa-ext, and
    # both the device provider and the engine register through the SPIs that
    # the deepmd-kit host provides.
    pip_install "$WORKDIR/deepmd-kit"
    pip_install "$WORKDIR/deepmd-musa-ext"
    pip_install "$WORKDIR/dpa-accel-replay"
    pip_install "$WORKDIR/dpa-accel-csr"

    if [ "$SKIP_BUILD" -eq 0 ]; then
        build_fused
        build_hybridmuon
    else
        log "--skip-build: keeping existing native build trees"
    fi

    emit_env

    if [ "$VERIFY" -eq 1 ]; then
        verify_install
    fi
    log "done"
}

main "$@"
