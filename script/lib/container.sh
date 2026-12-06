#!/usr/bin/env bash
# Shared container build and execution engine sourced by thin wrappers in script/.
# Callers must define:
#   ROOT                Absolute path to the repository root.
#   MAKOS_ENV_NAME      Short wrapper name (e.g., "dev", "bench").
#   MAKOS_IMAGE         Default or overridden container image tag.
#   MAKOS_CONTAINERFILE Path to the Containerfile for `build`.
# Optional:
#   MAKOS_EXTRA_PODMAN_ARGS  Array of extra `podman run` flags for this environment.

CARGO_CACHE="${MAKOS_CARGO_CACHE:-$ROOT/.cache/cargo}"
MODELS_ROOT="${MAKOS_MODELS_ROOT:-/data/nvme2/lvjf/models}"
GID_INDEX="${VERICACHE_RDMA_GID_INDEX:-${MAKOS_RDMA_GID_INDEX:-3}}"
ONLINE="${MAKOS_ONLINE:-1}"
PROXY="${MAKOS_BUILD_PROXY:-${https_proxy:-${HTTPS_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}}}"
NO_PROXY_VAL="${no_proxy:-${NO_PROXY:-localhost,127.0.0.1,::1}}"
NETWORK="${MAKOS_BUILD_NETWORK:-}"

# Rootless containers cannot reach a proxy bound only to the host loopback.
# When online with a loopback host proxy, temporarily relay it onto the local
# bridge interface on an ephemeral port (no root requirement, safe for
# concurrent containers) and tear it down on exit.
LOOPBACK_PROXY=0
if [[ "$PROXY" == *"127.0.0.1"* || "$PROXY" == *"localhost"* ]]; then
  LOOPBACK_PROXY=1
fi

build_args=()
FORWARD_PID=""
PROXY_PORT_FILE=""
cleanup_forward() {
  if [[ -n "$FORWARD_PID" ]]; then
    kill "$FORWARD_PID" 2>/dev/null || true
    wait "$FORWARD_PID" 2>/dev/null || true
    FORWARD_PID=""
  fi
  if [[ -n "$PROXY_PORT_FILE" ]]; then
    rm -f "$PROXY_PORT_FILE" "${PROXY_PORT_FILE}.tmp" 2>/dev/null || true
    PROXY_PORT_FILE=""
  fi
}
trap cleanup_forward EXIT

RELAY_PROXY_URL=""
start_loopback_proxy_relay() {
  local listen_host="${MAKOS_PROXY_LISTEN_HOST:-172.17.0.1}"
  local listen_port="${MAKOS_PROXY_LISTEN_PORT:-0}"
  local target_port="${PROXY##*:}"
  target_port="${target_port%/}"
  if [[ -z "$FORWARD_PID" ]]; then
    PROXY_PORT_FILE="$(mktemp "${TMPDIR:-/tmp}/makos-proxy-port.XXXXXX")"
    rm -f "$PROXY_PORT_FILE"
    python3 "$ROOT/script/proxy-forward" \
      --listen-host "$listen_host" --listen-port "$listen_port" \
      --target-host 127.0.0.1 --target-port "$target_port" \
      --port-file "$PROXY_PORT_FILE" >/dev/null 2>&1 &
    FORWARD_PID=$!
    local waited=0
    while [[ ! -s "$PROXY_PORT_FILE" ]]; do
      if ! kill -0 "$FORWARD_PID" 2>/dev/null; then
        echo "error: loopback proxy relay failed to bind on $listen_host:$listen_port (override with MAKOS_PROXY_LISTEN_HOST)" >&2
        exit 1
      fi
      if (( waited >= 100 )); then
        echo "error: timed out waiting for loopback proxy relay on $listen_host" >&2
        exit 1
      fi
      sleep 0.02
      waited=$((waited + 1))
    done
    local actual_port
    actual_port="$(<"$PROXY_PORT_FILE")"
    RELAY_PROXY_URL="http://$listen_host:$actual_port"
  fi
}

prepare_build_args() {
  build_args=()
  if [[ -n "$NETWORK" ]]; then
    build_args+=(--network="$NETWORK")
  fi

  local effective_proxy="$PROXY"
  if [[ "$LOOPBACK_PROXY" == "1" ]]; then
    start_loopback_proxy_relay
    effective_proxy="$RELAY_PROXY_URL"
  fi

  if [[ -n "$effective_proxy" ]]; then
    build_args+=(
      --build-arg "http_proxy=$effective_proxy"
      --build-arg "https_proxy=$effective_proxy"
      --build-arg "HTTP_PROXY=$effective_proxy"
      --build-arg "HTTPS_PROXY=$effective_proxy"
    )
  else
    # podman build forwards host proxy variables by default; disable that when
    # direct egress is intended so apt/curl do not see unusable loopback proxies.
    build_args+=(--http-proxy=false)
  fi
}

build_image() {
  local tag="$1"
  local containerfile="$2"
  prepare_build_args
  podman build -f "$containerfile" "${build_args[@]}" -t "$tag" "$ROOT"
}

usage() {
  cat >&2 <<USAGE
Usage:
  script/${MAKOS_ENV_NAME} build
  script/${MAKOS_ENV_NAME} shell
  script/${MAKOS_ENV_NAME} exec <cmd...>
  script/${MAKOS_ENV_NAME} gpu <gpus> <cmd...>
  script/${MAKOS_ENV_NAME} gpu-shell [gpus]
  script/${MAKOS_ENV_NAME} hw <gpus> <uverbs_dev> <rdma_dev> <cmd...>

Environment:
  MAKOS_IMAGE / MAKOS_${MAKOS_ENV_NAME^^}_IMAGE override the container image tag (default: ${MAKOS_IMAGE}).
  MAKOS_ONLINE=0 disables network access inside containers; default is online (1).
  MAKOS_MODELS_ROOT is mounted read-only at /models when present.
  MAKOS_EXTRA_MOUNTS=/host/a:/host/b adds explicit same-path mounts.
  MAKOS_PROXY_LISTEN_HOST / MAKOS_PROXY_LISTEN_PORT (default 0 = ephemeral) control
  the temporary relay used when the host proxy is bound to loopback.
USAGE
}

ensure_cargo_cache() {
  mkdir -p "$CARGO_CACHE/registry"
  if [[ ! -f "$CARGO_CACHE/registry/.makos-seeded" ]]; then
    podman run --rm \
      --security-opt=label=disable \
      -v "$CARGO_CACHE/registry:/makos-host-cargo-registry" \
      "$MAKOS_IMAGE" bash -c 'cp -a /opt/makos/cargo/registry/. /makos-host-cargo-registry/ 2>/dev/null || true; touch /makos-host-cargo-registry/.makos-seeded'
  fi
}

common_env() {
  local -n _out=$1
  # Never let podman implicitly forward the host loopback proxy. In online mode
  # we either pass a usable non-loopback proxy or a temporary relay address.
  _out+=(--http-proxy=false)
  if [[ "$ONLINE" == "1" ]]; then
    _out+=(-e CARGO_NET_OFFLINE=false -e HF_HUB_OFFLINE=0)
    local effective_proxy="$PROXY"
    if [[ "$LOOPBACK_PROXY" == "1" ]]; then
      start_loopback_proxy_relay
      effective_proxy="$RELAY_PROXY_URL"
    fi
    if [[ -n "$effective_proxy" ]]; then
      _out+=(
        -e "http_proxy=$effective_proxy"
        -e "https_proxy=$effective_proxy"
        -e "HTTP_PROXY=$effective_proxy"
        -e "HTTPS_PROXY=$effective_proxy"
        -e "no_proxy=$NO_PROXY_VAL"
        -e "NO_PROXY=$NO_PROXY_VAL"
      )
    fi
  else
    _out+=(-e CARGO_NET_OFFLINE=true -e HF_HUB_OFFLINE=1)
  fi
  _out+=(
    -e HF_HOME=/workspace/.cache/huggingface
  )
}

common_mounts() {
  local -n _out=$1
  _out+=(
    -v "$ROOT:/workspace"
    -v "$CARGO_CACHE/registry:/opt/makos/cargo/registry"
  )
  if [[ -d "$MODELS_ROOT" ]]; then
    _out+=(-v "$MODELS_ROOT:/models:ro")
  fi
  if [[ -n "${MAKOS_EXTRA_MOUNTS:-}" ]]; then
    IFS=':' read -ra mount_list <<< "$MAKOS_EXTRA_MOUNTS"
    for d in "${mount_list[@]}"; do
      if [[ -n "$d" && -d "$d" ]]; then
        _out+=(-v "$d:$d")
      fi
    done
  fi
}

run_cpu() {
  local image="$1" tty_flag="$2"; shift 2
  ensure_cargo_cache
  local mounts=() envs=() extra=()
  common_mounts mounts
  common_env envs
  if declare -p MAKOS_EXTRA_PODMAN_ARGS >/dev/null 2>&1; then
    extra=("${MAKOS_EXTRA_PODMAN_ARGS[@]}")
  fi
  # CPU mode intentionally has no GPU devices, no host IPC, and no seccomp relaxation.
  podman run --rm $tty_flag \
    --security-opt=label=disable \
    "${extra[@]}" \
    "${mounts[@]}" \
    "${envs[@]}" \
    -w /workspace \
    "$image" "$@"
}

run_gpu() {
  local image="$1" gpus="$2" tty_flag="$3"; shift 3
  ensure_cargo_cache
  local dev_args=() mounts=() envs=() extra=()
  IFS=',' read -ra gpu_list <<< "$gpus"
  for g in "${gpu_list[@]}"; do
    dev_args+=(--device "nvidia.com/gpu=$g")
  done
  if [[ -n "${MAKOS_PUBLISH_PORT:-}" ]]; then
    dev_args+=(-p "$MAKOS_PUBLISH_PORT")
  fi
  common_mounts mounts
  common_env envs
  if declare -p MAKOS_EXTRA_PODMAN_ARGS >/dev/null 2>&1; then
    extra=("${MAKOS_EXTRA_PODMAN_ARGS[@]}")
  fi
  # GPU mode is explicit: no --privileged; host IPC/seccomp relaxation are scoped
  # to CUDA/benchmark commands only because some CUDA/NCCL workloads require them.
  podman run --rm $tty_flag \
    --ipc=host \
    "${dev_args[@]}" \
    --ulimit memlock=-1 \
    --security-opt seccomp=unconfined \
    --security-opt=label=disable \
    "${extra[@]}" \
    "${mounts[@]}" \
    "${envs[@]}" \
    -w /workspace \
    "$image" "$@"
}

run_hw() {
  local image="$1" gpus="$2" uverbs="$3" rdma_dev="$4" tty_flag="$5"; shift 5
  ensure_cargo_cache
  local dev_args=() mounts=() envs=() extra=()
  IFS=',' read -ra gpu_list <<< "$gpus"
  for g in "${gpu_list[@]}"; do
    dev_args+=(--device "nvidia.com/gpu=$g")
  done
  IFS=',' read -ra uverbs_list <<< "$uverbs"
  for u in "${uverbs_list[@]}"; do
    dev_args+=(--device "/dev/infiniband/$u")
  done
  common_mounts mounts
  common_env envs
  if declare -p MAKOS_EXTRA_PODMAN_ARGS >/dev/null 2>&1; then
    extra=("${MAKOS_EXTRA_PODMAN_ARGS[@]}")
  fi
  podman run --rm $tty_flag \
    --net=host \
    --ipc=host \
    "${dev_args[@]}" \
    --device /dev/infiniband/rdma_cm \
    --ulimit memlock=-1 \
    --security-opt seccomp=unconfined \
    --security-opt=label=disable \
    "${extra[@]}" \
    "${mounts[@]}" \
    "${envs[@]}" \
    -w /workspace \
    -e MAKOS_REQUIRE_HW=1 \
    -e VERICACHE_REQUIRE_HW=1 \
    -e VERICACHE_RDMA_DEVICE="$rdma_dev" \
    -e VERICACHE_RDMA_GID_INDEX="$GID_INDEX" \
    "$image" "$@"
}

makos_container_main() {
  local cmd="${1:-help}"
  if [[ $# -gt 0 ]]; then shift; fi

  case "$cmd" in
    build)
      build_image "$MAKOS_IMAGE" "$MAKOS_CONTAINERFILE"
      ;;
    shell)
      run_cpu "$MAKOS_IMAGE" -it bash
      ;;
    exec)
      [[ $# -gt 0 ]] || { usage; exit 2; }
      run_cpu "$MAKOS_IMAGE" "" "$@"
      ;;
    gpu)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      local gpus="$1"; shift
      run_gpu "$MAKOS_IMAGE" "$gpus" "" "$@"
      ;;
    gpu-shell)
      local gpus="${1:-0}"
      run_gpu "$MAKOS_IMAGE" "$gpus" -it bash
      ;;
    hw)
      [[ $# -ge 4 ]] || { usage; exit 2; }
      local gpus="$1" uverbs="$2" rdma_dev="$3"; shift 3
      run_hw "$MAKOS_IMAGE" "$gpus" "$uverbs" "$rdma_dev" "" "$@"
      ;;
    help|--help|-h)
      usage
      ;;
    *)
      usage
      exit 2
      ;;
  esac
}
