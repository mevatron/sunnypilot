#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
extension_suffix="$(${python_bin} -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
venv="${repo_root}/.venv"

if [[ ! -x "${venv}/bin/python" ]]; then
  echo "Missing .venv; run 'uv sync --frozen' first" >&2
  exit 1
fi

needs_build() {
  local output="$1"
  shift
  local dependency
  for dependency in "$@"; do
    if [[ ! -e "${output}" || "${dependency}" -nt "${output}" ]]; then
      return 0
    fi
  done
  return 1
}

read -r -a python_includes <<< "$(python3-config --includes)"

params_output="${repo_root}/common/params_pyx${extension_suffix}"
params_sources=(
  "${repo_root}/common/params_pyx.cpp"
  "${repo_root}/common/params.cc"
  "${repo_root}/common/util.cc"
  "${repo_root}/common/swaglog.cc"
)
params_dependencies=(
  "${params_sources[@]}"
  "${repo_root}/common/params.h"
  "${repo_root}/common/params_keys.h"
  "${repo_root}/common/queue.h"
  "${repo_root}/common/swaglog.h"
  "${repo_root}/common/util.h"
  "${repo_root}/cereal/gen/cpp/log.capnp.h"
  "${repo_root}/sunnypilot/common/version.h"
  "${repo_root}/system/hardware/hw.h"
)

if needs_build "${params_output}" "${params_dependencies[@]}"; then
  json11_install="$(${venv}/bin/python -c 'import importlib.metadata as m; print(m.distribution("json11").locate_file("json11/install"))')"
  capnproto_install="$(${venv}/bin/python -c 'import importlib.metadata as m; print(m.distribution("capnproto").locate_file("capnproto/install"))')"
  read -r -a zmq_flags <<< "$(pkg-config --cflags --libs libzmq)"

  echo "Building host-native ${params_output#"${repo_root}/"}"
  c++ -O2 -shared -std=c++17 -fPIC -fopenmp \
    "${python_includes[@]}" \
    -I"${repo_root}" \
    -I"${capnproto_install}/include" \
    -I"${json11_install}/include" \
    "${params_sources[@]}" \
    -L"${json11_install}/lib" -ljson11 \
    "${zmq_flags[@]}" \
    -o "${params_output}"
fi

msgq_sources=(
  "${repo_root}/msgq_repo/msgq/ipc.cc"
  "${repo_root}/msgq_repo/msgq/event.cc"
  "${repo_root}/msgq_repo/msgq/impl_msgq.cc"
  "${repo_root}/msgq_repo/msgq/impl_fake.cc"
  "${repo_root}/msgq_repo/msgq/msgq.cc"
)
ipc_output="${repo_root}/msgq_repo/msgq/ipc_pyx${extension_suffix}"
ipc_sources=("${repo_root}/msgq_repo/msgq/ipc_pyx.cpp" "${msgq_sources[@]}")

if needs_build "${ipc_output}" "${ipc_sources[@]}"; then
  echo "Building host-native ${ipc_output#"${repo_root}/"}"
  c++ -O2 -shared -std=c++17 -fPIC \
    "${python_includes[@]}" \
    -I"${repo_root}" -I"${repo_root}/msgq_repo" \
    "${ipc_sources[@]}" \
    -pthread \
    -o "${ipc_output}"
fi

visionbuf_source="${repo_root}/msgq_repo/msgq/visionipc/visionbuf.cc"
if [[ -e /dev/ion ]]; then
  visionbuf_source="${repo_root}/msgq_repo/msgq/visionipc/visionbuf_ion.cc"
fi

visionipc_output="${repo_root}/msgq_repo/msgq/visionipc/visionipc_pyx${extension_suffix}"
visionipc_sources=(
  "${repo_root}/msgq_repo/msgq/visionipc/visionipc_pyx.cpp"
  "${repo_root}/msgq_repo/msgq/visionipc/visionipc.cc"
  "${repo_root}/msgq_repo/msgq/visionipc/visionipc_server.cc"
  "${repo_root}/msgq_repo/msgq/visionipc/visionipc_client.cc"
  "${visionbuf_source}"
  "${msgq_sources[@]}"
)

if needs_build "${visionipc_output}" "${visionipc_sources[@]}"; then
  echo "Building host-native ${visionipc_output#"${repo_root}/"}"
  c++ -O2 -shared -std=c++17 -fPIC \
    "${python_includes[@]}" \
    -I"${repo_root}" -I"${repo_root}/msgq_repo" \
    "${visionipc_sources[@]}" \
    -pthread \
    -o "${visionipc_output}"
fi
