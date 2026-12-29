# syntax=docker/dockerfile:1
# Container image for Basalt, the local inference engine for Qwen3.8-Flash-Next.
#
# Multi-stage: the engine is compiled in the CUDA devel image, the runtime image
# carries only the CUDA runtime libraries plus the Python server.
#
# Built by .github/workflows/basalt-image.yml and published to
# ghcr.io/magikfly/basalt. Upstream jesdga95/basalt added its own container
# definition on 2026-11-08; this file stays separate because it must compile in
# the same path the runtime serves from (BASALT_SOURCE_DIR below), stamp the
# engine build id, and take the config and the model pack as mounts. Upstream's
# Dockerfile is the reference for what a runtime image needs, and drifting from it
# quietly is what broke the nightly build on 2026-12-15.
#
# Three upstream facts this file depends on:
#   - src/program/generate.cpp hardcodes BASALT_SOURCE_DIR (the CMake source
#     directory, resolved at COMPILE time) and `basalt serve` chdirs into it to
#     launch the Python server. The build stage therefore compiles in /opt/basalt,
#     the exact path the runtime image serves from - a mismatch is a hard
#     `cannot enter the source tree` failure at startup.
#   - CMakeLists.txt sets RUNTIME_OUTPUT_DIRECTORY to ${CMAKE_SOURCE_DIR}/bin for
#     basalt, basalt-bench and basalt-probe, so binaries land in the SOURCE tree's
#     bin/, not build/bin/. basalt-vision comes from add_subdirectory(tools/vision).
#   - serve/engine/modelfile.py looks for basalt-vision as a sibling of the engine
#     binary, so all four have to share one directory.
#
# There is no GPU on a build runner, so nothing here executes the engine. The
# checks below verify what this file can actually get wrong: every shipped binary
# existing, the runtime image resolving every library the engine links, and the
# Python server importing from the copied tree.

# CUDA the image is built on and runs on: one line, used by both FROM lines,
# which is the pattern upstream uses itself (its ARG CUDA_TAG). Upstream CI
# compiles and tests against 13.0.2 - release.yml CUDA_VERSION, the value
# cmake/requirements.cmake takes as the floor - while the container upstream
# ships is 13.4.3. The 13.2.1 named here until 2026-12-15 was covered by
# neither, which is the position worth leaving.
#
# Not a cosmetic bump: the engine links cuBLAS from the RUNTIME image, so this
# version decides which library the decoder actually runs on. That is why a
# base change goes in its own commit rather than riding along with a nightly,
# and why the host driver matters: upstream asks for the R580 branch or newer,
# this box runs 620.70.06 (CUDA UMD 13.5) on an RTX PRO 5000 Blackwell.
#
# basalt-image.yml carries the same version in its env block and passes it
# here AND into the org.opencontainers.image.base.name label, so the recipe
# and the provenance label cannot disagree again. The value below is the
# fallback for a plain docker build of this fork.
ARG CUDA_TAG=13.4.3

# ---------------------------------------------------------------- build stage
FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS build

# python3 because uv builds the server's venv on it (UV_PYTHON in the build
# below): .venv/bin/python ends up a symlink to /usr/bin/python3, so the runtime
# stage has to carry that interpreter at the same path. Both stages are
# Ubuntu 24.04, so their pythons are the same version.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      ninja-build \
      git \
      python3 \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt
COPY . .

# ------------------------------------------------------- CUDA minimum stub
# cmake/requirements.cmake reads the oldest CUDA a build accepts from
# .github/workflows/release.yml's CUDA_VERSION and stops the configure when that
# file names none. basalt-image.yml pins .github/ to this fork's own copies so no
# upstream-authored workflow can ever run here holding packages:write, and this
# fork carries no release.yml - so the merged build tree has no CUDA minimum to
# read and every configure would die with "release.yml names no CUDA_VERSION".
# Write the single line that check reads, from the value CI took off the upstream
# commit being built. It exists only inside this build container; nothing here is
# pushed to GitHub. The 13.0 fallback covers a plain `docker build .` of this fork.
ARG CUDA_MIN=13.0
RUN set -eu; \
    if [ -f .github/workflows/release.yml ]; then \
      echo "release.yml present: leaving the CUDA minimum as the tree sets it"; \
    else \
      mkdir -p .github/workflows; \
      printf 'name: cuda-minimum\nenv:\n  CUDA_VERSION: "%s"\n' "${CUDA_MIN}" \
        > .github/workflows/release.yml; \
      echo "wrote .github/workflows/release.yml with CUDA_VERSION ${CUDA_MIN}"; \
    fi

# --------------------------------------------------------------- build stamp
# BASALT_VERSION comes from CMakeLists.txt's project() version. The engine prints
# it in its INFO line and serve/engine/process.py hands that to the web UI as
# Hardware > Engine > Build. Upstream keeps it at 0.0.1, so every night's image
# claims to be the same build; CI passes the upstream commit this tree was merged
# from and it is compiled in as 0.0.1+8d73a394 - the same 12 hex characters as the
# immutable upstream-<sha12> tag, so the number on screen names the code running.
#
# Rewritten in the build context only; nothing here is pushed to GitHub. If
# upstream reformats that line the stamp is dropped with a warning rather than
# failing the image build - a display string must not block the engine update
# riding with it. The strings check further down covers the other direction: a
# stamp that was asked for and did not reach the binary fails the build.
ARG BASALT_BUILD_ID=""
RUN set -eu; \
    if [ -z "${BASALT_BUILD_ID}" ]; then \
      echo "no BASALT_BUILD_ID - version left as upstream defines it"; \
      : > /tmp/build_id; \
    elif cp CMakeLists.txt /tmp/CMakeLists.orig && \
      awk -v id="${BASALT_BUILD_ID}" 'index($0,"BASALT_VERSION") && index($0,"@PROJECT_VERSION@") { gsub(/@PROJECT_VERSION@/, id) } { print }' \
        /tmp/CMakeLists.orig > CMakeLists.txt && \
      ! cmp -s /tmp/CMakeLists.orig CMakeLists.txt; then \
      echo "stamped BASALT_VERSION=${BASALT_BUILD_ID} (generated version header)"; \
      printf '%s' "${BASALT_BUILD_ID}" > /tmp/build_id; \
    elif cp /tmp/CMakeLists.orig CMakeLists.txt && \
      sed 's/BASALT_VERSION="${PROJECT_VERSION}"/BASALT_VERSION="'"${BASALT_BUILD_ID}"'"/' \
        /tmp/CMakeLists.orig > CMakeLists.txt && \
      ! cmp -s /tmp/CMakeLists.orig CMakeLists.txt; then \
      echo "stamped BASALT_VERSION=${BASALT_BUILD_ID} (legacy define)"; \
      printf '%s' "${BASALT_BUILD_ID}" > /tmp/build_id; \
    else \
      cp /tmp/CMakeLists.orig CMakeLists.txt; \
      echo "WARNING: BASALT_VERSION line not in the expected shape; using the upstream version"; \
      : > /tmp/build_id; \
    fi

# arch 120 (Blackwell) is the only architecture Basalt builds for; CMakeLists.txt
# hard-fails on anything else. Compiling needs no GPU.
# Which models get compiled in. Required since upstream added
# cmake/models.cmake: a configure that leaves BASALT_MODELS out stops with a
# FATAL_ERROR. "all" follows BASALT_BUILTIN_MODELS, which is what every
# image published before that change already contained, so adopting it drops
# nothing. Narrow it to a semicolon list of architecture ids to cut build time
# on a host that serves one model.
ARG BASALT_MODELS=all
# The build also makes the server's Python environment: cmake/python_env.cmake
# registers `uv sync --locked` as an ALL target, which creates /opt/basalt/.venv
# from pyproject.toml and uv.lock - the only Python pin list upstream maintains.
# UV_PYTHON pins that venv to the image's own interpreter: a Python uv downloaded
# for itself would sit under the builder's home, never reach the runtime stage,
# and leave .venv/bin/python dangling. uv itself is fetched by that cmake file
# (pinned release, SHA256-checked) when it is not already on PATH.
RUN cmake -S . -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TESTING=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DBASALT_MODELS="${BASALT_MODELS}" \
    && UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never \
       cmake --build build -j"$(nproc)"

# Collect what the build shipped. cmake/platform.cmake's basalt_ship_to_bin() is
# the one place that decides which program lands in the source tree's bin/, so
# bin/ is itself the manifest: copy the directory. The previous hardcoded name
# list turned any upstream rename into a red build - basalt-probe is gone in the
# 0.7.x line and basalt-device arrived, neither visible from this file.
#
# Two names stay required, not optional: the engine, and the encoder
# serve/engine/modelfile.py looks for beside it. The venv is required too, since
# `basalt serve` cannot start without it.
RUN set -eux; \
    for b in basalt basalt-vision; do \
      test -x "/opt/basalt/bin/$b" \
        || { echo "MISSING: bin/$b was not produced by the build"; exit 1; }; \
    done; \
    test -x /opt/basalt/.venv/bin/python \
      || { echo "MISSING: no .venv; cmake/python_env.cmake did not run"; exit 1; }; \
    mkdir -p /artifacts; \
    cp -a /opt/basalt/bin /artifacts/bin; \
    ls -l /artifacts/bin

# Proof the stamp survived compilation. Without it the Build field would report
# a commit that the binary is not built from, which is worse than 0.0.1.
RUN set -eu; \
    id="$(cat /tmp/build_id)"; \
    if [ -z "$id" ]; then echo "no build id to verify"; exit 0; fi; \
    if ! command -v strings >/dev/null 2>&1; then \
      echo "WARNING: no strings(1) on the builder; the build id is unverified"; exit 0; \
    fi; \
    strings /artifacts/bin/basalt | grep -qF "$id" \
      || { echo "BUILD ID $id did not reach the engine binary"; exit 1; }; \
    echo "verified: bin/basalt reports version $id"

# ------------------------------------------------------------- runtime stage
FROM nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04 AS runtime

# python3 is what the copied venv's bin/python points at. No pip and no venv
# module: the environment arrives complete from the build stage, and a uv-made
# venv ships neither.
#
# The four FFmpeg libraries are dlopened for video input (src/vision/ffmpeg_api.cpp
# loads avutil, avcodec and swscale as companions of avformat), so they appear in
# no binary's ldd output and nothing here can prove they work. Upstream's runtime
# stage names these same Ubuntu 24.04 packages; without them the engine serves
# text and images and refuses video.
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 \
      ca-certificates \
      libavcodec60 \
      libavformat60 \
      libavutil58 \
      libswscale7 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt

# The venv lives at /opt/basalt/.venv on purpose: src/platform/system.cpp looks
# for <src_dir>/.venv/bin/python, so `basalt serve` finds the interpreter with no
# --python flag at all. Both stages use this exact top directory because the
# venv's own scripts name it absolutely.
#
# It is made in the build stage by cmake/python_env.cmake from pyproject.toml and
# uv.lock, the only Python pin list upstream maintains. This stage used to
# pip-install a requirements.txt that upstream has since deleted, which is what
# failed the 2026-12-15 nightly build. Both pin files travel with the image so the
# environment stays auditable and rebuildable by hand.
COPY --from=build /opt/basalt/.venv /opt/basalt/.venv
COPY --from=build /opt/basalt/pyproject.toml \
                  /opt/basalt/uv.lock \
                  /opt/basalt/

# serve/ adds its own parent and a sibling tools/ dir to sys.path, so the
# repo-root layout has to be preserved.
COPY --from=build /artifacts/bin/ ./bin/
COPY --from=build /opt/basalt/serve ./serve/
COPY --from=build /opt/basalt/tools ./tools/
COPY --from=build /opt/basalt/data ./data/

ENV PYTHONPATH=/opt/basalt

RUN set -eux; \
    test -x bin/basalt; \
    test -x bin/basalt-vision; \
    unresolved="$(ldd bin/basalt bin/basalt-vision | awk '/not found/ {print}')"; \
    test -z "$unresolved" || { echo "unresolved libraries in the runtime image:"; echo "$unresolved"; exit 1; }; \
    test -f pyproject.toml; \
    test -f uv.lock; \
    .venv/bin/python -c "import serve.server, serve.frontend; print('server imports ok')"; \
    .venv/bin/python -c "import importlib.metadata as m; n = len(list(m.distributions())); print(n, 'distributions in the venv'); exit(0 if n else 1)"

# Provenance record beside the engine binary. serve/engine/process.py reads
# bin/BUILD.json for the version at startup - the engine's own INFO line wins, so
# this file is the fallback and the machine-readable copy. It answers "which
# commit is this box running" with a docker exec, no registry query:
#   docker exec basalt cat /opt/basalt/bin/BUILD.json
ARG BASALT_BUILD_ID=""
ARG UPSTREAM_SHA=""
ARG CI_RUN=""
ARG CI_BUILDTIME=""
RUN set -eu; \
    if [ -z "${UPSTREAM_SHA}" ]; then echo "no build metadata passed - skipping bin/BUILD.json"; exit 0; fi; \
    printf '{\n  "version": "%s",\n  "upstream_repo": "jesdga95/basalt",\n  "upstream_commit": "%s",\n  "ci_run": "%s",\n  "built": "%s",\n  "cuda_arch": "120"\n}\n' \
      "${BASALT_BUILD_ID}" "${UPSTREAM_SHA}" "${CI_RUN}" "${CI_BUILDTIME}" > bin/BUILD.json; \
    cat bin/BUILD.json

# The model pack and basalt_config.json are NOT baked in. Mount them, and keep
# whatever path the config's "model" key names reachable inside this container.
#   -v /path/to/basalt_config.json:/work/basalt_config.json:ro \
#   -v /path/to/models:/work/models:ro
EXPOSE 8080

ENTRYPOINT ["/opt/basalt/bin/basalt"]
CMD ["--help"]
