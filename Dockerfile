FROM docker.io/library/ubuntu:24.04

# What the PyQt6 wheel leaves to the system: the xcb libraries, OpenGL and a font.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates fonts-dejavu-core \
        libgl1 libegl1 libglib2.0-0 libdbus-1-3 libfontconfig1 \
        libx11-xcb1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
        libxcb-keysyms1 libxcb-render-util0 libxcb-randr0 libxcb-shape0 libxcb-sync1 \
        libxcb-xfixes0 libxcb-xkb1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.4 /uv /usr/local/bin/uv

# Under /opt: Apptainer mounts the user's home over the image's.
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/trackanno \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

# EXTRA=cpu leaves out the CUDA wheels.
ARG EXTRA=""
WORKDIR /src
COPY pyproject.toml uv.lock .python-version README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable ${EXTRA:+--extra $EXTRA}

ENV PATH=/opt/trackanno/bin:$PATH
WORKDIR /
ENTRYPOINT ["trackanno"]
