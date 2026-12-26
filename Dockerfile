# Uncertainty-aware 3D Object-Level Mapping with Deep Shape Priors (ICRA 2024): README demo.
#
#   docker/fetch_data.sh "$PWD/data"   # authors' chair weights + ScanNet mini subset (Google Drive)
#   docker build -t uncertainshape:demo .
#   mkdir -p out
#   docker run --rm --init --gpus all --user "$(id -u):$(id -g)" \
#     -v "$PWD/data":/opt/app/data:ro -v "$PWD/out":/output uncertainshape:demo
#
# Options: -e VIEWS=1 (number of views, default 10), -e SEED=2 (default 1).
# Needs an NVIDIA GPU. pytorch3d (README) is not installed: no file of the repository imports it. Only
# docker/suggested_fixes.patch (not applied here) needs it. The image contains no data.
FROM python:3.9-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libgl1-mesa-dri libglib2.0-0 libgomp1 libegl1 libx11-6 xauth xvfb \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==1.13.1+cu116 torchvision==0.14.1+cu116 \
      --index-url https://download.pytorch.org/whl/cu116 --extra-index-url https://pypi.org/simple
RUN pip install --no-cache-dir numpy==1.23.5 scipy==1.10.1 open3d==0.17.0 trimesh==3.23.5 \
      scikit-image==0.19.3 plyfile==0.9 h5py==3.8.0 wandb==0.15.12 opencv-python-headless==4.7.0.72 \
      numpy-quaternion==2022.4.3 matplotlib==3.7.1 addict==2.3.0 tqdm==4.65.0 imageio==2.31.1 \
      pandas==1.5.3 "setuptools<70"

# softpipe: with Mesa's default llvmpipe under Xvfb, Open3D's capture_screen_image is all black.
ENV GALLIUM_DRIVER=softpipe WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp MPLCONFIGDIR=/tmp/mpl
WORKDIR /opt/app
COPY . /opt/app
RUN useradd --create-home demo && mkdir -p /output /opt/app/data && chown demo /output
USER demo
CMD ["docker/run_demo.sh"]
