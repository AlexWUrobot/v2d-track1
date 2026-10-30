FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel
ENV DEBIAN_FRONTEND=noninteractive TORCH_CUDA_ARCH_LIST="12.0" FORCE_CUDA=1
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 build-essential && rm -rf /var/lib/apt/lists/*
COPY req.txt /tmp/req.txt
RUN pip install --no-cache-dir "numpy<2" cython && pip install --no-cache-dir -r /tmp/req.txt && pip install --no-cache-dir --no-build-isolation cython_bbox
RUN pip install --no-cache-dir --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
ENV PYTHONPATH=/gvhmr
WORKDIR /gvhmr
