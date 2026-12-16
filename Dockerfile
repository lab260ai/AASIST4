FROM cr.ai.cloud.ru/aicloud-base-images/cuda12.1-torch2-py310:0.0.36
USER root

RUN apt-get update && apt-get install -y \
    curl \
    gdb \
    htop \
    wget \
    && rm -rf /var/lib/apt/lists/*

RUN wget https://johnvansickle.com/ffmpeg/builds/ffmpeg-git-amd64-static.tar.xz && \
    wget https://johnvansickle.com/ffmpeg/builds/ffmpeg-git-amd64-static.tar.xz.md5 && \
    md5sum -c ffmpeg-git-amd64-static.tar.xz.md5 && \
    tar xvf ffmpeg-git-amd64-static.tar.xz && \
    mv ffmpeg-git-20240629-amd64-static/ffmpeg ffmpeg-git-20240629-amd64-static/ffprobe /usr/local/bin/

COPY requirements.txt .

RUN conda create -n as python=3.10 --no-default-packages -y 

SHELL ["conda",  "run", "-n", "as", "/bin/bash", "-c"]

RUN pip install "pip<24.1"
RUN pip install -r requirements.txt
RUN pip install omegaconf==2.3.0 hydra-core==1.3.2

USER user

WORKDIR /home/jovyan