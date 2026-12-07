### CERTH-ITI-VCL3D
### Author: petros.drakoulis@iti.gr

# INHERIT FROM BASE IMAGE
FROM nvcr.io/nvidia/cuda:11.6.0-cudnn8-devel-ubuntu20.04

# INSTALL BASICS, PYTHON and PIP
ENV DEBIAN_FRONTEND=noninteractive
RUN apt update && apt upgrade -y; exit 0
RUN apt-get update && apt-get upgrade
RUN apt install -y software-properties-common
RUN add-apt-repository -y ppa:deadsnakes/ppa
RUN apt-get install -y python3.12-dev
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1
RUN apt install -y curl
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12
RUN apt install -y iputils-ping
RUN apt install -y nano
RUN apt install -y unzip
RUN apt install -y net-tools

# INSTALL PYTHON PACKAGES
RUN pip install --upgrade pip
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
ADD requirements.txt /
RUN pip install -r ./requirements.txt

# MAKE CONTAINER FILESYSTEM
ADD exec /
ADD core.py /
ADD service_main.py /
ADD model /model
ADD key.pem /
ADD cert.pem /

# SET EXECUTION STARTING POINT
RUN chmod +rx /exec
ENTRYPOINT ["bash", "/exec"]

# PORT-FORWARDING
EXPOSE 5044
