# Image Linux avec H2Pack modifié (arbres pca / apd / 2means, FPS + vérification, repli, admissibilité kNN)
# et son interface Python pyh2pack.
#
# L'image contient seulement les outils ; H2Pack est compilé dans le dossier du dépôt monté dans le conteneur
# (scripts/build.sh), pour que les modifications du code C soient prises en compte. Depuis la racine du dépôt :
#   docker build -t h2pack-gp .
#   docker run --rm -it -v "${PWD}:/work" h2pack-gp bash scripts/build.sh
#   docker run --rm -it -p 8888:8888 -v "${PWD}:/work" h2pack-gp jupyter lab --ip=0.0.0.0 --no-browser --allow-root
#
# Dans GitHub Codespaces, cette image est construite automatiquement (.devcontainer/devcontainer.json),
# puis scripts/build.sh est lancé par postCreateCommand.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Compilateurs, BLAS / LAPACK, Python
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gfortran libopenblas-dev liblapacke-dev \
        python3 python3-dev python3-venv git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Environnement Python isolé (Ubuntu 24.04 interdit pip dans le Python système)
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir numpy scipy matplotlib setuptools ipykernel jupyterlab

WORKDIR /work
ENV PYTHONPATH=/work/H2Pack-master/pyh2pack:/work
# 20 threads OpenMP rendaient les temps erratiques sous WSL (note du 20 oct.) : à régler selon la machine
ENV OMP_NUM_THREADS=4
CMD ["bash"]
