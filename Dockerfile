# Linux environment to build and check HODLR_enhanced_V01 (same steps as on WSL / Ubuntu).
#   docker build -t hodlr-enhanced .
#   docker run --rm hodlr-enhanced                    (runs the self-checks)
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ cmake make python3 python3-dev python3-numpy python3-pybind11 pybind11-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/hodlr_enhanced
COPY . .
RUN rm -rf build build_win && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
CMD ["bash", "-c", "./build/test_enhanced && python3 python/test/test_enhanced.py"]
