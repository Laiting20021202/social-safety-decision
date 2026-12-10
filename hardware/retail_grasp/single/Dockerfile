FROM laiting-retail-station:gpu
COPY deps/ /opt/single-deps/
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
ENTRYPOINT ["/isaac-sim/python.sh", "/task/temporal.py"]
