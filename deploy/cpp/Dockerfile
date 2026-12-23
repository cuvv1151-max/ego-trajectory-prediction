# The planner program and ONNX Runtime. The final image has no Python and no PyTorch.
#
#   docker build -t ego-planner deploy/cpp
#   docker run --rm -v FOLDER:/work ego-planner --model /work/planner.onnx --scenes /work/scenes --out /work/out
FROM python:3.13-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ make
RUN pip install --no-cache-dir --no-deps --target /runtime onnxruntime==1.32.0
COPY . /src
RUN cmake -S /src -B /build && cmake --build /build --parallel && ctest --test-dir /build --output-on-failure

FROM debian:bookworm-slim
COPY --from=build /build/ego_planner /usr/local/bin/
COPY --from=build /runtime/onnxruntime/capi/libonnxruntime.so.1.32.0 /usr/local/lib/libonnxruntime.so
ENTRYPOINT ["ego_planner", "--runtime", "/usr/local/lib/libonnxruntime.so"]
