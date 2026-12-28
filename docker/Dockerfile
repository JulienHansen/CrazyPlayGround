FROM nvcr.io/nvidia/isaac-lab:3.1.0

WORKDIR /workspace/crazyplayground 

COPY . . 

# Keep the image's torch/warp/numpy: unconstrained, pip may upgrade them past what Isaac Lab was built with
RUN /opt/isaaclab-venv/bin/python -m pip freeze | grep -iE '^(torch|torchvision|torchaudio|warp-lang|numpy)==' > /tmp/constraints.txt \
    && /opt/isaaclab-venv/bin/python -m pip install -c /tmp/constraints.txt -e "source/CrazyPlayGround[rl]"

ENTRYPOINT []
CMD ["bash"]