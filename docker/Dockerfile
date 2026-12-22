FROM nvcr.io/nvidia/isaac-lab:3.1.0

WORKDIR /workspace/crazyplayground 

COPY . . 

RUN /opt/isaaclab-venv/bin/python -m pip install -e "source/CrazyPlayGround[rl]"

ENTRYPOINT []
CMD ["bash"]