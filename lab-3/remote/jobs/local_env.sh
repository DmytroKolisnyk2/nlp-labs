# Sourced by the jobs. /workspace is a network volume on which starting Python (thousands of small files) takes
# minutes; 027_local_env builds the same locked environment and a copy of the model cache on the local disk.
if [ -f /root/venv_done ]; then export UV_PROJECT_ENVIRONMENT=/root/venv HF_HOME=/root/hf; fi
