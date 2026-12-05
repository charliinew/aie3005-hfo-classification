# Cluster guide

School of AI compute cluster, web platform (campus network only): http://10.27.126.1:30084/
Login: CUHKSZ ID and password.

The quota is in **compute hours per person** (about 200 to 300 h each). It is consumed while a
development environment is running, even when it is idle. Our models are small: the whole project
should need far less than that, as long as environments are released after use.

Items marked _to check_ are verified in issue #2.

## First time
1. **Storage.** Data management > Storage management > New storage. Wait until its status is Normal.
   Persistent data must be saved on this storage disk, not on the system disk.
2. **Development environment.** Development environment > New environment.
   - Basic information: name and access password (root user, SSH access).
   - Image: `pytorch-gpu` with **`cuda_13.2_26.05-py3`**. Do not use `1.13.1-cuda11.4-py38`: it is
     too old for the RTX 5090 (Blackwell needs CUDA 12.8 or later and a recent PyTorch).
   - Resources: `1vGPU*5090` (shared GPU, about 8 GB of GPU memory, enough for our models) or
     `1*GPU*5090` (full GPU, 32 GB). 24 CPU cores and 32 GB RAM in both cases.
     _To check: whether both count the same against the quota._
   - Data storage: select the storage created above.
   - Billing: Post-paid. Then Create.
3. When the status is Running, open **Mlab** (Jupyter). New > Terminal for a shell.

## Every session
```bash
cd <storage mount>/aie3005-hfo-classification   # to check: mount path
git pull
pip install -e .            # keeps the image's CUDA torch
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
# long runs: survive closing the browser
tmux new -s run              # or: nohup ... > runs/log.txt 2>&1 &
```
When the runs are done: **More > Release (回收)** on the environment, so it stops using the quota.

## Open questions (issue #2)
- Internet access from the environment (`pip install`, Hugging Face download). If none: copy data
  with scp to the storage (scp user `root`) or with the Jupyter upload button.
- Storage mount path inside the environment.
- Where the remaining quota is shown.
- Saving a custom image (Build image, 制作镜像) after installing our dependencies, to avoid
  reinstalling them each session.

## GPU time log
| Date | Who | Runs | GPU hours |
|---|---|---|---|
