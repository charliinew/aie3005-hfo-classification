# Cluster guide

School of AI compute cluster, web platform (campus network or VPN only): http://10.27.126.1:30084/
Login: CUHKSZ ID and password.

The quota is in **compute hours per person** (about 200 to 300 h each). It is consumed while a
development environment is running, even when it is idle. Our models are small: the whole project
should need far less than that, as long as environments are released after use.

Items marked _to check_ are still open in issue #2.

## First time
1. **Storage.** Data management > Storage management > New storage. Wait until its status is Normal.
   Inside the environment it is mounted at **`/ai/temp`** (network disk, shown as
   `eds.com:/GPU/storage/pvc-...` by `df -h`). Keep the repository and the data there: the system
   disk `/` is wiped at each release.
2. **Development environment.** Development environment > New environment.
   - Basic information: name and access password (root user, used for SSH).
   - Image: `pytorch-gpu` with **`cuda_13.2_26.05-py3`** (Python 3.12).
     **Do not use `1.13.1-cuda11.4-py38`**: its PyTorch sees the RTX 5090 but cannot compute on it
     (`sm_120 is not compatible with the current PyTorch installation`, it stops at `sm_86`), and
     newer PyTorch versions do not exist for its Python 3.8.
   - Resources: `1vGPU*5090` (shared GPU, about 8 GB of GPU memory, enough for our models) or
     `1*GPU*5090` (full GPU, 32 GB). 24 CPU cores and 32 GB RAM in both cases. Only `1*GPU*5090`
     was offered on 15 December.
     _To check: whether both count the same against the quota._
   - Data storage: select the storage created above, mounted at `/ai/temp`.
   - Open ports: leave empty. An environment created with a port (internal `2222`) failed
     (申请失败); the same one without a port started.
   - Billing: the **Postpaid** tab. The default tab is a prepaid purchase (1 week), which would
     reserve far more hours than needed. Then Create.
3. When the status is Running, open **Mlab** (Jupyter). New > Terminal for a shell. The prompt starts
   with `root@ai`: commands for the cluster go there, not in a terminal on your own computer.
4. **Check the GPU** in that terminal:
   ```bash
   nvidia-smi
   python -c "import torch; x = torch.randn(1000, 1000, device='cuda'); print(torch.__version__, torch.cuda.get_device_name(), (x @ x).sum().item())"
   ```
   The second command must print a number within a few seconds, without any `sm_120` warning.
   Checked on 15 December: torch `2.12.0a0+...nv26.05` (NVIDIA build), RTX 5090, 32 GB.
   With `1*GPU`, `nvidia-smi` shows only our GPU. On 11 December it listed all 8 RTX 5090 of the
   node. _To check: which GPU is ours with `1vGPU`._
5. **Repository and data**, once, on the storage:
   ```bash
   cd /ai/temp
   git clone https://github.com/charliinew/aie3005-hfo-classification.git
   cd aie3005-hfo-classification
   pip install --no-deps -e .
   pip install numpy scipy pandas pyarrow scikit-learn matplotlib huggingface_hub pyyaml tqdm
   python -c "import torch, hfo; print(torch.__version__, torch.cuda.is_available())"
   HF_ENDPOINT=https://hf-mirror.com python scripts/download_data.py
   python scripts/download_data.py --check
   ```
   `--no-deps` and the explicit list leave out `torch`: the image's torch is a pre-release NVIDIA
   build, which a plain `pip install -e .` could replace with a standard torch that does not run on
   the RTX 5090. PyPI is reachable without a mirror.
   GitHub is reachable from the cluster, but Hugging Face is not
   (`httpx.ConnectError: [Errno 99] Cannot assign requested address`): the `HF_ENDPOINT` mirror is
   needed. `--check` must show 34 recordings and 27,589 candidates.

## SSH access (does not work yet)
Mlab is enough. Tried on 15 December: the environment page gives `ssh root@10.0.1.158 -p 36434`,
but `10.0.1.x` is internal to the cluster (`No route to host` from the campus network), and the
same port on `10.27.126.1` is refused. An SSH server already runs in the image (started with the
environment). Opening a port at creation made the environment fail (see above). Steps from
11 December, kept for reference:
1. On the environment page, open a port: name of your choice, **internal port `2222`**. The platform
   gives the external port (for example `31081`). It changes if the environment is recreated.
2. In the Mlab terminal, start the SSH server (again after each release):
   ```bash
   ssh-keygen -A          # host keys, missing in the image
   mkdir -p /run/sshd
   /usr/sbin/sshd -p 2222
   ps aux | grep sshd     # must show "sshd -p 2222"
   ```
   If the root password is unknown, set one with `passwd`.
3. From your own computer:
   ```bash
   ssh -p <external port> root@10.27.126.1
   ```
   `Connection refused` means that the server is not running on port 2222 (step 2), or that the
   environment is on another address: look for an IP next to the port on the environment page.
   _To check: SSH login end to end, and which address to use._

## Every session
```bash
cd /ai/temp/aie3005-hfo-classification
git pull
pip install --no-deps -e .
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
# long runs: survive closing the browser
tmux new -s run              # or: nohup ... > runs/log.txt 2>&1 &
```
_To check: that a process started with `tmux` or `nohup` survives closing the browser._

**Copying results back.** Downloads from the Jupyter file browser stayed stuck at 100 % in one
browser (even for a 1 KB file) and worked in Safari. Archive the runs first:
`tar czf runs_grid.tgz --exclude=best.pt runs/` (118 MB for the grid).

Files named `.!!!<random>.doc`, `.cpp`, `.xls`, `.db` appear in every folder of the storage. They
are not ours (probably decoys of the platform's security software): do not commit or copy them.

When the runs are done: **More > Release (回收)** on the environment, so it stops using the quota.
After a release, the SSH server has to be started again. _To check: that the files on `/ai/temp`
stay after a release._

## Open questions (issue #2)
- Where the remaining quota is shown.
- `1vGPU` vs `1*GPU`: quota cost, and which GPU is ours.
- Saving a custom image (Build image, 制作镜像) after installing our dependencies, to avoid
  reinstalling them each session.

## Experiment queue
Runs a list of configs one after another in the background (`nohup`), so the queue survives closing
the browser (checked on 15 December). Each config is passed to `python -m hfo.train` with the options after `--` (default
`--cv`); the log goes to `runs/queue_<time>.log`.
```bash
scripts/run_experiments.sh configs/cnn1d_hfo.yaml configs/cnn2d_cwt_hfo.yaml -- --cv --seeds 0 1 2 --resume
tail -f runs/queue_*.log
python -m hfo.aggregate runs/          # runs/results.csv + hours per device + best configs
```
`--resume` skips the seeds already done for a config, so a stopped queue can be started again with
the same command. A failed config is marked `FAILED` in the log and the queue goes on.

### Hyperparameter search (issue #19)
Grid lr {3e-4, 1e-3, 3e-3} x dropout {0.1, 0.3, 0.5} x width {0.5, 1, 2} (channels multiplied by
the width), CNN 1D and CNN 2D CWT on the HFO band, 3 seeds: 54 configs, 162 `--cv` runs.
```bash
cd /ai/temp/aie3005-hfo-classification && git pull && pip install -e .
python -m hfo.preprocess --band hfo                 # once, if data/processed/ is missing
python -m hfo.tfr --band hfo --kind cwt
python scripts/make_grid.py configs/cnn1d_hfo.yaml configs/cnn2d_cwt_hfo.yaml   # configs/grid/
scripts/run_experiments.sh configs/grid/*.yaml -- --cv --seeds 0 1 2 --resume
```
Set **`export OMP_NUM_THREADS=4`** first. Without it, PyTorch spreads every small CPU operation
over all cores and a CNN 1D `--cv` run takes 2 min 44 s with the GPU at 21 %; with it, 37 s. The
GPU is still far from full, so 3 queues run side by side (a few seconds apart, the log name has the
time to the second):
```bash
export OMP_NUM_THREADS=4
scripts/run_experiments.sh configs/grid/cnn1d_hfo_*.yaml -- --cv --seeds 0 1 2 --resume; sleep 2
scripts/run_experiments.sh configs/grid/cnn2d_cwt_hfo_*_w0.5.yaml configs/grid/cnn2d_cwt_hfo_*_w1.yaml -- --cv --seeds 0 1 2 --resume; sleep 2
scripts/run_experiments.sh configs/grid/cnn2d_cwt_hfo_*_w2.yaml -- --cv --seeds 0 1 2 --resume
```
The grid took 63 min of wall time this way. The same seed does not give exactly the same result on
CUDA (about 0.002 of OOF AUC).
The choice is made on the out-of-fold AUC (mean over seeds), never on the test metrics.

When the queue is done: `python -m hfo.aggregate runs/`, add a line below with the hours it prints,
copy back `runs/results.csv` and the `*_cv_*` folders (without `best.pt` if space is short), then
**release the environment**.

## GPU time log
| Date | Who | Runs | GPU hours |
|---|---|---|---|
| 2026-12-15 | Charles | grid #19: 162 `--cv` runs (54 configs × 3 seeds), 3 queues | 2.30 (1 h 03 wall) |
