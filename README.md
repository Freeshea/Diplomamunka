# Robust CLIP-Based Detection of Out-of-Distribution (OOD) Data

This repository contains the code of my work related to CMA-OoDD and robust OOD detection.

## Running Inference (Slurm)

To run inference on a Slurm cluster, submit the job using the example batch script below. Make sure to update the Conda environment path, checkpoint location, and log directories to match your local setup.

### Example Slurm Script (`run_inference.sh`)

```bash
#!/bin/bash
#SBATCH --job-name=CMA_MOS
#SBATCH --output=LOGS/cma_output_MOS.log
#SBATCH --error=LOGS/cma_error_MOS.log

#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4

# Activate Conda environment
source /path/to/anaconda/bin/activate
conda activate /path/to/conda/envs/cma

# Improve memory usage
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -n 65535

# Run inference (+ specific arguments for inference)
python CMA-OoDD/inference.py \
    --loader mos \
    --ckpt ckpt/CMA-ckpt.pt
```

### Submitting the Job

```bash
sbatch (--nodelist=deep00) run_inference.sh
```
