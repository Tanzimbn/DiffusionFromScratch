#!/bin/bash

# Make sure to edit the paths and filenames for your case!
python -m src.test.test_vae \
  --ckpt mlflow_artifacts/vae_checkpoint_epoch_1700.pth \
  --test_folder figures/input \
  --max_images 5