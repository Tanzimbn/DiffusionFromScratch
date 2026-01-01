#!/bin/bash

# Make sure to edit the paths and filenames for your case!
python -m src.test.test_vae_unet \
  --ckpt_vae mlflow_artifacts/vae_checkpoint_epoch_1700.pth \
  --ckpt_unet checkpoints/new/checkpoint_epoch_2999.pth \
  --max_images 40