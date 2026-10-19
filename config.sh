#!/bin/bash
# Paths used by every script in scripts/. Edit them before running anything.

# Real datasets in ImageFolder layout, used to train the teachers (squeeze):
#   $train_data_dir/<dataset>/train/<class>/*.{png,jpg,JPEG}
train_data_dir=/path/to/datasets

# Real test sets in ImageFolder layout, used for evaluation:
#   $val_dir/<dataset>/<class>/*
val_dir=/path/to/test_data

# Initial real patches (see README, "Initial patches"):
#   $patch_dir/<dataset>/<patch set>/<class:05d>/class<class:05d>_id<image id:05d>.jpg
patch_dir=/path/to/patches

# Everything produced by the pipeline goes here:
#   $Main_Data_Path/pretrained_models/<dataset>/...   teachers (squeeze)
#   $Main_Data_Path/generated_data/syn_data/...       synthetic images (recover)
#   $Main_Data_Path/generated_data/new_labels/...     soft labels (relabel)
#   $Main_Data_Path/generated_data/validate_output/... student checkpoints (validate)
Main_Data_Path=/path/to/soda_outputs

# <dataset> is one of: cifar100 tiny_imagenet imagenet-nette imagewoof imagenet1k
