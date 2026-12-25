#!/usr/bin/env bash


set -e

echo "============================================================"
echo "Third Experiment: Generalization Across Sensitive Attributes"
echo "Running experiment 1/2"
echo "Method:  WGSAM (Our Method)"
echo "Dataset: HAM10000 Sex"
echo "============================================================"

python main.py \
  --experiment WGSAM \
  --dataset_name HAM10000 \
  --backbone cusResNet18 \
  --total_epochs 20 \
  --early_stopping 5 \
  --sensitive_name Sex \
  --batch_size 32 \
  --lr 5e-5 \
  --weight_decay 1e-4 \
  --sens_classes 2 \
  --output_dim 1 \
  --num_classes 1 \
  --val_strategy worst_auc \
  --rho 0.05 \
  --T_max 50 \
  --rs "[1]" \
  --log_freq 0

echo "Completed: WGSAM on HAM10000 Sex"
echo


echo "============================================================"
echo "Third Experiment: Generalization Across Sensitive Attributes"
echo "Running experiment 2/2"
echo "Method:  WGSAM (Our Method)"
echo "Dataset: HAM10000 Age"
echo "============================================================"

python main.py \
  --experiment WGSAM \
  --dataset_name HAM10000 \
  --backbone cusResNet18 \
  --total_epochs 20 \
  --early_stopping 5 \
  --sensitive_name Age \
  --batch_size 32 \
  --lr 5e-5 \
  --weight_decay 1e-4 \
  --sens_classes 2 \
  --output_dim 1 \
  --num_classes 1 \
  --val_strategy worst_auc \
  --rho 0.01 \
  --T_max 50 \
  --rs "[2]" \
  --log_freq 0

echo "Completed: WGSAM on HAM10000 Age"
echo


echo "============================================================"
echo "[Third Experiment: Generalization Across Sensitive Attributes] completed successfully."
echo "============================================================"
