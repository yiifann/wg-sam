#!/usr/bin/env bash


set -e

echo "============================================================"
echo "First Experiment: Comparison with Existing Methods"
echo "Running experiment 1/3"
echo "Method:  WGSAM (Our Method)"
echo "Dataset: PAPILA"
echo "============================================================"

python main.py \
  --experiment WGSAM \
  --dataset_name PAPILA \
  --backbone cusResNet18 \
  --total_epochs 50 \
  --early_stopping 10 \
  --sensitive_name Sex \
  --batch_size 32 \
  --lr 5e-5 \
  --weight_decay 1e-4 \
  --sens_classes 2 \
  --output_dim 1 \
  --num_classes 1 \
  --val_strategy loss \
  --rho 0.012 \
  --T_max 50 \
  --beta_reset_every 1 \
  --rs "[0, 2, 6]" \
  --log_freq 0

echo "Completed: WGSAM on PAPILA"
echo


echo "============================================================"
echo "First Experiment: Comparison with Existing Methods"
echo "Running experiment 2/3"
echo "Method:  WGSAM (Our Method)"
echo "Dataset: HAM10000"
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
  --rs "[0, 1, 2]" \
  --log_freq 0

echo "Completed: WGSAM on HAM10000"
echo


echo "============================================================"
echo "First Experiment: Comparison with Existing Methods"
echo "Running experiment 3/3"
echo "Method:  WGSAM (Our Method)"
echo "Dataset: CXP"
echo "============================================================"

python main.py \
  --experiment WGSAM \
  --dataset_name CXP \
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
  --rho 0.01 \
  --T_max 50 \
  --beta_reset_every 1 \
  --rs "[10, 20, 30]" \
  --log_freq 0

echo "Completed: WGSAM on CXP"
echo

echo "============================================================"
echo "[First Experiment: Comparison with Existing Methods] completed successfully."
echo "============================================================"
