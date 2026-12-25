#!/usr/bin/env bash


set -e

echo "============================================================"
echo "Second Experiment: Behavior Under Group Imbalance"
echo "Running experiment 1/4"
echo "Method: WGSAM (Our Method)"
echo "Dataset: CXP 10:1"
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
  --rho 0.05 \
  --T_max 50 \
  --beta_reset_every 1 \
  --rs "[20]" \
  --log_freq 0

echo "Completed: WGSAM on CXP 10:1"
echo


echo "============================================================"
echo "Second Experiment: Behavior Under Group Imbalance"
echo "Running experiment 2/4"
echo "Method: WGSAM (Our Method)"
echo "Dataset: CXP 20:1"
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
  --rho 0.05 \
  --T_max 50 \
  --beta_reset_every 1 \
  --rs "[10]" \
  --log_freq 0

echo "Completed: WGSAM on CXP 20:1"
echo


echo "============================================================"
echo "Second Experiment: Behavior Under Group Imbalance"
echo "Running experiment 3/4"
echo "Method:  WGSAM (Our Method)"
echo "Dataset: CXP 50:1"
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
  --rho 0.05 \
  --T_max 50 \
  --beta_reset_every 1 \
  --rs "[30]" \
  --log_freq 0

echo "Completed: WGSAM on CXP 50:1"
echo


echo "============================================================"
echo "Second Experiment: Behavior Under Group Imbalance"
echo "Running experiment 4/4"
echo "Method:  WGSAM (Our Method)"
echo "Dataset: CXP 100:1"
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
  --rho 0.05 \
  --T_max 50 \
  --beta_reset_every 1 \
  --rs "[10]" \
  --log_freq 0

echo "Completed: WGSAM on CXP 100:1"
echo


echo "============================================================"
echo "[Second Experiment: Behavior Under Group Imbalance] completed successfully."
echo "============================================================"
