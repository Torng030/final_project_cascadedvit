@echo off
cd /d "D:\M11417010\114-2\course\Neural_Network\final_project\code\cascaded-vit\classification"
if not exist ".\output\ablation_CascadedViT_L_no_bn_eval" mkdir ".\output\ablation_CascadedViT_L_no_bn_eval"
set WANDB_CONSOLE=wrap
"..\..\my_venv\Scripts\python.exe" -u main.py ^
  --model CascadedViT_L ^
  --data-set IMNET100 ^
  --data-path "..\..\dataset\ImageNet100" ^
  --output_dir ".\output\ablation_CascadedViT_L_no_bn_eval" ^
  --batch-size 512 ^
  --epochs 300 ^
  --lr 9e-4 ^
  --min-lr 1e-4 ^
  --warmup-lr 1e-6 ^
  --warmup-epochs 5 ^
  --weight-decay 0.0125 ^
  --clip-grad 0.015 ^
  --mixup 0.6 ^
  --cutmix 0.8 ^
  --seed 0 ^
  --save_freq 10 ^
  --num_workers 8 ^
  --no-model-ema ^
  --resume ".\output\ablation_CascadedViT_L_no_bn_eval\checkpoint_0.pth" ^
  --wandb ^
  --wandb-project cascaded-vit-imagenet100 ^
  --wandb-run-name ablation_CascadedViT_L_no_bn_eval