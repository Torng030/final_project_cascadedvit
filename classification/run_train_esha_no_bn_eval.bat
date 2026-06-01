@echo off
cd /d "D:\M11417010\114-2\course\Neural_Network\final_project\code\cascaded-vit\classification"
if not exist ".\output\ablation_ESHA_no_bn_eval" mkdir ".\output\ablation_ESHA_no_bn_eval"
"..\..\my_venv\Scripts\python.exe" -u main.py ^
  --model CascadedViT_S_ESHA ^
  --data-set IMNET100 ^
  --data-path "..\..\dataset\ImageNet100" ^
  --output_dir ".\output\ablation_ESHA_no_bn_eval" ^
  --batch-size 512 ^
  --epochs 300 ^
  --lr 9e-4 ^
  --min-lr 1e-4 ^
  --weight-decay 0.0125 ^
  --mixup 0.6 ^
  --cutmix 0.8 ^
  --save_freq 10 ^
  --num_workers 8 ^
  --wandb ^
  --wandb-project cascaded-vit-imagenet100 ^
  --wandb-run-name ablation_ESHA_no_bn_eval ^
  > ".\output\ablation_ESHA_no_bn_eval\train_stdout.log" 2>> ".\output\ablation_ESHA_no_bn_eval\train_stderr.log"