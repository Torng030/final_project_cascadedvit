# CascadedViT on ImageNet-100

以 ImageNet-100 資料集重現 [CascadedViT](https://github.com/vclab/cascaded-vit)，修正原始碼的 BN 設定問題，並針對 DropPath、MSHead、ESHA 三個架構改進模組進行消融實驗。  
114-2 類神經網路 期末專題

---

## 實驗結果

所有消融實驗皆在 BN 設定修正後（`set_bn_eval=False`）的基準模型上進行，使用相同資料集與超參數，僅架構不同。

| 模型 | 參數量 | Best Acc@1 | Final Acc@1 | Final Acc@5 | vs Baseline |
|------|--------|------------|-------------|-------------|-------------|
| CascadedViT_S（Baseline） | 1,735,160 | 69.14% | 68.52% | 87.35% | — |
| CascadedViT_S_ESHA | 1,711,212 | 68.62% | 68.11% | 87.29% | −0.52% |
| CascadedViT_S_DropPath_PerBlock | 1,735,160 | 69.37% | 68.98% | 88.08% | +0.23% |
| CascadedViT_S_MSHead_Only | 1,754,744 | 68.57% | 68.29% | 87.19% | −0.57% |
| CascadedViT_S_DropPath_PerBlock_MSHead | 1,754,744 | **69.58%** | 69.13% | 88.55% | **+0.44%** |

---

## BN 設定修正

### 問題說明

原始 CascadedViT 程式碼中，`set_bn_eval` 預設為 `True`，此設定會在訓練過程中凍結所有 Batch Normalization 層的 running mean 與 running variance，使其無法隨訓練資料更新。

此設定原本設計用於 fine-tune 預訓練模型的場景（BN 統計量已收斂）。然而從頭訓練時，BN 統計量尚未建立，凍結此設定會導致模型無法有效學習資料分佈。

### 修正位置

**`main.py` 第 163 行**，將 `--set_bn_eval` 參數的預設值從 `True` 改為 `False`：

```python
# 修正前（原始程式碼）
parser.add_argument('--set_bn_eval', action='store_true', default=True, ...)

# 修正後
parser.add_argument('--set_bn_eval', action='store_true', default=False, ...)
```

此參數會透過第 454 行傳入每個 epoch 的訓練迴圈：

```python
set_bn_eval=args.set_bn_eval,  # set bn to eval if finetune
```

預設值改為 `False` 後，BN 層在訓練過程中會正常維持 train 模式，running stats 隨訓練資料持續更新。若需凍結 BN（fine-tune 場景），可在訓練指令中加上 `--set_bn_eval` 旗標。

### 修正前後對比

| 設定 | Best Acc@1 | Final Acc@1 | Final Acc@5 |
|------|------------|-------------|-------------|
| set_bn_eval=True（原始，修正前） | 65.19% | 65.12% | 86.01% |
| set_bn_eval=False（修正後） | **69.14%** | 68.52% | 87.35% |

> 若需重現修正前的結果（65.19%），請執行 `run_train.bat`，該腳本包含 `--set_bn_eval` 旗標。

---

## 執行環境

| 項目 | 規格 |
|------|------|
| 作業系統 | Windows 11 |
| Python | 3.10 |
| GPU | NVIDIA GeForce RTX 3090（24 GB） |
| CUDA | 12.8 |
| PyTorch | 2.11.0+cu128 |

---

## 環境建置

### 1. 複製專案

```bash
git clone git@github.com:Torng030/final_project_cascadedvit.git
cd final_project_cascadedvit
```

### 2. 建立虛擬環境（Python 3.10）

```bash
py -3.10 -m venv my_venv
```

啟動虛擬環境：

```bash
# Windows（PowerShell）
my_venv\Scripts\activate

# Linux / macOS
source my_venv/bin/activate
```

### 3. 安裝 PyTorch（CUDA 12.8 GPU 版）

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

> **僅使用 CPU（無 GPU）：**
> ```bash
> pip install torch==2.11.0 torchvision==0.26.0
> ```

### 4. 安裝其餘套件

```bash
pip install -r requirements.txt
```

### 5. 驗證安裝

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

預期輸出：
```
CUDA: True
GPU: NVIDIA GeForce RTX 3090
```

---

## 資料集準備

### 1. 下載 ImageNet-100

從 Kaggle 下載 [ImageNet-100](https://www.kaggle.com/datasets/ambityga/imagenet100?resource=download) 資料集，解壓縮後放到 `dataset/archive/`：

```
dataset/archive/
├── train.X1/   （25 類，32,500 張）
├── train.X2/   （25 類，32,500 張）
├── train.X3/   （25 類，32,500 張）
├── train.X4/   （25 類，32,500 張）
└── val.X/      （100 類，5,000 張）
```

### 2. 整理資料集

執行 `organize_imagenet100.py`，將 Kaggle 原始格式合併，並以固定隨機種子（`seed=42`）進行 7:3 切分，輸出為 `ImageFolder` 格式：

```bash
python organize_imagenet100.py
```

腳本完成後，輸出結構如下：

```
dataset/ImageNet100/
├── train/
│   └── ...    （共 100 類，94,400 張）
└── val/
    └── ...    （共 100 類，40,600 張）
```

| 分割 | 圖片數 | 每類張數 |
|------|--------|----------|
| train | 94,400 | 944 |
| val | 40,600 | 406 |

> `dataset/` 已列於 `.gitignore`，不會上傳至 GitHub。

---

## 模型架構

CascadedViT 為三階段階層式 Vision Transformer，特徵圖解析度依序從 224×224 下採樣至 14×14、7×7、4×4。每個 block 包含兩個核心模組：

| 模組 | 說明 |
|------|------|
| **Cascaded Group Attention（CGA）** | 每個 attention head 的輸入加入前一個 head 的輸出，以較少參數達到更豐富的特徵表達 |
| **Cascaded Chunk FFN（CCFFN）** | 將 FFN 切分為多個 chunk，每個 chunk 以前一個 chunk 輸出為額外輸入，降低 FLOPs |

### 本專題的消融模型

| 模型 | 說明 | 對應論文章節 | 檔案 |
|------|------|------------|------|
| `CascadedViT_S` | Baseline（含 BN 修正） | Section III-A | `model/cascadedvit.py` |
| `CascadedViT_S_DropPath_PerBlock` | 每個 block 的五個殘差分支共用一個 DropPath mask，drop rate 從 0.0 線性增至 0.1 | Section III-B | `model/cascadedvit_perblock.py` |
| `CascadedViT_S_MSHead_Only` | 串接三個 stage 的 GAP 輸出（64+128+192=384-dim）作為分類頭輸入 | Section III-C | `model/cascadedvit_perblock.py` |
| `CascadedViT_S_DropPath_PerBlock_MSHead` | DropPath PerBlock + MSHead 組合 | Section III-B+C | `model/cascadedvit_perblock.py` |
| `CascadedViT_S_ESHA` | 以單一 3×3 group conv 單頭注意力取代 CGA（來自 MicroViT） | Section III-D | `model/cascadedvit_esha.py` |

---

## 訓練

以下指令皆在專案根目錄下執行，資料集路徑預設為 `./dataset/ImageNet100`。

### 共用超參數

所有實驗使用相同超參數，確保比較公平性：

| 超參數 | 值 |
|--------|-----|
| Epochs | 300 |
| Batch size | 512 |
| Optimizer | AdamW |
| Learning rate | 9×10⁻⁴（Cosine Annealing） |
| Min learning rate | 1×10⁻⁴ |
| Warmup learning rate | 1×10⁻⁶ |
| Warmup epochs | 5 |
| Weight decay | 0.0125 |
| Gradient clip | 0.015（norm） |
| Mixup α | 0.6 |
| CutMix α | 0.8 |
| Seed | 0 |

### Baseline — CascadedViT_S（BN 修正後）

**Windows：**
```bash
run_train_no_bn_eval.bat
```

**Linux / macOS：**
```bash
cd classification
python main.py \
  --model CascadedViT_S \
  --data-set IMNET100 \
  --data-path ../../dataset/ImageNet100 \
  --output_dir ./output/ablation_no_bn_eval_S \
  --batch-size 512 \
  --epochs 300 \
  --lr 9e-4 \
  --min-lr 1e-4 \
  --warmup-lr 1e-6 \
  --warmup-epochs 5 \
  --weight-decay 0.0125 \
  --clip-grad 0.015 \
  --mixup 0.6 \
  --cutmix 0.8 \
  --seed 0 \
  --save_freq 10 \
  --num_workers 4
```

### Baseline（BN 修正前，重現 65.19%）

> 僅用於驗證 BN 設定對訓練結果的影響，非論文主要實驗。

**Windows：**
```bash
run_train.bat
```

**Linux / macOS：** 在上方指令中加上 `--set_bn_eval` 旗標。

### 消融實驗

| 實驗 | Windows 腳本 | `--model` |
|------|-------------|-----------|
| DropPath PerBlock | `run_train_droppath_perblock.bat` | `CascadedViT_S_DropPath_PerBlock` |
| MSHead only | `run_train_mshead_only.bat` | `CascadedViT_S_MSHead_Only` |
| DropPath + MSHead | `run_train_droppath_perblock_mshead.bat` | `CascadedViT_S_DropPath_PerBlock_MSHead` |
| ESHA | `run_train_esha_no_bn_eval.bat` | `CascadedViT_S_ESHA` |

**Linux / macOS 通用指令**（將 `--model` 與 `--output_dir` 替換為對應值）：

```bash
cd classification
python main.py \
  --model <MODEL_NAME> \
  --data-set IMNET100 \
  --data-path ../../dataset/ImageNet100 \
  --output_dir ./output/<EXPERIMENT_NAME> \
  --batch-size 512 \
  --epochs 300 \
  --lr 9e-4 \
  --min-lr 1e-4 \
  --warmup-lr 1e-6 \
  --warmup-epochs 5 \
  --weight-decay 0.0125 \
  --clip-grad 0.015 \
  --mixup 0.6 \
  --cutmix 0.8 \
  --seed 0 \
  --save_freq 10 \
  --num_workers 8
```

### 從 Checkpoint 繼續訓練

```bash
python main.py \
  --model CascadedViT_S \
  --data-set IMNET100 \
  --data-path ../../dataset/ImageNet100 \
  --output_dir ./output/ablation_no_bn_eval_S \
  --resume ./output/ablation_no_bn_eval_S/checkpoint_100.pth \
  --batch-size 512 \
  --epochs 300
```

### 不使用 W&B 的訓練

移除 `--wandb`、`--wandb-project`、`--wandb-run-name` 三個參數即可（`.bat` 腳本預設未啟用 W&B）。

---

## 模型評估

```bash
cd classification
python main.py \
  --eval \
  --model CascadedViT_S \
  --data-set IMNET100 \
  --data-path ../../dataset/ImageNet100 \
  --resume ./output/ablation_no_bn_eval_S/checkpoint_299.pth
```

將 `--model` 與 `--resume` 替換為對應的消融實驗模型即可。

---

## 預訓練 Checkpoint 下載

各實驗的 checkpoint 可從 Google Drive 下載，無需重新訓練即可直接驗證結果：
[**Google Drive 下載連結**](https://drive.google.com/drive/folders/1e_UgjFSyd1J8Iyh97PDYf6NGekUHXm-C?usp=sharing)

| 實驗 | Best Acc@1 | Best Epoch | 提供 Checkpoint | 檔名 |
|------|------------|------------|-----------------|------|
| CascadedViT_S Baseline | 69.14% | ep 293 | ep 290 | `cascadedvit_s_baseline_ep290.pth` |
| CascadedViT_S_ESHA | 68.62% | ep 279 | ep 270 | `cascadedvit_s_esha_ep270.pth` |
| CascadedViT_S_DropPath_PerBlock | 69.37% | ep 293 | ep 290 | `cascadedvit_s_droppath_perblock_ep290.pth` |
| CascadedViT_S_MSHead_Only | 68.57% | ep 249 | ep 240 | `cascadedvit_s_mshead_only_ep240.pth` |
| CascadedViT_S_DropPath_PerBlock_MSHead | 69.58% | ep 293 | ep 260 | `cascadedvit_s_dp_mshead_ep260.pth` |

> Best Epoch 為訓練過程中 Best Acc@1 出現的 epoch，提供的 checkpoint 為最接近且實際存在的儲存點。

下載後，將 `.pth` 檔放至對應的 `classification/output/<EXPERIMENT_NAME>/` 目錄，再執行上方「模型評估」指令。

---

## Checkpoint 輸出結構

```
classification/output/<experiment_name>/
├── checkpoint_10.pth    ← 每 10 epoch 儲存一次
├── checkpoint_20.pth
├── ...
├── checkpoint_299.pth
├── args.txt             ← 訓練時的完整參數設定（JSON）
└── model.txt            ← 模型架構字串
```

---

## 專案結構

```
final_project_cascadedvit/
├── classification/
│   ├── data/
│   │   ├── datasets.py          ★ 新增 IMNET100 資料集支援
│   │   ├── samplers.py
│   │   └── threeaugment.py
│   ├── model/
│   │   ├── __init__.py          ★ 匯出所有模型類別
│   │   ├── cascadedvit.py         Baseline 架構（含 BN 修正）
│   │   ├── build.py               Baseline timm 註冊
│   │   ├── cascadedvit_perblock.py ★ DropPath PerBlock / MSHead Only / DP+MSHead（三個 class）
│   │   ├── build_perblock.py    ★ 三個 PerBlock variant 的 timm 註冊
│   │   ├── cascadedvit_esha.py  ★ ESHA 取代 CGA（來自 MicroViT）
│   │   └── build_esha.py        ★ CascadedViT_S_ESHA 的 timm 註冊
│   ├── engine.py                ★ 修正 NaN batch 處理
│   ├── losses.py
│   ├── main.py                  ★ 新增 IMNET100 資料集選項、set_bn_eval 參數修正
│   ├── utils.py                 ★ 修正 PyTorch 2.6+ checkpoint 載入
│   ├── run_train.bat              Baseline 訓練腳本（set_bn_eval=True，重現 65.19%）
│   ├── run_train_no_bn_eval.bat ★ Baseline 訓練腳本（BN 修正後，論文結果）
│   ├── run_train_droppath_perblock.bat       ★ DropPath PerBlock
│   ├── run_train_mshead_only.bat             ★ MSHead Only
│   ├── run_train_droppath_perblock_mshead.bat ★ DropPath + MSHead
│   └── run_train_esha_no_bn_eval.bat         ★ ESHA
├── organize_imagenet100.py      ★ 資料集整理腳本（Kaggle 格式 → ImageFolder，seed=42）
├── requirements.txt
├── .gitignore
└── README.md
```

> 標有 ★ 的檔案為本專題新增或修改的內容，其餘為官方 CascadedViT 原始碼。

---

## 注意事項

### PyTorch 2.6+ Checkpoint 相容性

PyTorch 2.6 起 `torch.load` 預設 `weights_only=True`，載入含有 `argparse.Namespace` 的 checkpoint 時會拋出錯誤。本專題已在 `utils.py` 加入 `weights_only=False` 修正，可正常使用。

### NaN Loss 處理

若使用過高的 learning rate 可能在 AMP float16 下產生 NaN loss。`engine.py` 已加入連續 NaN 偵測，超過 20 個 batch 連續出現 NaN 時會自動停止訓練並輸出警告。

---

## 參考資料

- S. Sivakumar and F. Z. Qureshi, "CascadedViT: Cascaded chunk-feedforward and cascaded group attention vision transformer," arXiv:2511.14111, 2025. [[arXiv]](https://arxiv.org/abs/2511.14111) [[GitHub]](https://github.com/vclab/cascaded-vit)
- N. Setyawan et al., "MicroViT: A vision transformer with low complexity self attention for edge device," ISCAS 2025. [[arXiv]](https://arxiv.org/abs/2502.05800) [[GitHub]](https://github.com/novendrastywn/MicroViT)
- ImageNet-100 資料集（[Kaggle](https://www.kaggle.com/datasets/ambityga/imagenet100)）
- [timm](https://github.com/huggingface/pytorch-image-models) v0.5.4