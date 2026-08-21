# 面向城市场景的视觉多模态目标检测 —— 解决方案

5 通道早融合 YOLOv8：`RGB(3) + 红外(1) + 深度(1)`，12 类目标检测，评价指标 `mAP@0.5:0.95`。

## 目录结构

```
solution/
├── config.yaml       # 全局配置（路径、类别、超参）
├── common.py         # 配置/图像读取/归一化
├── preprocess.py     # ① 离线预处理（不改原始训练集）
├── dataset.py        # 5 通道数据集 + 增强
├── model.py          # 构建 ch=5 模型 + 预训练权重迁移
├── infer.py          # NMS / mAP 评估
├── train.py          # ② 训练
├── predict.py        # ③ 推理生成提交文件
└── README.md
```

## 环境准备（已用 venv 装好，重装请看 requirements.txt）

```bash
cd /d/ai_comp
./venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
./venv/Scripts/python.exe -m pip install -r solution/requirements.txt
```

## 三步流程

### ① 预处理（一次性，约几分钟）

```bash
cd /d/ai_comp/solution
../venv/Scripts/python.exe preprocess.py
```

- 深度图（16bit png / 8bit jpg）统一做百分位截断归一化到 8bit；
- 红外转单通道灰度并做对比度拉伸；
- 结果写到 `D:/ai_comp/processed/`（**不改动原始训练集/测试集**）；
- 生成 `processed/manifest.json` 记录每个样本三模态路径 + 训练/验证划分（10% 验证）。

### ② 训练（耗时较长，带进度条）

```bash
cd /d/ai_comp/solution
../venv/Scripts/python.exe train.py
```

- 默认 `yolov8s`、`imgsz=640`、`epochs=200`、`batch=16`、单卡 RTX 4060 8G；
- 每 epoch 一个 tqdm 进度条（显示 box/cls/dfl 损失 + 学习率），每 5 个 epoch 在验证集算一次 `mAP@0.5:0.95`；
- 权重存到 `D:/ai_comp/runs/`（`best.pt` 为验证最优，`last.pt` 每 epoch 覆盖）；
- **中断续训**：把 `config.yaml` 里 `resume: true`，再次运行 `train.py`。

常用调参（改 config.yaml 或命令行）：
```bash
../venv/Scripts/python.exe train.py --imgsz 1280 --batch 8 --epochs 300   # 小目标多，大分辨率更好
../venv/Scripts/python.exe train.py --imgsz 640  --batch 8               # 显存不足时
```

> 小目标优化建议：`imgsz=1280` 通常能明显提升 mAP@50-95，代价是更慢、显存占用更高（8G 卡 batch 建议 4-8）。

### ③ 推理生成提交文件

```bash
cd /d/ai_comp/solution
../venv/Scripts/python.exe predict.py
```

- 用 `runs/best.pt`（不存在则退回 `last.pt`）对测试集 1000 张图推理；
- 每张图生成一个 `D:/ai_comp/submission/<stem>.txt`，每行：`class_id cx cy w h confidence`（归一化）。

## 类别顺序（0-11）

`pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor, barrier, others`

## 说明 / 可改进点

1. 已处理 png/jpg 混存、深度 16bit、分辨率不一致（640×360 与 1920×1080 混存）等坑。
2. 当前增强为：等比 letterbox + 随机水平翻转 + RGB 颜色抖动。可进一步加 Mosaic / Copy-Paste 提升小目标。
3. 训练损失超参与 ultralytics 默认一致（box=7.5/cls=0.5/dfl=1.5）。
4. 类别分布极不平衡（`others` 仅 25 例、`awning-tricycle` 89 例），如需可加类别加权采样/加权损失。
