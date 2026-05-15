# 校园猫狗图像识别与分类实战

## 项目概述

本项目基于PyTorch框架，从零搭建卷积神经网络，实现对校园场景中猫狗图像的准确分类。项目涵盖数据增强、模型构建、模型评估和可解释性分析等完整深度学习工作流。核心挑战在于校园内猫狗姿态各异、背景复杂（草丛、教学楼遮挡）及光照变化剧烈，同时自采数据量仅约2000张，需要通过各种优化策略来提升模型鲁棒性。技术栈采用Python 3.8+、PyTorch、Torchvision、OpenCV、Matplotlib和Scikit-learn。

## 项目架构

项目采用模块化设计，各组件解耦，便于扩展和维护。主目录下包含：`dataset.py`负责数据加载与增强Pipeline，`cnn_model.py`定义从零搭建的5层CNN模型，`train_cnn.py`为训练主程序（含学习率调度），`eval.py`进行模型评估（混淆矩阵、ROC曲线），`grad_cam.py`实现Grad-CAM可解释性可视化，`predict.py`提供单张图片推理功能，`prepare_data.py`、`merge_datasets.py`和`check_data.py`为数据准备辅助脚本。数据目录`data/`下按`train/cat`、`train/dog`、`val/cat`、`val/dog`组织，`models/`保存训练好的模型权重，`logs/`存放TensorBoard训练日志，`outputs/`输出各类可视化图表。

## 数据加载与增强

数据增强是解决小样本问题的关键技术。`CatDogDataset`类继承PyTorch的Dataset基类，扫描文件夹建立图片路径到标签的映射（猫=0，狗=1），通过`__getitem__`方法读取图片并应用变换。训练集增强Pipeline包含：`RandomResizedCrop`（scale=0.8-1.0）模拟猫狗在画面中不同位置和大小，`RandomHorizontalFlip`（p=0.5）模拟左右朝向变化，`RandomVerticalFlip`（p=0.1）模拟特殊视角，`ColorJitter`（brightness/contrast/saturation各±20%）模拟不同光照和白平衡，`RandomGrayscale`（p=0.1）让模型不完全依赖颜色判断，最后通过`Normalize`使用ImageNet统计值进行标准化。验证集仅做Resize+CenterCrop+Normalize，不做随机增强，以保证评估客观性。DataLoader创建时，训练集开启shuffle打乱顺序，验证集保持原序，batch_size根据GPU/CPU自动适配（GPU=32，CPU=16）。

## CNN模型架构

模型遵循VGG风格设计，采用"通道数逐层翻倍、空间尺寸逐层减半"策略。`ConvBlock`将Conv2d+BatchNorm+ReLU+MaxPool打包为标准模块，卷积层使用3×3卷积核且设置bias=False（因BN已有偏置项）。完整网络输入为3×224×224的RGB图片，经过5层卷积：Conv1输出32×112×112，Conv2输出64×56×56，Conv3输出128×28×28，Conv4输出256×14×14，Conv5输出512×7×7，特征从低级边缘纹理逐步抽象到高级整体语义。之后通过全局平均池化将7×7特征图压缩为512维向量，替代传统Flatten大幅减少参数量。分类器部分依次为Dropout(0.5)、Linear(512→256)+BN+ReLU、Dropout(0.3)、Linear(256→2)，最终输出猫狗二分类logits。权重初始化采用Kaiming方法配合ReLU激活函数，避免深层网络梯度消失。模型还提供`get_features`方法，用于Grad-CAM可视化时获取中间层特征图。

## 训练配置

训练器`Trainer`类整合所有组件。损失函数采用交叉熵损失`CrossEntropyLoss`，内部自动包含Softmax和负对数似然计算。优化器使用Adam，初始学习率1e-3，权重衰减1e-4提供L2正则化。学习率调度采用余弦退火`CosineAnnealingLR`，从1e-3沿余弦曲线平滑下降到1e-6，前期快速收敛、后期精细调优，比阶梯下降更平滑且不易错过最优点。每个训练轮次中，模型设为训练模式激活Dropout和BN，前向传播计算损失，反向传播前先清零梯度，计算新梯度后通过`clip_grad_norm_(max_norm=5.0)`进行梯度裁剪防止梯度爆炸，最后优化器更新参数。验证时模型设为评估模式关闭Dropout并用BN历史统计值，配合`torch.no_grad()`停止自动求导节省内存。每轮记录训练/验证的损失和准确率到TensorBoard，当验证准确率创新高时保存最佳模型权重。训练结束后绘制损失和准确率双曲线图，直观展示模型收敛情况。

## 模型评估

评估器`Evaluator`加载训练好的最佳模型，在验证集上全面评估。核心指标包括：整体准确率衡量分类正确比例；分类报告输出各类别的查准率（预测为某类中真正属于该类的比例）、查全率（某类样本中被正确识别的比例）和F1-Score（查准率与查全率的调和平均）；混淆矩阵以热力图形式直观展示预测结果分布，可发现模型是否对某类有偏向；ROC曲线绘制不同阈值下的真正率与假阳性率关系，AUC值越接近1表示分类能力越强。所有评估结果同时以命令行输出和PNG图片形式保存。

## Grad-CAM可解释性

`GradCAM`类通过分析最后一个卷积层的梯度信息，揭示模型做决策时关注的图像区域。具体流程：在目标卷积层注册前向钩子保存激活值（特征图）和反向钩子保存梯度；前向传播获取预测结果；对目标类别的logit反向传播获取每个特征图的梯度；对梯度做全局平均池化得到各通道权重；权重加权组合特征图后经ReLU过滤负向影响；上采样到原图尺寸生成热力图。`GradCAMVisualizer`将热力图以JET色彩映射叠加到原始图片上，红色区域表示模型最关注的决策依据。理想情况下，猫图片热力图应聚焦于耳朵和脸部，狗图片聚焦于耳朵和鼻子，验证模型确实在学习关键视觉特征而非背景噪声。支持单张和批量可视化。

## 单张预测

`Predictor`类加载训练好的模型，对任意图片进行推理。预处理采用与验证集相同的Resize+CenterCrop+Normalize流程。推理时关闭梯度计算，前向传播后通过Softmax将logits转为概率分布，按置信度降序返回top-k预测结果。提供命令行接口，指定模型路径和图片路径即可输出各类别置信度百分比。

## 实验结果

从零训练的5层CNN在约2000张自采数据配合数据增强后，验证集准确率可达82%左右。若进一步引入在ImageNet上预训练的ResNet-18进行迁移学习（冻结浅层权重，仅微调全连接层），配合Adam优化器和余弦退火学习率策略，验证集准确率可提升至92%，充分证明迁移学习在小样本场景的优势。Grad-CAM可视化验证了模型确实聚焦于猫狗的关键部位而非背景。

## 快速开始

首先执行`pip install -r requirements.txt`安装依赖。数据准备阶段，将猫狗图片按类别放入对应文件夹，或运行`python prepare_data.py`按文件名自动分类，运行`python check_data.py`检查数据质量。开始训练执行`python train_cnn.py`，另开终端运行`tensorboard --logdir=logs`监控训练曲线。训练完成后运行`python eval.py --model ./models/best_cnn_model.pth`进行模型评估，运行`python grad_cam.py --image ./test.jpg`进行可解释性分析，运行`python predict.py --model ./models/best_cnn_model.pth --image ./test.jpg`进行单张推理。

## 项目亮点

本项目构建了从数据准备到模型部署的完整深度学习工作流；针对小样本问题组合了数据增强、Dropout、权重衰减等优化策略；引入Grad-CAM突破模型黑盒限制提供可解释性；采用工业级模块化代码结构各组件解耦易于扩展；建立多指标评估体系配合可视化报告全面衡量模型表现。后续可引入Mixup/CutMix高级数据增强、尝试EfficientNet/ViT等新架构、添加目标检测分支、部署Web应用或进行模型量化适配移动端。
