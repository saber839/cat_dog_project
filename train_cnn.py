import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import matplotlib.pyplot as plt

from dataset import create_dataloaders
from cnn_model import CNN5Layer


class Trainer:
    """
    CNN模型训练器

    包含:
    - 训练/验证循环
    - 学习率调度（余弦退火）
    - 模型保存与早停
    - 训练曲线可视化
    """

    def __init__(self, config):
        """
        Args:
            config: 训练配置字典
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        # 创建模型
        self.model = CNN5Layer(
            num_classes=config['num_classes'],
            dropout_rate=config['dropout_rate']
        ).to(self.device)

        # 损失函数：交叉熵损失
        self.criterion = nn.CrossEntropyLoss()

        # 优化器：Adam
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']  # L2正则化
        )

        # 学习率调度器：余弦退火
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config['epochs'],  # 周期长度
            eta_min=config['min_lr']  # 最小学习率
        )

        # 创建数据加载器
        self.train_loader, self.val_loader = create_dataloaders(
            data_dir=config['data_dir'],
            img_size=config['img_size'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers']
        )

        # 日志记录
        self.writer = SummaryWriter(log_dir=config['log_dir'])

        # 保存路径
        os.makedirs(config['model_dir'], exist_ok=True)
        self.best_model_path = os.path.join(config['model_dir'], 'best_cnn_model.pth')
        self.last_model_path = os.path.join(config['model_dir'], 'last_cnn_model.pth')

        # 训练状态
        self.best_val_acc = 0.0
        self.epoch_losses = []
        self.epoch_accs = []
        self.val_losses = []
        self.val_accs = []

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        start_time = time.time()

        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)

            self.optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 每50个batch打印一次
            if (batch_idx + 1) % 50 == 0:
                print(f'  Batch [{batch_idx + 1}/{len(self.train_loader)}] '
                      f'Loss: {loss.item():.4f} '
                      f'Acc: {100. * correct / total:.2f}%')

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        epoch_time = time.time() - start_time

        return epoch_loss, epoch_acc, epoch_time

    def validate(self):
        """验证模型"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        val_loss = running_loss / len(self.val_loader)
        val_acc = 100. * correct / total

        return val_loss, val_acc

    def train(self):
        """完整训练流程"""
        config = self.config
        print("\n" + "=" * 60)
        print("开始训练")
        print(f"训练轮数: {config['epochs']}")
        print(f"初始学习率: {config['learning_rate']}")
        print(f"批大小: {config['batch_size']}")
        print("=" * 60 + "\n")

        for epoch in range(config['epochs']):
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f'Epoch [{epoch + 1}/{config["epochs"]}]  学习率: {current_lr:.6f}')

            # 训练
            train_loss, train_acc, epoch_time = self.train_epoch(epoch)
            self.epoch_losses.append(train_loss)
            self.epoch_accs.append(train_acc)

            # 验证
            val_loss, val_acc = self.validate()
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            # 更新学习率
            self.scheduler.step()

            # 记录到TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)

            # 打印结果
            print(f'  训练 Loss: {train_loss:.4f}  Acc: {train_acc:.2f}%  '
                  f'耗时: {epoch_time:.1f}s')
            print(f'  验证 Loss: {val_loss:.4f}  Acc: {val_acc:.2f}%')

            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'config': config,
                }, self.best_model_path)
                print(f'  *** 保存最佳模型 (验证准确率: {val_acc:.2f}%) ***')

            print()

        # 保存最后一个模型
        torch.save({
            'epoch': config['epochs'],
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': self.val_accs[-1],
            'config': config,
        }, self.last_model_path)

        # 关闭TensorBoard
        self.writer.close()

        print("=" * 60)
        print(f"训练完成！最佳验证准确率: {self.best_val_acc:.2f}%")
        print(f"模型保存至: {self.best_model_path}")
        print("=" * 60)

        return self

    def plot_curves(self):
        """绘制训练曲线"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 损失曲线
        axes[0].plot(self.epoch_losses, label='Train Loss', color='#2196F3', linewidth=2)
        axes[0].plot(self.val_losses, label='Val Loss', color='#FF5722', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 准确率曲线
        axes[1].plot(self.epoch_accs, label='Train Acc', color='#2196F3', linewidth=2)
        axes[1].plot(self.val_accs, label='Val Acc', color='#FF5722', linewidth=2)
        axes[1].axhline(y=95, color='green', linestyle='--', alpha=0.5, label='95% threshold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("训练曲线已保存为 training_curves.png")


# ==================== 配置与运行 ====================

if __name__ == '__main__':
    config = {
        # 数据
        'data_dir': './data',  # 数据集路径
        'img_size': 224,  # 图片尺寸
        'num_classes': 2,  # 类别数

        # 模型
        'dropout_rate': 0.5,  # Dropout比率

        # 训练
        'epochs': 50,  # 训练轮数
        'batch_size': 32,  # 批大小
        'learning_rate': 1e-3,  # 初始学习率
        'min_lr': 1e-6,  # 最小学习率
        'weight_decay': 1e-4,  # L2正则化系数

        # 系统
        'num_workers': 4,  # 数据加载线程数
        'model_dir': './models',  # 模型保存路径
        'log_dir': './logs',  # 日志路径
    }

    # 创建训练器并训练
    trainer = Trainer(config)
    trainer.train()

    # 绘制训练曲线
    trainer.plot_curves()