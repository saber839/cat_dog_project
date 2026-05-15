import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import seaborn as sns

from dataset import create_dataloaders
from cnn_model import CNN5Layer


class Evaluator:
    """模型评估器"""

    def __init__(self, model_path, data_dir, img_size=224, batch_size=32):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = CNN5Layer(
            num_classes=checkpoint.get('config', {}).get('num_classes', 2),
            dropout_rate=checkpoint.get('config', {}).get('dropout_rate', 0.5)
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"加载模型: {model_path}")
        print(f"验证准确率: {checkpoint.get('val_acc', 'N/A')}%")

        # 创建数据加载器
        _, self.val_loader = create_dataloaders(
            data_dir=data_dir,
            img_size=img_size,
            batch_size=batch_size
        )

        # 类别名称
        self.class_names = ['cat', 'dog']

    def evaluate(self):
        """全面评估模型"""
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)

                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, preds = outputs.max(1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # 计算准确率
        accuracy = 100. * np.mean(all_preds == all_labels)
        print(f"\n整体准确率: {accuracy:.2f}%")

        # 分类报告
        print("\n分类报告:")
        print(classification_report(
            all_labels, all_preds,
            target_names=self.class_names,
            digits=4
        ))

        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        self.plot_confusion_matrix(cm)

        # ROC曲线
        self.plot_roc_curve(all_labels, all_probs[:, 1])

        return all_preds, all_labels, all_probs

    def plot_confusion_matrix(self, cm):
        """绘制混淆矩阵"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=150)
        plt.show()
        print("混淆矩阵已保存为 confusion_matrix.png")

    def plot_roc_curve(self, labels, probs):
        """绘制ROC曲线"""
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                 label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('roc_curve.png', dpi=150)
        plt.show()
        print(f"ROC曲线已保存为 roc_curve.png (AUC: {roc_auc:.4f})")


if __name__ == '__main__':
    evaluator = Evaluator(
        model_path='./models/best_cnn_model.pth',
        data_dir='./data'
    )
    evaluator.evaluate()