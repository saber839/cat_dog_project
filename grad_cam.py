import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from cnn_model import CNN5Layer


class GradCAM:
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping)

    通过分析最后一个卷积层的梯度，生成热力图，
    展示模型在做分类决策时关注的图像区域。
    """

    def __init__(self, model, target_layer):
        """
        Args:
            model: 训练好的CNN模型
            target_layer: 目标卷积层（通常是最后一个卷积层）
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # 注册前向钩子，获取激活值
        target_layer.register_forward_hook(self._save_activation)
        # 注册反向钩子，获取梯度
        target_layer.register_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        """保存前向传播的激活值"""
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        """保存反向传播的梯度"""
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_image, target_class=None):
        """
        生成Grad-CAM热力图

        Args:
            input_image: 输入图像张量 [1, 3, H, W]
            target_class: 目标类别索引，None则使用预测类别
        Returns:
            cam: 热力图 (H, W)
        """
        # 前向传播
        output = self.model(input_image)

        # 确定目标类别
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # 清除之前的梯度
        self.model.zero_grad()

        # 反向传播，获取目标类别的梯度
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # 获取梯度（全局平均池化）
        gradients = self.gradients  # [1, C, H, W]
        activations = self.activations  # [1, C, H, W]

        # 计算每个通道的权重（对梯度做全局平均池化）
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # 加权组合激活图
        cam = torch.sum(weights * activations, dim=1).squeeze()  # [H, W]

        # ReLU激活
        cam = F.relu(cam)

        # 归一化到[0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy()


class GradCAMVisualizer:
    """Grad-CAM可视化工具"""

    def __init__(self, model_path, device=None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = CNN5Layer(num_classes=2).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # 选择最后一个卷积层作为目标层
        self.target_layer = self.model.conv5.conv

        # 创建GradCAM
        self.grad_cam = GradCAM(self.model, self.target_layer)

        # 预处理变换
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        self.class_names = ['cat', 'dog']

    def visualize(self, img_path, save_path=None, show=True):
        """
        对单张图片进行Grad-CAM可视化

        Args:
            img_path: 图片路径
            save_path: 保存路径
            show: 是否显示
        """
        # 读取原始图片
        original_img = Image.open(img_path).convert('RGB')
        original_np = np.array(original_img.resize((224, 224)))

        # 预处理
        input_tensor = self.preprocess(original_img).unsqueeze(0).to(self.device)

        # 获取预测
        with torch.no_grad():
            output = self.model(input_tensor)
            probs = torch.softmax(output, dim=1)
            pred_class = output.argmax(dim=1).item()
            confidence = probs[0][pred_class].item() * 100

        # 生成热力图
        cam = self.grad_cam.generate_cam(input_tensor, target_class=pred_class)

        # 将热力图放大到原始图片尺寸
        cam_resized = cv2.resize(cam, (224, 224))

        # 创建热力图彩色映射
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam_resized),
            cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # 叠加热力图和原始图片
        superimposed = np.uint8(0.5 * original_np + 0.5 * heatmap)

        # 创建对比展示图
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # 原始图片
        axes[0].imshow(original_np)
        axes[0].set_title('Original Image', fontsize=14)
        axes[0].axis('off')

        # 热力图
        axes[1].imshow(heatmap)
        axes[1].set_title('Grad-CAM Heatmap', fontsize=14)
        axes[1].axis('off')

        # 叠加图
        axes[2].imshow(superimposed)
        axes[2].set_title(
            f'Predicted: {self.class_names[pred_class]}\n'
            f'Confidence: {confidence:.2f}%',
            fontsize=14
        )
        axes[2].axis('off')

        plt.suptitle('Grad-CAM Visualization', fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"结果已保存至: {save_path}")

        if show:
            plt.show()

        return superimposed

    def visualize_batch(self, img_paths, save_path='gradcam_batch.png'):
        """
        批量可视化多张图片

        Args:
            img_paths: 图片路径列表
            save_path: 保存路径
        """
        n = len(img_paths)
        fig, axes = plt.subplots(2, n, figsize=(5 * n, 10))

        for i, img_path in enumerate(img_paths):
            original_img = Image.open(img_path).convert('RGB')
            original_np = np.array(original_img.resize((224, 224)))

            input_tensor = self.preprocess(original_img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(input_tensor)
                pred_class = output.argmax(dim=1).item()

            cam = self.grad_cam.generate_cam(input_tensor, target_class=pred_class)
            cam_resized = cv2.resize(cam, (224, 224))

            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            superimposed = np.uint8(0.5 * original_np + 0.5 * heatmap)

            axes[0, i].imshow(original_np)
            axes[0, i].set_title(f'Original {i + 1}', fontsize=12)
            axes[0, i].axis('off')

            axes[1, i].imshow(superimposed)
            axes[1, i].set_title(
                f'Pred: {self.class_names[pred_class]}', fontsize=12)
            axes[1, i].axis('off')

        plt.suptitle('Grad-CAM Batch Visualization', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"批量可视化结果已保存至: {save_path}")


# ==================== 使用示例 ====================

if __name__ == '__main__':
    visualizer = GradCAMVisualizer(
        model_path='./models/best_cnn_model.pth'
    )

    # 单张图片可视化（需要替换为实际图片路径）
    # visualizer.visualize('./test_images/cat1.jpg', save_path='gradcam_cat.png')
    # visualizer.visualize('./test_images/dog1.jpg', save_path='gradcam_dog.png')

    # 批量可视化
    # visualizer.visualize_batch([
    #     './test_images/cat1.jpg',
    #     './test_images/cat2.jpg',
    #     './test_images/dog1.jpg',
    #     './test_images/dog2.jpg',
    # ])