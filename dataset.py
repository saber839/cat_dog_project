import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np


class CatDogDataset(Dataset):
    """猫狗分类数据集加载器"""

    def __init__(self, root_dir, transform=None, is_train=True):
        """
        Args:
            root_dir: 数据集根目录，包含cat和dog子文件夹
            transform: torchvision数据增强/预处理操作
            is_train: 是否为训练集
        """
        self.root_dir = root_dir
        self.transform = transform
        self.is_train = is_train

        self.images = []  # 存储图片路径
        self.labels = []  # 存储标签 (0=cat, 1=dog)

        # 遍历数据目录
        for class_idx, class_name in enumerate(['cat', 'dog']):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                continue

            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(class_dir, img_name)
                    self.images.append(img_path)
                    self.labels.append(class_idx)

        print(f"{'训练' if is_train else '验证'}集: {len(self.images)} 张图片")
        print(f"  猫: {self.labels.count(0)} 张")
        print(f"  狗: {self.labels.count(1)} 张")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # 读取图片并转换为RGB
        image = Image.open(img_path).convert('RGB')

        # 应用数据增强/预处理
        if self.transform:
            image = self.transform(image)

        return image, label


# ==================== 数据增强与预处理 ====================

def get_train_transforms(img_size=224):
    """
    训练集数据增强
    包括：随机裁剪、翻转、色彩抖动、归一化
    """
    return transforms.Compose([
        # 1. 随机缩放到[0.8, 1.0]倍，然后随机裁剪
        transforms.RandomResizedCrop(
            size=img_size,
            scale=(0.8, 1.0),  # 缩放范围
            ratio=(0.9, 1.1)  # 宽高比范围
        ),

        # 2. 随机水平翻转 (50%概率)
        transforms.RandomHorizontalFlip(p=0.5),

        # 3. 随机垂直翻转 (10%概率，模拟倒影等)
        transforms.RandomVerticalFlip(p=0.1),

        # 4. 色彩抖动：亮度、对比度、饱和度、色调
        transforms.ColorJitter(
            brightness=0.2,  # 亮度变化 ±20%
            contrast=0.2,  # 对比度变化 ±20%
            saturation=0.2,  # 饱和度变化 ±20%
            hue=0.05  # 色调变化 ±5%
        ),

        # 5. 随机灰度化 (10%概率)
        transforms.RandomGrayscale(p=0.1),

        # 6. 转为Tensor，值域[0, 1]
        transforms.ToTensor(),

        # 7. 标准化 (ImageNet统计值)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # RGB三个通道的均值
            std=[0.229, 0.224, 0.225]  # RGB三个通道的标准差
        ),
    ])


def get_val_transforms(img_size=224):
    """
    验证集预处理（不做数据增强，只做必要的缩放和标准化）
    """
    return transforms.Compose([
        # 1. 缩放到固定尺寸
        transforms.Resize(int(img_size * 1.14)),  # 先放大一些
        transforms.CenterCrop(img_size),  # 再中心裁剪

        # 2. 转为Tensor
        transforms.ToTensor(),

        # 3. 标准化
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# ==================== 可视化数据增强效果 ====================

def visualize_augmentation(dataset_path, num_samples=6):
    """
    可视化数据增强效果，对比原图与增强后的图像

    Args:
        dataset_path: 训练集路径
        num_samples: 展示的样本数
    """
    # 基础变换（仅转为Tensor方便显示）
    base_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # 训练增强变换
    aug_transform = get_train_transforms(img_size=224)

    # 加载数据集
    dataset = CatDogDataset(dataset_path, transform=base_transform)

    fig, axes = plt.subplots(num_samples, 2, figsize=(8, 3 * num_samples))
    labels = ['cat', 'dog']

    for i in range(num_samples):
        # 随机选取一张图
        idx = np.random.randint(0, len(dataset))
        img_path = dataset.images[idx]
        label = dataset.labels[idx]

        # 原始图片
        original_img = Image.open(img_path).convert('RGB')
        original_resized = original_img.resize((224, 224))

        # 应用增强
        aug_img = aug_transform(original_img)
        # 反标准化以便显示
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        aug_img_display = aug_img.numpy().transpose(1, 2, 0)
        aug_img_display = std * aug_img_display + mean
        aug_img_display = np.clip(aug_img_display, 0, 1)

        # 显示
        axes[i, 0].imshow(original_resized)
        axes[i, 0].set_title(f'Original: {labels[label]}')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(aug_img_display)
        axes[i, 1].set_title(f'Augmented: {labels[label]}')
        axes[i, 1].axis('off')

    plt.tight_layout()
    plt.savefig('augmentation_demo.png', dpi=150)
    plt.show()
    print("数据增强效果图已保存为 augmentation_demo.png")


# ==================== 创建DataLoader ====================

def create_dataloaders(data_dir, img_size=224, batch_size=32, num_workers=4):
    """
    创建训练和验证的DataLoader

    Args:
        data_dir: 数据集根目录，需包含train/和val/子目录
        img_size: 图片尺寸
        batch_size: 批大小
        num_workers: 数据加载线程数
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')

    # 创建数据集
    train_dataset = CatDogDataset(
        root_dir=train_dir,
        transform=get_train_transforms(img_size),
        is_train=True
    )

    val_dataset = CatDogDataset(
        root_dir=val_dir,
        transform=get_val_transforms(img_size),
        is_train=False
    )

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # 训练集打乱
        num_workers=num_workers,
        pin_memory=True,  # 加速GPU传输
        drop_last=True  # 丢弃不完整的最后一批
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # 验证集不需要打乱
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


if __name__ == '__main__':
    # 测试数据集加载
    train_loader, val_loader = create_dataloaders('./data', img_size=224, batch_size=4)

    # 查看一批数据
    images, labels = next(iter(train_loader))
    print(f"一批数据形状: {images.shape}")  # [4, 3, 224, 224]
    print(f"标签: {labels}")  # [0, 1, 0, 1] 等

    # 可视化增强效果（需要有实际数据）
    # visualize_augmentation('./data/train', num_samples=4)