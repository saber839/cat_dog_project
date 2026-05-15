import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import argparse

from cnn_model import CNN5Layer


class Predictor:
    """单张图片预测器"""

    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载模型
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model = CNN5Layer(num_classes=2).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # 预处理
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        self.class_names = ['cat', 'dog']

    def predict(self, img_path, top_k=2):
        """
        预测单张图片

        Args:
            img_path: 图片路径
            top_k: 返回top-k个预测结果
        Returns:
            list of (class_name, probability)
        """
        # 读取图片
        image = Image.open(img_path).convert('RGB')

        # 预处理
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # 推理
        with torch.no_grad():
            output = self.model(input_tensor)
            probs = F.softmax(output, dim=1)

        probs = probs.squeeze().cpu().numpy()

        # 获取top-k
        top_indices = probs.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                'class': self.class_names[idx],
                'probability': float(probs[idx] * 100)
            })

        return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='猫狗图片预测')
    parser.add_argument('--model', type=str, default='./models/best_cnn_model.pth',
                        help='模型路径')
    parser.add_argument('--image', type=str, required=True,
                        help='图片路径')
    args = parser.parse_args()

    predictor = Predictor(args.model)
    results = predictor.predict(args.image)

    print(f"\n预测结果: {args.image}")
    print("-" * 30)
    for i, result in enumerate(results):
        print(f"{i + 1}. {result['class']}: {result['probability']:.2f}%")