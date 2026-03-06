import matplotlib.pyplot as plt
import numpy as np
import torch

def visualize(**images):
    """Plot images in one row."""
    n = len(images)
    plt.figure(figsize=(16, 5))
    for i, (name, image) in enumerate(images.items()):
        plt.subplot(1, n, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.title(' '.join(name.split('_')).title())
        plt.imshow(image)
    plt.show()

class DiceLoss(torch.nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        # Logits: (B, 1, H, W), Targets: (B, 1, H, W)
        probs = torch.sigmoid(logits)
        
        dims = (2, 3) # height, width
        intersection = torch.sum(probs * targets, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(targets, dim=dims)
        
        dice_score = (2. * intersection + self.eps) / (union + self.eps)
        return 1.0 - dice_score.mean()

class IoUScore(torch.nn.Module):
    def __init__(self, eps=1e-7, threshold=0.5):
        super().__init__()
        self.eps = eps
        self.threshold = threshold

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        preds = (probs > self.threshold).float()
        
        dims = (2, 3)
        intersection = torch.sum(preds * targets, dim=dims)
        union = torch.sum(preds, dim=dims) + torch.sum(targets, dim=dims) - intersection
        
        iou = (intersection + self.eps) / (union + self.eps)
        return iou.mean()

def denormalize(x):
    """Scale image back to 0-255 for visualization."""
    return (x * 255).astype('uint8') # Simplistic, refine based on actual preprocessing

class MetricMonitor:
    def __init__(self, float_precision=3):
        self.float_precision = float_precision
        self.reset()
        
    def reset(self):
        self.metrics = {}
        
    def update(self, metric_name, val):
        if metric_name not in self.metrics:
            self.metrics[metric_name] = {'val': val, 'count': 1, 'avg': val}
        else:
            self.metrics[metric_name]['val'] = val
            self.metrics[metric_name]['count'] += 1
            self.metrics[metric_name]['avg'] = (
                self.metrics[metric_name]['avg'] * (self.metrics[metric_name]['count'] - 1) + val
            ) / self.metrics[metric_name]['count']

    def __str__(self):
        return " | ".join(
            [
                "{}: {:.{prec}f}".format(metric_name, metric['avg'], prec=self.float_precision)
                for (metric_name, metric) in self.metrics.items()
            ]
        )
