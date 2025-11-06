import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Flexible image loader with size and non-blocking matplotlib preview
def image_loader(image_name, size):
    image = Image.open(image_name).convert('RGB')
    image = image.resize(size, Image.LANCZOS)
    loader = transforms.ToTensor()
    image = loader(image).unsqueeze(0).to(device)
    print(f"Loaded {image_name} shape:", image.shape)
    img_np = image.clone().detach().cpu().squeeze().permute(1, 2, 0).numpy()
    plt.imshow(img_np)
    plt.title(f"Preview: {image_name}")
    plt.axis('off')
    plt.show(block=False)
    plt.pause(2)
    plt.close()
    return image

# --- 2. Set image size and file paths
IMG_SIZE = (256, 256)  # (width, height), you can change size if needed

content_path = r'C:\Users\hamza\OneDrive\Desktop\Wasi\Img Style Convertor\content.jpeg'  # adjust path
style_path   = r'C:\Users\hamza\OneDrive\Desktop\Wasi\Img Style Convertor\style8.jpg'     # adjust path

content_img = image_loader(content_path, IMG_SIZE)
style_img = image_loader(style_path, IMG_SIZE)

# --- 3. VGG normalization support
normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(device)

class Normalization(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.mean = mean.view(-1, 1, 1)
        self.std = std.view(-1, 1, 1)
    def forward(self, img):
        return (img - self.mean) / self.std

# --- 4. Content and style loss modules
class ContentLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target.detach()
    def forward(self, input):
        self.loss = nn.functional.mse_loss(input, self.target)
        return input

def gram_matrix(input):
    a, b, c, d = input.size()
    features = input.view(a * b, c * d)
    G = torch.mm(features, features.t())
    return G.div(a * b * c * d)

class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()
    def forward(self, input):
        G = gram_matrix(input)
        self.loss = nn.functional.mse_loss(G, self.target)
        return input

# --- 5. Build VGG model and inject loss modules
cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()
content_layers = ['conv_4']
style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']

def get_style_model_and_losses(
    cnn, normalization_mean, normalization_std, style_img, content_img,
    content_layers=content_layers, style_layers=style_layers):
    normalization = Normalization(normalization_mean, normalization_std).to(device)
    content_losses = []
    style_losses = []
    model = nn.Sequential(normalization)
    i = 0
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = f'conv_{i}'
        elif isinstance(layer, nn.ReLU):
            name = f'relu_{i}'
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = f'pool_{i}'
        elif isinstance(layer, nn.BatchNorm2d):
            name = f'bn_{i}'
        else:
            continue
        model.add_module(name, layer)
        if name in content_layers:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module(f'content_loss_{i}', content_loss)
            content_losses.append(content_loss)
        if name in style_layers:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module(f'style_loss_{i}', style_loss)
            style_losses.append(style_loss)
    # Trim layers after the last loss module
    for j in range(len(model) - 1, -1, -1):
        if isinstance(model[j], ContentLoss) or isinstance(model[j], StyleLoss):
            break
    model = model[:(j + 1)]
    return model, style_losses, content_losses

input_img = content_img.clone()

def run_style_transfer(cnn, normalization_mean, normalization_std,
                      content_img, style_img, input_img, num_steps=200,
                      style_weight=1e6, content_weight=1):
    print("Starting optimization...")
    model, style_losses, content_losses = get_style_model_and_losses(
        cnn, normalization_mean, normalization_std, style_img, content_img)
    optimizer = optim.LBFGS([input_img.requires_grad_()])
    run = [0]
    while run[0] <= num_steps:
        def closure():
            input_img.data.clamp_(0, 1)
            optimizer.zero_grad()
            model(input_img)
            style_score = 0.0
            content_score = 0.0
            for sl in style_losses:
                style_score += sl.loss
            for cl in content_losses:
                content_score += cl.loss
            loss = style_weight * style_score + content_weight * content_score
            loss.backward()
            if run[0] % 50 == 0:
                print(f"Step {run[0]}:")
                print(f" Style Loss: {style_score.item()} Content Loss: {content_score.item()}")
                print(" Output tensor min/max", input_img.min().item(), input_img.max().item())
                # Display intermediate result
                out_img = input_img.clone().detach().cpu().squeeze().permute(1, 2, 0).numpy()
                plt.imshow(out_img)
                plt.title(f'Step {run[0]}')
                plt.axis('off')
                plt.show(block=False)
                plt.pause(2)
                plt.close()
            run[0] += 1
            return loss
        optimizer.step(closure)
    input_img.data.clamp_(0, 1)
    return input_img

output = run_style_transfer(cnn, normalization_mean, normalization_std,
                           content_img, style_img, input_img, num_steps=3000)

print("Final output tensor min/max:", output.min().item(), output.max().item())
out_img = output.clone().detach().cpu().squeeze().permute(1, 2, 0).numpy()
plt.imshow(out_img)
plt.title("Final Stylized Output")
plt.axis('off')
plt.show()