import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt
import os

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. The Data
def get_dataloader(batch_size=128):
    dataset = torchvision.datasets.MNIST(
        root="./mnist/", 
        train=True, 
        download=True, 
        transform=torchvision.transforms.ToTensor()
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 2. The Corruption Process
def corrupt(x, amount):
    """Corrupt the input `x` by mixing it with noise according to `amount`"""
    noise = torch.rand_like(x)
    amount = amount.view(-1, 1, 1, 1) # Sort shape so broadcasting works
    return x*(1-amount) + noise*amount

# 3. The Model
class BasicUNet(nn.Module):
    """A minimal UNet implementation."""
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.down_layers = torch.nn.ModuleList([ 
            nn.Conv2d(in_channels, 32, kernel_size=5, padding=2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
        ])
        self.up_layers = torch.nn.ModuleList([
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.Conv2d(64, 32, kernel_size=5, padding=2),
            nn.Conv2d(32, out_channels, kernel_size=5, padding=2),
        ])
        self.act = nn.SiLU() # The activation function
        self.downscale = nn.MaxPool2d(2)
        self.upscale = nn.Upsample(scale_factor=2)

    def forward(self, x):
        h = []
        for i, l in enumerate(self.down_layers):
            x = self.act(l(x)) # Through the layer and the activation function
            if i < 2: # For all but the third (final) down layer:
                h.append(x) # Storing output for skip connection
                x = self.downscale(x) # Downscale ready for the next layer
            
        for i, l in enumerate(self.up_layers):
            if i > 0: # For all except the first up layer
                x = self.upscale(x) # Upscale
                x += h.pop() # Fetching stored output (skip connection)
            x = self.act(l(x)) # Through the layer and the activation function
            
        return x

# 4. Training
def train(model, dataloader, epochs=3, lr=1e-3):
    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []

    for epoch in range(epochs):
        for x, y in dataloader:
            x = x.to(device)
            # Pick random noise amounts
            noise_amount = torch.rand(x.shape[0]).to(device)
            # Create our noisy x
            noisy_x = corrupt(x, noise_amount)
            
            # Get the model prediction
            pred = model(noisy_x)
            
            # Calculate the loss (predicting the clean image)
            loss = loss_fn(pred, x)
            
            # Backprop and update the params:
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            losses.append(loss.item())
            
        avg_loss = sum(losses[-len(dataloader):])/len(dataloader)
        print(f'Finished epoch {epoch}. Average loss for this epoch: {avg_loss:05f}')
    
    return losses

# 5. Sampling
def sample(model, n_samples=8, n_steps=40):
    """Generate samples using the trained model."""
    print(f"Sampling {n_samples} images with {n_steps} steps...")
    model.eval()
    x = torch.rand(n_samples, 1, 28, 28).to(device)
    
    for i in range(n_steps):
        # noise_amount controls the assumed noise level
        noise_amount = torch.ones((x.shape[0], )).to(device) * (1-(i/n_steps)) # Starting high going low
        with torch.no_grad():
            pred = model(x)
            mix_factor = 1/(n_steps - i)
            x = x*(1-mix_factor) + pred*mix_factor
            
    return x.detach().cpu()

if __name__ == "__main__":
    # Ensure matplotlib doesn't try to open windows if running headless
    import matplotlib
    matplotlib.use('Agg')

    print("Initializing Diffusion Engine from Scratch...")
    dataloader = get_dataloader(batch_size=128)
    
    net = BasicUNet().to(device)
    print(f"Model parameters: {sum(p.numel() for p in net.parameters())}")
    
    print("Starting training...")
    losses = train(net, dataloader, epochs=5) # Increased to 5 epochs for better results
    
    # Plot losses
    plt.figure()
    plt.plot(losses)
    plt.title("Training Loss")
    plt.ylim(0, 0.1)
    plt.savefig("loss_curve.png")
    print("Saved loss_curve.png")
    
    # Sample images
    samples = sample(net, n_samples=64, n_steps=40)
    
    # Plot samples
    plt.figure(figsize=(8, 8))
    plt.imshow(torchvision.utils.make_grid(samples, nrow=8)[0].clip(0, 1), cmap='Greys')
    plt.title("Generated Samples")
    plt.axis("off")
    plt.savefig("generated_samples.png")
    print("Saved generated_samples.png")
    
    print("Done!")
