import torch
import torchvision
from matplotlib import pyplot as plt

from train_diffusion import get_dataloader, BasicUNet, train, sample

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Ensure matplotlib doesn't try to open windows if running headless
    import matplotlib
    matplotlib.use('Agg')

    print("Initializing Diffusion Engine from Scratch...")
    dataloader = get_dataloader(batch_size=128)
    
    net = BasicUNet().to(device)
    print(f"Model parameters: {sum(p.numel() for p in net.parameters())}")
    
    print("Starting training...")
    losses = train(net, dataloader, epochs=5, device=device) 
    
    # Plot losses
    plt.figure()
    plt.plot(losses)
    plt.title("Training Loss")
    plt.ylim(0, 0.1)
    plt.savefig("loss_curve.png")
    print("Saved loss_curve.png")
    
    # Sample images
    samples = sample(net, n_samples=64, n_steps=40, device=device)
    
    # Plot samples
    plt.figure(figsize=(8, 8))
    plt.imshow(torchvision.utils.make_grid(samples, nrow=8)[0].clip(0, 1), cmap='Greys')
    plt.title("Generated Samples")
    plt.axis("off")
    plt.savefig("generated_samples.png")
    print("Saved generated_samples.png")
    
    print("Done!")

if __name__ == "__main__":
    main()
