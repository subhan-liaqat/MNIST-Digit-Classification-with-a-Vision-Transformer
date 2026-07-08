import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. SETUP DEVICE AND HYPERPARAMETERS
# ----------------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 1e-3

# Model architecture parameters
IMG_SIZE = 28          # MNIST image size
PATCH_SIZE = 4         # 4x4 patches -> 49 patches total
IN_CHANNELS = 1        # Grayscale
EMBED_DIM = 64         # Dimension of patch embeddings
NUM_HEADS = 4          # Attention heads
MLP_RATIO = 4.0        # Hidden layer of FFN = EMBED_DIM * MLP_RATIO
DEPTH = 4              # Number of Transformer blocks
NUM_CLASSES = 10

# ----------------------------------------------------------------------
# 2. LOAD MNIST DATASET
# ----------------------------------------------------------------------
# Normalize using MNIST's known mean and std
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ----------------------------------------------------------------------
# 3. BUILD THE VISION TRANSFORMER (Step-by-Step Components)
# ----------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """
    Converts a 2D image into a sequence of patch embeddings.
    Input:  [B, 1, 28, 28]
    Output: [B, num_patches, embed_dim]  where num_patches = (28/4)^2 = 49
    """
    def __init__(self, in_channels, embed_dim, patch_size, img_size):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, x):
        x = self.proj(x)              # [B, embed_dim, 7, 7]
        x = x.flatten(2)              # [B, embed_dim, 49]
        x = x.transpose(1, 2)         # [B, 49, embed_dim]
        return x


class TransformerBlock(nn.Module):
    """
    A single Transformer Encoder block with Pre-Layer Normalization.
    This explicitly shows: Attention -> Residual -> FFN -> Residual
    """
    def __init__(self, embed_dim, num_heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),               # GELU is standard in Transformers
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, x):
        # Pre-LN architecture: Norm -> Attn -> Add residual
        norm_x = self.norm1(x)
        attn_output, _ = self.attn(norm_x, norm_x, norm_x)  # Q=K=V
        x = x + attn_output

        # Pre-LN architecture: Norm -> FFN -> Add residual
        norm_x = self.norm2(x)
        ffn_output = self.ffn(norm_x)
        x = x + ffn_output
        return x


class VisionTransformer(nn.Module):
    """
    Full Vision Transformer for MNIST classification.
    Uses Global Average Pooling (GAP) instead of a CLS token.
    """
    def __init__(self):
        super().__init__()
        # 1. Patch Embedding
        self.patch_embed = PatchEmbedding(IN_CHANNELS, EMBED_DIM, PATCH_SIZE, IMG_SIZE)
        num_patches = self.patch_embed.num_patches
        
        # 2. Learnable Positional Embeddings
        self.pos_embed = nn.Parameter(
            torch.randn(1, num_patches, EMBED_DIM) * 0.02
        )
        
        # 3. Transformer Encoder (Stack of Transformer Blocks)
        self.blocks = nn.Sequential(*[
            TransformerBlock(EMBED_DIM, NUM_HEADS, MLP_RATIO) 
            for _ in range(DEPTH)
        ])
        
        # 4. Final Layer Norm (Pre-LN standard)
        self.norm = nn.LayerNorm(EMBED_DIM)
        
        # 5. Classification Head
        self.head = nn.Linear(EMBED_DIM, NUM_CLASSES)

    def forward(self, x):
        # Step A: Get patch embeddings
        x = self.patch_embed(x)           # [B, 49, 64]
        
        # Step B: Add positional embeddings (broadcast over batch)
        x = x + self.pos_embed            # [B, 49, 64]
        
        # Step C: Pass through transformer blocks
        x = self.blocks(x)                # [B, 49, 64]
        
        # Step D: Apply final layer norm
        x = self.norm(x)                  # [B, 49, 64]
        
        # Step E: Global Average Pooling over patches (instead of CLS token)
        x = x.mean(dim=1)                 # [B, 64]
        
        # Step F: Classify
        x = self.head(x)                  # [B, 10]
        return x

# ----------------------------------------------------------------------
# 4. INITIALIZE MODEL, LOSS, AND OPTIMIZER
# ----------------------------------------------------------------------
model = VisionTransformer().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# ----------------------------------------------------------------------
# 5. TRAINING LOOP
# ----------------------------------------------------------------------
train_losses = []
test_accuracies = []

print("Starting Training...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}')
    
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())
    
    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)
    
    # ------------------------------------------------------------------
    # 6. EVALUATION ON TEST SET
    # ------------------------------------------------------------------
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    test_accuracies.append(accuracy)
    print(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.4f} | Test Acc: {accuracy:.2f}%")

# ----------------------------------------------------------------------
# 7. PLOT THE TRAINING CURVES
# ----------------------------------------------------------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(range(1, EPOCHS+1), train_losses, marker='o')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.subplot(1, 2, 2)
plt.plot(range(1, EPOCHS+1), test_accuracies, marker='o', color='green')
plt.title('Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.ylim(90, 100)
plt.grid(True)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
print("Saved plot to training_curves.png")
plt.show()

print("Training Complete!")