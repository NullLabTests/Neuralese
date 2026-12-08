import torch
import torch.nn.functional as F
import torch.optim as optim
import math
import tqdm
import numpy as np



# -------------------------------------------------------------
# Loss Function
# -------------------------------------------------------------
class codebook_loss(torch.nn.Module):
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def forward(self, logits, y, commit_loss):
        # Reshape the logits and y, and calculate the cross entropy loss
        logits_reshaped = logits.reshape(-1, logits.shape[-1])
        y_reshaped = y.reshape(-1)
        ce_loss = F.cross_entropy(logits_reshaped, y_reshaped, reduction="mean", ignore_index=-100)

        # Return the combined loss
        return ce_loss + self.beta * commit_loss, ce_loss.item(), self.beta * commit_loss.item()


# -------------------------------------------------------------
# Optimizer with warmup and cosine decay
# -------------------------------------------------------------
class CosineOptimizer(optim.AdamW):
    def __init__(self, model, lr_max, lr_min, weight_decay, warmup_steps, max_steps):
        super().__init__(model.parameters(), lr=lr_max, weight_decay=weight_decay)
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.step_count = 0

    def get_lr(self):
        if self.step_count < self.warmup_steps:
            # Linear warmup
            return self.lr_max * self.step_count / self.warmup_steps
        else:
            # Cosine decay
            decay_steps = self.max_steps - self.warmup_steps
            decay_step = self.step_count - self.warmup_steps
            cosine_decay = 0.5 * (1 + torch.cos(torch.pi * decay_step / decay_steps))
            return self.lr_min + (self.lr_max - self.lr_min) * cosine_decay

    def step(self, closure=None):
        # Update learning rate
        current_lr = self.get_lr()
        for param_group in self.param_groups:
            param_group['lr'] = current_lr
        
        # Step the optimizer
        super().step(closure)
        self.step_count += 1
        


# -------------------------------------------------------------
# Training Functions
# -------------------------------------------------------------
def calculate_accuracy(logits, targets, ignore_index=-100):
    """Calculate token-level accuracy"""
    logits_flat = logits.view(-1, logits.size(-1))
    targets_flat = targets.view(-1)
    valid_mask = targets_flat != ignore_index
    if valid_mask.sum() == 0:
        return 0.0
    preds = logits_flat.argmax(dim=-1)
    correct = (preds == targets_flat) & valid_mask
    return correct.sum().float() / valid_mask.sum().float()


def calculate_perplexity(ce_loss):
    """Calculate perplexity from cross-entropy loss"""
    return torch.exp(ce_loss)

def update_codebook_utilization(indices, codebook_usage):
    """Update codebook utilization tracking"""
    batch_size, seq_len, num_levels = indices.shape
    for level in range(num_levels):
        level_indices = indices[:, :, level].flatten()
        valid_indices = level_indices[level_indices != -1]
        for idx in valid_indices:
            codebook_usage[level, idx.item()] += 1
            
    # return the codebook usage
    return codebook_usage

def generate_samples(model, val_batch, max_length=100):
    return []
    


def validate(model, val_loader, loss_fn, device, num_val_batches, sample_batches):
    """Validation function"""
    model.eval()
    total_ce_loss = 0.0
    total_commit_loss = 0.0
    val_accuracy = 0.0
    val_perplexity = 0.0
    
    # Get the batch in the validation loop with no grad
    with torch.no_grad():
        for _ in range(num_val_batches):
            batch = next(val_loader)
            
            # Move to device
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            key_padding_mask = batch["key_padding_mask"].to(device)
            
            # Forward pass
            logits, indices, commitment_loss = model(input_ids, key_padding_mask)
            
            # Calculate loss
            loss, ce_loss, commit_loss = loss_fn(logits, labels, commitment_loss)
            total_ce_loss += ce_loss
            total_commit_loss += commit_loss
            
            # Calculate accuracy and perplexity
            accuracy = calculate_accuracy(logits, labels)
            perplexity = calculate_perplexity(ce_loss)
            val_accuracy += accuracy.item()
            val_perplexity += perplexity.item()
    
    # Average metrics
    average_ce_loss = total_ce_loss / num_val_batches
    average_commit_loss = total_commit_loss / num_val_batches
    val_accuracy /= num_val_batches
    val_perplexity /= num_val_batches
    
    # Get the samples
    samples = generate_samples(model, sample_batches)

    # Return the results
    return {"val_loss": [average_ce_loss, average_commit_loss + average_ce_loss],
        "val_accuracy": val_accuracy,
        "val_perplexity": val_perplexity,
        "samples": samples}

def train(model, train_loader, val_loader, loss_fn, optimizer, train_steps, validation_params, grad_clip=1.0, device=None):
    """Training function with comprehensive metrics tracking"""
    # Make the model trainable
    model.train()
    
    # Unpack the validation parameters and get the sample batches from the validation loader
    val_freq, num_val_batches, num_sample_batches = validation_params
    sample_batches = []
    for _ in range(num_val_batches):
        sample_batches.append(next(val_loader))
    
    # Initialize tracking
    codebook_size = model.quantizer.codebook_size
    num_levels = model.quantizer.num_quantizers
    codebook_usage_reset = np.zeros((num_levels, codebook_size), dtype=np.int32)
    codebook_usage = codebook_usage_reset.copy()

    # Initialize training loader iterator and the results dictionary
    train_loader_iter = iter(train_loader)
    results = {
        "train_loss": [],
        "train_accuracy": [],
        "train_perplexity": [],
        "grad_norm": [],
        "codebook_utilization": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_perplexity": [],
        "samples": []
    }
    
    # Training loop
    for batch_num in tqdm.tqdm(range(train_steps), desc="Training"):
        # Get next batch
        try:
            batch = next(train_loader_iter)
        except StopIteration:
            train_loader_iter = iter(train_loader)
            batch = next(train_loader_iter)
        
        # Move to device
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        key_padding_mask = batch["key_padding_mask"].to(device)
        
        # Forward pass and calculate loss
        logits, indices, commitment_loss = model(input_ids, key_padding_mask)
        loss, ce_loss, commit_loss = loss_fn(logits, labels, commitment_loss)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Calculate gradient norm before clipping
        grad_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                grad_norm += param.grad.data.norm(2).item() ** 2
        grad_norm = math.sqrt(grad_norm)
        
        # Clip gradients and step the optimizer
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        
        # Calculate training metrics and update codebook utilization
        train_accuracy = calculate_accuracy(logits, labels)
        train_perplexity = calculate_perplexity(ce_loss)
        codebook_usage = update_codebook_utilization(indices, codebook_usage)
        
        # Store metrics
        results["train_loss"].append([ce_loss, ce_loss + commit_loss])
        results["train_accuracy"].append(train_accuracy.item())
        results["train_perplexity"].append(train_perplexity)
        results["grad_norm"].append(grad_norm)
        
        # Validation
        if batch_num % val_freq == 0 and batch_num > 0:
            # Calculate codebook utilization
            results["codebook_utilization"].append(codebook_usage)
            
            # Reset codebook usage tracking
            codebook_usage = codebook_usage_reset.copy()
            
            # Run validation
            val_results = validate(model, val_loader, loss_fn, device, num_val_batches, sample_batches)
            results["val_loss"].append(val_results["val_loss"])
            results["val_accuracy"].append(val_results["val_accuracy"])
            results["val_perplexity"].append(val_results["val_perplexity"])
            results["samples"].append(val_results["samples"])

            # Reset model to training mode
            model.train()
    
    # Transpose the samples and return the results
    results["samples"] = np.array(results["samples"]).T
    return results