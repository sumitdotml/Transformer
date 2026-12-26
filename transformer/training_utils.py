import datetime
import torch
from tqdm import tqdm

def evaluate(model, data_loader, criterion, device):
    """Evaluate model on validation dataset"""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            # Getting source and target
            src_texts = batch["src_text"]
            tgt_tokens = batch["tgt_tokens"].to(device)
            
            # Shifting targets for teacher forcing
            input_tgt = tgt_tokens[:, :-1]
            output_tgt = tgt_tokens[:, 1:]
            
            # Forward pass
            output = model(src_texts, input_tgt)
            
            # Reshaping output and target for loss calculation
            output = output.reshape(-1, output.size(-1))
            output_tgt = output_tgt.reshape(-1)
            
            # Calculating loss
            loss = criterion(output, output_tgt)
            total_loss += loss.item()
            
    return total_loss / len(data_loader)

def get_timestamp():
    """Get current timestamp string for file naming"""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
