"""
checkpoint_manager.py - Save and load training checkpoints.
"""

import os
import torch
import torch.nn as nn

def save_checkpoint(out_dir, model, optimizer, step, val_loss, model_config, train_config):
    os.makedirs(out_dir, exist_ok=True)
    
    # Unwrap DDP or torch.compile wrappers
    model_to_save = model.module if hasattr(model, 'module') else model
    model_to_save = model_to_save._orig_mod if hasattr(model_to_save, '_orig_mod') else model_to_save
    
    checkpoint = {
        'model': model_to_save.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step': step,
        'val_loss': val_loss,
        'model_config': model_config,
        'train_config': train_config
    }
    
    step_path = os.path.join(out_dir, f'ckpt_{step}.pt')
    torch.save(checkpoint, step_path)
    
    latest_path = os.path.join(out_dir, 'ckpt_latest.pt')
    torch.save(checkpoint, latest_path)
    
    print(f"  [OK] Checkpoint saved -> {step_path}")


def load_checkpoint(ckpt_path, model, optimizer):
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    
    # Unwrap DDP or torch.compile wrappers
    model_to_load = model.module if hasattr(model, 'module') else model
    model_to_load = model_to_load._orig_mod if hasattr(model_to_load, '_orig_mod') else model_to_load
    
    model_to_load.load_state_dict(checkpoint['model'])
    
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        
    step = checkpoint['step']
    val_loss = checkpoint['val_loss']
    
    print(f"  [OK] Resumed from step {step} (val_loss={val_loss:.4f})")
    
    return step, val_loss
