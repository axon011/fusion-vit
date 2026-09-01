"""
Unified checkpoint management utilities for all models.
"""
import os
import torch
from datetime import datetime


class CheckpointManager:
    """
    Unified checkpoint manager for saving and loading model checkpoints.
    All models save to: models/checkpoints/
    """
    
    DEFAULT_CHECKPOINT_DIR = 'models/checkpoints'
    
    def __init__(self, checkpoint_dir=None):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to save checkpoints (default: models/checkpoints)
        """
        self.checkpoint_dir = checkpoint_dir or self.DEFAULT_CHECKPOINT_DIR
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
    def get_checkpoint_path(self, model_name, epoch=None, tag=None):
        """
        Generate checkpoint filepath.
        
        Args:
            model_name: Name of the model (e.g., 'RL4EViT', 'BaseViT')
            epoch: Training epoch (optional)
            tag: Additional tag (optional, e.g., 'best', 'final')
        
        Returns:
            filepath: Full path to checkpoint file
        """
        parts = [model_name]
        
        if epoch is not None:
            parts.append(f'epoch_{epoch}')
        
        if tag is not None:
            parts.append(tag)
        
        filename = '_'.join(parts) + '.pth'
        return os.path.join(self.checkpoint_dir, filename)
    
    def save(self, model, filepath=None, model_name=None, epoch=None, 
             optimizer=None, scheduler=None, metrics=None, **kwargs):
        """
        Save model checkpoint.
        
        Args:
            model: Model to save (must have state_dict())
            filepath: Full path to save (if None, auto-generated)
            model_name: Name of model (used if filepath is None)
            epoch: Training epoch
            optimizer: Optimizer to save state (optional)
            scheduler: Learning rate scheduler to save (optional)
            metrics: Dictionary of metrics to save (optional)
            **kwargs: Additional items to save
        
        Returns:
            filepath: Path where checkpoint was saved
        """
        if filepath is None:
            if model_name is None:
                raise ValueError("Either filepath or model_name must be provided")
            filepath = self.get_checkpoint_path(model_name, epoch)
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Build checkpoint
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'epoch': epoch,
            'model_name': model_name or model.__class__.__name__,
            'timestamp': datetime.now().isoformat()
        }
        
        # Add optimizer state
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        # Add scheduler state
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        # Add metrics
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        # Add any additional items
        checkpoint.update(kwargs)
        
        # Save
        torch.save(checkpoint, filepath)
        print(f"[Checkpoint] Saved to {filepath}")
        
        return filepath
    
    def load(self, filepath, model, optimizer=None, scheduler=None, 
             strict=True, device='cpu'):
        """
        Load model checkpoint.
        
        Args:
            filepath: Path to checkpoint
            model: Model to load state into
            optimizer: Optimizer to load state into (optional)
            scheduler: Scheduler to load state into (optional)
            strict: Whether to strictly enforce state dict matching
            device: Device to load checkpoint to
        
        Returns:
            checkpoint: Full checkpoint dictionary
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")
        
        # Load checkpoint
        checkpoint = torch.load(filepath, map_location=device)
        
        # Load model state
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        else:
            # Backward compatibility: assume checkpoint is just state_dict
            model.load_state_dict(checkpoint, strict=strict)
        
        # Load optimizer state
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        epoch = checkpoint.get('epoch', 0)
        model_name = checkpoint.get('model_name', 'Unknown')
        print(f"[Checkpoint] Loaded {model_name} from {filepath} (epoch {epoch})")
        
        return checkpoint
    
    def list_checkpoints(self, model_name=None):
        """
        List all available checkpoints.
        
        Args:
            model_name: Filter by model name (optional)
        
        Returns:
            checkpoints: List of checkpoint filenames
        """
        if not os.path.exists(self.checkpoint_dir):
            return []
        
        checkpoints = []
        for f in os.listdir(self.checkpoint_dir):
            if f.endswith('.pth'):
                if model_name is None or model_name in f:
                    checkpoints.append(f)
        
        return sorted(checkpoints)
    
    def get_latest_checkpoint(self, model_name):
        """
        Get the latest checkpoint for a model.
        
        Args:
            model_name: Name of the model
        
        Returns:
            filepath: Path to latest checkpoint, or None if not found
        """
        checkpoints = self.list_checkpoints(model_name)
        
        if not checkpoints:
            return None
        
        # Sort by modification time
        checkpoint_paths = [os.path.join(self.checkpoint_dir, c) for c in checkpoints]
        latest = max(checkpoint_paths, key=os.path.getmtime)
        
        return latest
    
    def delete_old_checkpoints(self, model_name, keep=5):
        """
        Delete old checkpoints, keeping only the most recent ones.
        
        Args:
            model_name: Name of the model
            keep: Number of checkpoints to keep
        """
        checkpoints = self.list_checkpoints(model_name)
        
        if len(checkpoints) <= keep:
            return
        
        # Sort by modification time
        checkpoint_paths = [os.path.join(self.checkpoint_dir, c) for c in checkpoints]
        checkpoint_paths.sort(key=os.path.getmtime, reverse=True)
        
        # Delete old ones
        for old_path in checkpoint_paths[keep:]:
            os.remove(old_path)
            print(f"[Checkpoint] Deleted old checkpoint: {os.path.basename(old_path)}")


# Convenience functions for backward compatibility
def save_checkpoint(model, filepath, epoch=None, optimizer=None, **kwargs):
    """
    Save checkpoint using default checkpoint manager.
    
    Args:
        model: Model to save
        filepath: Path to save checkpoint
        epoch: Training epoch
        optimizer: Optimizer state (optional)
        **kwargs: Additional items to save
    
    Returns:
        filepath: Path where checkpoint was saved
    """
    manager = CheckpointManager()
    return manager.save(model, filepath=filepath, epoch=epoch, 
                       optimizer=optimizer, **kwargs)


def load_checkpoint(filepath, model, optimizer=None, strict=True, device='cpu'):
    """
    Load checkpoint using default checkpoint manager.
    
    Args:
        filepath: Path to checkpoint
        model: Model to load into
        optimizer: Optimizer to load into (optional)
        strict: Strict loading
        device: Device to load to
    
    Returns:
        checkpoint: Full checkpoint dictionary
    """
    manager = CheckpointManager()
    return manager.load(filepath, model, optimizer=optimizer, 
                       strict=strict, device=device)
