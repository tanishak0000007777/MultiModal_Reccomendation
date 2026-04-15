"""
Training Script for All Models
"""

import os
import torch
import torch.nn as nn
from tqdm import tqdm


def train_model(model, train_loader, val_loader, num_epochs=15, 
                learning_rate=1e-4, device='cuda', save_path='checkpoint.pth',
                early_stopping_patience=3):
    """
    Train any model
    """
    model = model.to(device)
    
    criterion = nn.MSELoss()  # For regression (ranking scores 0-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Train
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch in pbar:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device).unsqueeze(1)
            interaction_types = batch['interaction_type']
            
            optimizer.zero_grad()
            
            # Forward - check if model uses interaction types
            if hasattr(model, 'uses_interaction') and model.uses_interaction:
                outputs = model(images, input_ids, attention_mask, interaction_types)
            else:
                outputs = model(images, input_ids, attention_mask)
            
            loss = criterion(outputs, labels)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]'):
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device).unsqueeze(1)
                interaction_types = batch['interaction_type']
                
                # Forward - check if model uses interaction types
                if hasattr(model, 'uses_interaction') and model.uses_interaction:
                    outputs = model(images, input_ids, attention_mask, interaction_types)
                else:
                    outputs = model(images, input_ids, attention_mask)
                
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f'\nEpoch {epoch+1}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {avg_val_loss:.4f}')
        
        # Scheduler
        scheduler.step(avg_val_loss)
        
        # Save best
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss
            }, save_path)
            print(f'  ✓ Model saved (val_loss: {avg_val_loss:.4f})')
        else:
            patience_counter += 1
            print(f'  Val loss did not improve ({patience_counter}/{early_stopping_patience})')
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f'\nEarly stopping triggered')
            break
    
    print('\n✓ Training completed!')
    return model