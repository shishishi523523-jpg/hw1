import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from model import MLP, CrossEntropyLoss, SGD
from data_loader import load_eurosat_data, get_batches

def train_and_evaluate():

    (X_train, y_train), (X_val, y_val), (X_test, y_test), classes = load_eurosat_data()
    os.makedirs("checkpoints", exist_ok=True)
    

    with open('checkpoints/test_data.pkl', 'wb') as f:
        pickle.dump(((X_test, y_test), classes), f)

    input_dim = X_train.shape[1]
    num_classes = len(classes)

    hyperparams_grid =[
        {'hidden_dim': 128, 'lr': 0.01, 'weight_decay': 0.001, 'activation': 'relu'},
        {'hidden_dim': 64,  'lr': 0.05, 'weight_decay': 0.0,   'activation': 'relu'}
    ]
    
    best_global_val_acc = 0.0
    best_hyperparams = None
    best_history = {}
    epochs = 20
    batch_size = 64

    for params in hyperparams_grid:
        print(f"\n开始测试超参数组合: {params} ")
        model = MLP(input_dim, params['hidden_dim'], num_classes, activation=params['activation'])
        loss_fn = CrossEntropyLoss()
        optimizer = SGD(model.layers, lr=params['lr'], weight_decay=params['weight_decay'])
        
        history = {'train_loss':[], 'val_loss': [], 'val_acc':[]}
        best_local_val_acc = 0.0
        
        for epoch in range(epochs):
            train_losses =[]
            for X_batch, y_batch in get_batches(X_train, y_train, batch_size):
                logits = model.forward(X_batch)
                loss = loss_fn.forward(logits, y_batch)
                dout = loss_fn.backward()
                model.backward(dout)
                optimizer.step()
                train_losses.append(loss)
                
            avg_train_loss = np.mean(train_losses)
            
            val_logits = model.forward(X_val)
            avg_val_loss = loss_fn.forward(val_logits, y_val)
            val_preds = np.argmax(val_logits, axis=1)
            val_acc = np.mean(val_preds == y_val)
            
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_acc'].append(val_acc)
            
            if (epoch + 1) % 10 == 0:
                optimizer.lr *= 0.5
            
            print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")
            
            if val_acc > best_local_val_acc:
                best_local_val_acc = val_acc

            if val_acc > best_global_val_acc:
                best_global_val_acc = val_acc
                best_hyperparams = params
                best_history = history

                with open('checkpoints/best_model.pkl', 'wb') as f:
                    pickle.dump({
                        'weights': model.get_weights(),
                        'params': params
                    }, f)

    print(f"最佳超参数组合: {best_hyperparams}")
    print(f"最佳验证集准确率: {best_global_val_acc:.4f}")

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(best_history['train_loss'], label='Train Loss')
    plt.plot(best_history['val_loss'], label='Validation Loss')
    plt.title('Loss Curve (Best Model)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(best_history['val_acc'], label='Validation Accuracy', color='green')
    plt.title('Accuracy Curve (Best Model)')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('learning_curves.png')
    print("曲线图已保存为 'learning_curves.png'")

if __name__ == '__main__':
    train_and_evaluate()