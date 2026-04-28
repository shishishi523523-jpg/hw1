import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

def load_eurosat_data(data_dir='EuroSAT_RGB', img_size=(64, 64)):
    X, y = [],[]
    classes = sorted(os.listdir(data_dir))
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

    for cls_name in classes:
        cls_dir = os.path.join(data_dir, cls_name)
        if not os.path.isdir(cls_dir): continue
        
        for img_name in os.listdir(cls_dir):
            if not img_name.endswith(('.jpg', '.jpeg', '.png')): continue
            img_path = os.path.join(cls_dir, img_name)
            
            img = Image.open(img_path).convert('RGB')
            img = img.resize(img_size)
            img_array = np.array(img)
            
            X.append(img_array)
            y.append(class_to_idx[cls_name])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    N = X.shape[0]
    X_flat = X.reshape(N, -1)
    
    X_flat = X_flat / 255.0
    
    X_temp, X_test, y_temp, y_test = train_test_split(X_flat, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp)
    
    print(f"训练集: {X_train.shape[0]}, 验证集: {X_val.shape[0]}, 测试集: {X_test.shape[0]}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), classes

def get_batches(X, y, batch_size):
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    for start_idx in range(0, X.shape[0], batch_size):
        batch_idx = indices[start_idx:start_idx + batch_size]
        yield X[batch_idx], y[batch_idx]