import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from model import MLP

def load_model_and_data():
    with open('checkpoints/test_data.pkl', 'rb') as f:
        (X_test, y_test), classes = pickle.load(f)
        
    with open('checkpoints/best_model.pkl', 'rb') as f:
        data = pickle.load(f)
        weights = data['weights']
        params = data['params']
        
    input_dim = X_test.shape[1]
    num_classes = len(classes)
    model = MLP(input_dim, params['hidden_dim'], num_classes, activation=params['activation'])
    model.load_weights(weights)
    
    return model, X_test, y_test, classes, weights[0] 

def evaluate():
    model, X_test, y_test, classes, W1 = load_model_and_data()

    test_logits = model.forward(X_test)
    test_preds = np.argmax(test_logits, axis=1)
    test_acc = np.mean(test_preds == y_test)
    print(f"测试集准确率: {test_acc * 100:.2f}%")

    cm = confusion_matrix(y_test, test_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    

    plt.figure(figsize=(15, 3))
    for i in range(5):
        w = W1[:, i] 
        w_img = w.reshape(64, 64, 3)
        w_min, w_max = np.min(w_img), np.max(w_img)
        w_img_norm = (w_img - w_min) / (w_max - w_min)
        
        plt.subplot(1, 5, i+1)
        plt.imshow(w_img_norm)
        plt.title(f'Hidden Neuron {i}')
        plt.axis('off')
    plt.suptitle('First Hidden Layer Weight Patterns', y=1.05)
    plt.savefig('weight_visualization.png')

    errors_idx = np.where(test_preds != y_test)[0]
    
    plt.figure(figsize=(15, 6))
    num_errors_to_show = min(5, len(errors_idx))
    for i in range(num_errors_to_show):
        idx = errors_idx[i]
        img_recovered = (X_test[idx].reshape(64, 64, 3) * 255).astype(np.uint8)
        
        true_label = classes[y_test[idx]]
        pred_label = classes[test_preds[idx]]
        
        plt.subplot(1, 5, i+1)
        plt.imshow(img_recovered)
        plt.title(f'T: {true_label}\nP: {pred_label}', color='red')
        plt.axis('off')
    plt.suptitle('Error Analysis (Misclassified Images)', y=1.05)
    plt.savefig('error_analysis.png')

if __name__ == '__main__':
    evaluate()