import tensorflow as tf
from src.model import create_model

def evaluate_model():
    # 加载数据
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
    test_images = test_images / 255.0
    
    # 加载模型
    model = tf.keras.models.load_model('models/image_classifier.h5')
    
    # 评估模型
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
    print(f'Test accuracy: {test_acc}')
    
    return test_acc
