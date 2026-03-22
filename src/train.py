import tensorflow as tf
from src.model import create_model
import os

def load_data():
    # 使用 CIFAR-10 数据集
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
    
    # 数据预处理
    train_images = train_images / 255.0
    test_images = test_images / 255.0
    
    return (train_images, train_labels), (test_images, test_labels)

def train_model():
    # 加载数据
    (train_images, train_labels), (test_images, test_labels) = load_data()
    
    # 创建模型
    model = create_model()
    
    # 编译模型
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    # 训练模型
    history = model.fit(train_images, train_labels, epochs=10,
                      validation_data=(test_images, test_labels))
    
    # 创建模型保存目录
    os.makedirs('models', exist_ok=True)
    
    # 保存模型
    model.save('models/image_classifier.h5')
    
    return history
