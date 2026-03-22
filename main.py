from src.train import train_model
from src.evaluate import evaluate_model

def main():
    print('开始训练模型...')
    train_model()
    
    print('\n开始评估模型...')
    evaluate_model()

if __name__ == '__main__':
    main()
