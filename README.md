# 创建并激活虚拟环境
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

# 安装依赖
pip install -r requirements.txt

#训练模型，最优权重保存在checkpoints/best_model.pkl
python train.py

#测试集评估
python evaluate.py

https://drive.google.com/file/d/10lRVBLV55FrMKR9CnS-H1SfLjYjgCDLZ/view?usp=sharing