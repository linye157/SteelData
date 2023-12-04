from utils import *


# 创建数据加载器
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)


# 训练模型
num_epochs = 100
min_loss = 1000
try:
    model=torch.load(model_path)
    print('load model success')
except:
    print('load model fail')
    
for epoch in range(num_epochs):
    for batch_X, batch_y in train_loader:
        # 将数据移动到GPU上
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        # 梯度清零
        optimizer.zero_grad()

        # 前向传播
        model=model.to(device)
        outputs = model(batch_X)

        # 计算损失
        loss = criterion(outputs, batch_y)
        if loss.item() < min_loss:
            min_loss = loss.item()
            torch.save(model, model_path)

        # 反向传播
        loss.backward()

        # 参数更新
        optimizer.step()

    print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item()}')
print('Finished Training')
print('Min loss: ', min_loss)