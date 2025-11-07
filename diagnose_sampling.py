import torch
import numpy as np

# 模拟采样过程
T = 1000
device = "cuda" if torch.cuda.is_available() else "cpu"

# 创建噪声调度
beta = np.linspace(0.0001, 0.02, T)
alpha = 1 - beta
alpha_bar = np.cumprod(alpha)

beta_t = torch.tensor(beta, dtype=torch.float32).to(device)
alpha_t = torch.tensor(alpha, dtype=torch.float32).to(device)
alpha_bar_t = torch.tensor(alpha_bar, dtype=torch.float32).to(device)

print("=" * 70)
print("Diagnosing Sampling Process")
print("=" * 70)

# 测试1: 初始噪声分布
print("\n[1] Initial noise distribution difference:")
x_uniform = torch.rand(16, 1, 28, 28).to(device)
x_normal = torch.randn(16, 1, 28, 28).to(device)

print(f"  均匀分布 torch.rand:  范围=[{x_uniform.min():.3f}, {x_uniform.max():.3f}], 均值={x_uniform.mean():.3f}, 标准差={x_uniform.std():.3f}")
print(f"  正态分布 torch.randn: 范围=[{x_normal.min():.3f}, {x_normal.max():.3f}], 均值={x_normal.mean():.3f}, 标准差={x_normal.std():.3f}")

# 测试2: 模拟逆扩散一步
print("\n2️⃣ 逆扩散一步的影响:")
i = 999  # 最后一个时间步
with torch.no_grad():
    # 假设模型预测噪声为0（最简单的情况）
    noise_pred = torch.zeros_like(x_uniform)

    # 均匀分布初始化的情况
    z_uniform = torch.rand_like(x_uniform)
    x_next_uniform = (1 / torch.sqrt(alpha_t[i])) * (x_uniform - (beta_t[i] / torch.sqrt(1 - alpha_bar_t[i])) * noise_pred) + torch.sqrt(beta_t[i]) * z_uniform

    # 正态分布初始化的情况
    z_normal = torch.randn_like(x_normal)
    x_next_normal = (1 / torch.sqrt(alpha_t[i])) * (x_normal - (beta_t[i] / torch.sqrt(1 - alpha_bar_t[i])) * noise_pred) + torch.sqrt(beta_t[i]) * z_normal

print(f"  均匀分布初始化 → 范围=[{x_next_uniform.min():.3f}, {x_next_uniform.max():.3f}], 均值={x_next_uniform.mean():.3f}")
print(f"  正态分布初始化 → 范围=[{x_next_normal.min():.3f}, {x_next_normal.max():.3f}], 均值={x_next_normal.mean():.3f}")

# 测试3: 显示函数的影响
print("\n3️⃣ show_images 函数的影响:")
images_uniform = x_uniform.cpu()
images_uniform_normalized = (images_uniform + 1) / 2
images_uniform_clamped = torch.clamp(images_uniform_normalized, 0, 1)

images_normal = x_normal.cpu()
images_normal_normalized = (images_normal + 1) / 2
images_normal_clamped = torch.clamp(images_normal_normalized, 0, 1)

print(f"  均匀分布 [0,1]:")
print(f"    原始: [{images_uniform.min():.3f}, {images_uniform.max():.3f}]")
print(f"    (x+1)/2: [{images_uniform_normalized.min():.3f}, {images_uniform_normalized.max():.3f}]")
print(f"    clamp: [{images_uniform_clamped.min():.3f}, {images_uniform_clamped.max():.3f}]")
print(f"    最终显示范围: [{images_uniform_clamped.min():.3f}, {images_uniform_clamped.max():.3f}] ← 全部在 [0.5, 1.0]")

print(f"\n  正态分布 N(0,1):")
print(f"    原始: [{images_normal.min():.3f}, {images_normal.max():.3f}]")
print(f"    (x+1)/2: [{images_normal_normalized.min():.3f}, {images_normal_normalized.max():.3f}]")
print(f"    clamp: [{images_normal_clamped.min():.3f}, {images_normal_clamped.max():.3f}]")
print(f"    最终显示范围: [{images_normal_clamped.min():.3f}, {images_normal_clamped.max():.3f}] ← 覆盖 [0, 1]")

# 测试4: 训练时的噪声不匹配
print("\n4️⃣ 训练时的噪声不匹配问题:")
x_0 = torch.randn(4, 1, 28, 28).to(device) * 0.5  # 模拟归一化的MNIST图像

# forward_diffusion内部生成的噪声
noise_real = torch.randn_like(x_0)

# 训练代码中生成的错误噪声
noise_wrong = torch.rand_like(x_0)

print(f"  真实噪声(forward_diffusion内部): 范围=[{noise_real.min():.3f}, {noise_real.max():.3f}], 均值={noise_real.mean():.3f}")
print(f"  错误噪声(训练代码中):          范围=[{noise_wrong.min():.3f}, {noise_wrong.max():.3f}], 均值={noise_wrong.mean():.3f}")
print(f"  💥 模型学到的是预测 [0,1] 均匀分布，而不是 N(0,1) 正态分布！")

print("\n" + "=" * 70)
print("📊 结论：")
print("=" * 70)
print("1. 训练时：模型学习预测均匀分布噪声 [0,1]（错误！）")
print("2. 采样时：使用均匀分布初始化 [0,1]（与训练匹配，但都是错的）")
print("3. 结果：生成的图像值域偏向 [0.5, 1.0]，显示时可能全黑或全白")
print("4. Loss下降：模型确实在学习，但学的是错误的分布映射")
print("=" * 70)
