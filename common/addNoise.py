import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Microsoft YaHei'  # 黑体

def add_complex_awgn(signal, snr_db):
    """
    向复数信号添加加性高斯白噪声

    Parameters:
    signal (array_like): 输入的复数信号
    snr_db (float): 期望的信噪比，单位为分贝

    Returns:
    noisy_signal (ndarray): 添加了噪声后的信号
    noise (ndarray): 生成的噪声向量
    """
    # 确保信号是NumPy数组
    signal = np.asarray(signal)
    
    # 步骤1: 计算信号平均功率
    P_signal = np.mean(np.abs(signal) ** 2)
    
    # 步骤2: 将分贝信噪比转换为线性值
    snr_linear = 10 ** (snr_db / 10)
    
    # 步骤3: 计算所需的噪声功率
    P_noise = P_signal / snr_linear
    
    # 步骤4: 计算噪声的标准差，并生成复数噪声
    sigma = np.sqrt(P_noise / 2)
    # 生成与信号长度相同的复数噪声
    noise = np.random.normal(0, sigma, signal.shape) + 1j * np.random.normal(0, sigma, signal.shape)
    
    # 步骤5: 将噪声添加到信号中
    noisy_signal = signal + noise
    
    return noisy_signal, noise

# 示例用法
if __name__ == "__main__":
    # 生成一个示例复数信号（例如，一个QPSK信号）
    N = 10000  # 信号长度
    t = np.arange(N)
    # 创建一个简单的信号：一个复指数信号
    fc = 0.1  # 归一化频率
    signal = np.exp(1j * 2 * np.pi * fc * t)
    
    # 定义信噪比
    snr_db = 10  # 10 dB
    
    # 添加噪声
    noisy_signal, generated_noise = add_complex_awgn(signal, snr_db)
    
    # 验证结果
    # 计算实际的信噪比
    P_signal_actual = np.mean(np.abs(signal) ** 2)
    P_noise_actual = np.mean(np.abs(generated_noise) ** 2)
    actual_snr_db = 10 * np.log10(P_signal_actual / P_noise_actual)
    
    print(f"目标信噪比: {snr_db:.2f} dB")
    print(f"实际信噪比: {actual_snr_db:.2f} dB")
    print(f"信号功率: {P_signal_actual:.6f}")
    print(f"噪声功率: {P_noise_actual:.6f}")
    
    # 可视化信号和噪声的星座图
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(np.real(signal), np.imag(signal), alpha=0.5, s=1)
    plt.title("原始信号星座图")
    plt.xlabel("I")
    plt.ylabel("Q")
    plt.axis('equal')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.scatter(np.real(noisy_signal), np.imag(noisy_signal), alpha=0.5, s=1)
    plt.title(f"加噪声后信号星座图 (SNR={snr_db}dB)")
    plt.xlabel("I")
    plt.ylabel("Q")
    plt.axis('equal')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()