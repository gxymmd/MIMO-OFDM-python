import numpy as np

def addCFO(signal, normalized_offset, Nfft):
    """
    添加归一化频偏
    
    参数:
        signal: 输入信号
        normalized_offset: 归一化频偏 [-0.5, 0.5]
                          normalized_offset = 实际频偏 / 采样率
        Nfft: FFT点数
        
    返回:
        frequency_shifted_signal: 添加频偏后的信号
    """
    signal = np.asarray(signal)
    n = len(signal)
    
    # 生成相位旋转序列
    n_samples = np.arange(n)
    phase_rotation = np.exp(2j * np.pi * normalized_offset * n_samples/Nfft)
    
    # 应用频偏
    if np.iscomplexobj(signal):
        frequency_shifted_signal = signal * phase_rotation
    else:
        frequency_shifted_signal = signal.astype(complex) * phase_rotation
    
    return frequency_shifted_signal