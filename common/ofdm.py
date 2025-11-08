import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class OFDM:
    def __init__(self, num_subcarriers=64, cp_length=16):
        """
        简化OFDM调制器初始化
        
        参数:
            num_subcarriers: 子载波数量
            cp_length: 循环前缀长度
        """
        self.N = num_subcarriers  # 子载波数量
        self.cp_len = cp_length   # 循环前缀长度
        
    def ofdm_modulate(self, freq_domain_symbols):
        """
        OFDM调制
        将频域符号调制为时域OFDM信号
        
        参数:
            freq_domain_symbols: 频域符号序列
            
        返回:
            time_domain_signal: 时域OFDM信号
        """
        # 确保符号数量等于子载波数量的整数倍
        num_symbols = len(freq_domain_symbols) // self.N
        if len(freq_domain_symbols) % self.N != 0:
            print(f"警告: 符号数量({len(freq_domain_symbols)})不是子载波数量({self.N})的整数倍")
            freq_domain_symbols = freq_domain_symbols[:num_symbols * self.N]
        
        # 重塑为OFDM符号矩阵 (每个符号包含N个子载波)
        ofdm_symbols_freq = freq_domain_symbols.reshape(num_symbols, self.N)
        
        # IFFT变换到时域
        ofdm_symbols_time = ifft(ofdm_symbols_freq, axis=1)
        
        # 添加循环前缀
        ofdm_signal_with_cp = []
        for i in range(num_symbols):
            # 取每个符号的最后cp_len个样本作为循环前缀
            cyclic_prefix = ofdm_symbols_time[i, -self.cp_len:]
            # 将循环前缀添加到符号前面
            symbol_with_cp = np.concatenate([cyclic_prefix, ofdm_symbols_time[i]])
            ofdm_signal_with_cp.append(symbol_with_cp)
        
        # 将所有符号连接成一个长序列
        time_domain_signal = np.concatenate(ofdm_signal_with_cp)
        
        return time_domain_signal
    
    def ofdm_demodulate(self, time_domain_signal):
        """
        OFDM解调
        将时域OFDM信号解调为频域符号
        
        参数:
            time_domain_signal: 时域OFDM信号
            
        返回:
            freq_domain_symbols: 频域符号序列
        """
        # 每个OFDM符号的总长度 (子载波数 + 循环前缀)
        symbol_total_length = self.N + self.cp_len
        
        # 确保信号长度是符号总长度的整数倍
        num_symbols = len(time_domain_signal) // symbol_total_length
        if len(time_domain_signal) % symbol_total_length != 0:
            print(f"警告: 信号长度({len(time_domain_signal)})不是符号长度({symbol_total_length})的整数倍")
            time_domain_signal = time_domain_signal[:num_symbols * symbol_total_length]
        
        # 重塑为符号矩阵
        symbols_reshaped = time_domain_signal.reshape(num_symbols, symbol_total_length)
        
        # 移除循环前缀并做FFT
        freq_domain_symbols = []
        for i in range(num_symbols):
            # 移除循环前缀 (取后N个样本)
            symbol_no_cp = symbols_reshaped[i, self.cp_len:]
            # FFT变换回频域
            freq_symbol = fft(symbol_no_cp)
            freq_domain_symbols.append(freq_symbol)
        
        # 将所有频域符号连接成一个长序列
        freq_domain_symbols = np.concatenate(freq_domain_symbols)
        
        return freq_domain_symbols
    
if __name__ == "__main__":
    import qammod
    import addNoise
    import addSTO
    import addCFO

    bits = np.random.randint(0, 2, size=4096*4)
    print(f"len {len(bits)}")
    
    mode_symb = qammod.qammod(bits, '16qam')
    print(f"len mode_symb {len(mode_symb)}")
    print(isinstance(mode_symb, np.ndarray)) 
    mode_symb[12*273:] = 0
    plt.scatter(np.real(mode_symb), np.imag(mode_symb), alpha=0.6)
    plt.show()
    ofdm = OFDM(4096, 352)
    td_sig = ofdm.ofdm_modulate(mode_symb)
    print(td_sig)
    plt.plot(np.abs(td_sig))
    plt.show()

    # 无噪声，无时延，无频偏
    fd_sig = ofdm.ofdm_demodulate(td_sig)
    print(td_sig)
    plt.scatter(np.real(fd_sig), np.imag(fd_sig), alpha=0.6)
    plt.title(f"无噪声，无时延，无频偏")
    plt.show()

    # 有噪声，无时延，无频偏
    td_sig_noise, noise = addNoise.add_complex_awgn(td_sig, 20)
    print(isinstance(td_sig_noise, np.ndarray)) 
    fd_sig_noise = ofdm.ofdm_demodulate(td_sig_noise)
    print(fd_sig_noise)
    plt.scatter(np.real(fd_sig_noise), np.imag(fd_sig_noise), alpha=0.6)
    plt.title(f"有噪声，无时延，无频偏")
    plt.show()  

    # 无噪声，有时延，无频偏
    td_sig_sto = addSTO.addSTO(td_sig, 20)
    print(isinstance(td_sig_sto, np.ndarray)) 
    fd_sig_sto = ofdm.ofdm_demodulate(td_sig_sto)
    print(fd_sig_sto)
    plt.scatter(np.real(fd_sig_sto), np.imag(fd_sig_sto), alpha=0.6)
    plt.title(f"无噪声，有时延，无频偏")
    plt.show() 

    # 无噪声，无时延，有频偏
    td_sig_cfo = addCFO.addCFO(td_sig, 0.01, 4096)
    print(isinstance(td_sig_cfo, np.ndarray)) 
    fd_sig_cfo = ofdm.ofdm_demodulate(td_sig_cfo)
    print(fd_sig_cfo)
    plt.scatter(np.real(fd_sig_cfo), np.imag(fd_sig_cfo), alpha=0.6)
    plt.title(f"无噪声，无时延，有频偏")
    plt.show() 
