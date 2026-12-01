import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.interpolate import interp1d
from scipy.fftpack import rfft, rfftfreq, irfft

def read_data(file_path, delimiter=',', skip_header=False):
    times = []
    distances = []
    with open(file_path, 'r') as file:
        if skip_header:
            next(file)  # Skip the header line
        for line in file:
            parts = line.strip().split('\t')
            times.append(float(parts[0]))
            distances.append(float(parts[1]))
    return np.array(times), np.array(distances)
# FFT滤波器
def fft_filter(data, cutoff_frequency, fs):
    fft_data = rfft(data)
    freqs = rfftfreq(len(data), 1/fs)
    fft_data[freqs > cutoff_frequency] = 0
    filtered_data = irfft(fft_data)
    return filtered_data

# 卡尔曼滤波
def kalman_filter(data, process_variance, measurement_variance, estimated_measurement_variance):
    n_iter = len(data)
    xhat = np.zeros(n_iter)
    P = np.zeros(n_iter)
    xhatminus = np.zeros(n_iter)
    Pminus = np.zeros(n_iter)
    K = np.zeros(n_iter)
    Q = process_variance
    R = measurement_variance
    xhat[0] = data[0]
    P[0] = estimated_measurement_variance

    for k in range(1, n_iter):
        xhatminus[k] = xhat[k-1]
        Pminus[k] = P[k-1] + Q
        K[k] = Pminus[k] / (Pminus[k] + R)
        xhat[k] = xhatminus[k] + K[k] * (data[k] - xhatminus[k])
        P[k] = (1 - K[k]) * Pminus[k]

    return xhat

# 移动平均滤波器
#def moving_average_filter(data, window_size):
#    return np.convolve(data, np.ones(window_size) / window_size, mode='same')

# Butterworth滤波器
def butterworth_filter(data, cutoff_frequency, fs, order=5):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_frequency / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y

def calculate_errors(filtered_values, true_values):
    percentage_errors = np.abs(filtered_values - true_values) / true_values
    mape = np.mean(percentage_errors) * 100  # MAPE
    std_dev = np.std(percentage_errors) * 100  # Standard deviation
    return mape, std_dev

times, distances = read_data('D:\\ranging coding\\imufilter\\rollyawpitch\\distance_time_data_original.txt')
true_times, true_distances = read_data('D:\\ranging coding\\imufilter\\rollyawpitch\\true_pitch.txt', delimiter='\t', skip_header=True)


interpolator = interp1d(true_times, true_distances, fill_value='extrapolate')
interpolated_true_distances = interpolator(times)

fs = 1 / np.mean(np.diff(times))  


fft_filtered = fft_filter(distances, 0.05, fs)
kalman_filtered = kalman_filter(distances, 0.1, 0.1, 1)
window_size = 10
#moving_average_filtered = moving_average_filter(distances, window_size)
butterworth_filtered = butterworth_filter(distances, 0.05, fs)

fft_mape, fft_std = calculate_errors(fft_filtered, interpolated_true_distances)
kalman_mape, kalman_std = calculate_errors(kalman_filtered, interpolated_true_distances)
#moving_avg_mape, moving_avg_std = calculate_errors(moving_average_filtered, interpolated_true_distances)
butterworth_mape, butterworth_std = calculate_errors(butterworth_filtered, interpolated_true_distances)

print(f"FFT Filter: MAPE = {fft_mape:.2f}%, Std Dev = {fft_std:.2f}%")
print(f"Kalman Filter: MAPE = {kalman_mape:.2f}%, Std Dev = {kalman_std:.2f}%")
#print(f"Moving Average Filter: MAPE = {moving_avg_mape:.2f}%, Std Dev = {moving_avg_std:.2f}%")
print(f"Butterworth Filter: MAPE = {butterworth_mape:.2f}%, Std Dev = {butterworth_std:.2f}%")

plt.figure(figsize=(12, 8))
plt.plot(times, distances, label='Original Distance', color='blue')
plt.plot(times, fft_filtered, label='FFT Filtered Distance', color='red')
plt.plot(times, kalman_filtered, label='Kalman Filtered Distance', color='green')
#plt.plot(times, moving_average_filtered, label='Moving Average Filtered Distance', color='purple', alpha=0.7)
plt.plot(times, butterworth_filtered, label='Butterworth Filtered Distance', color='orange')
plt.plot(times, interpolated_true_distances, label='True Distance (interpolated)', color='black', linestyle='--')
plt.xlabel('Time (seconds)')
plt.ylabel('Distance (meters)')
plt.title('Comparison of Filtered Data with True Values')
plt.legend()
plt.savefig('D:\\ranging coding\\imufilter\\rollfilter output\\Filtered_Data_Comparison_with_True.png')
plt.show()