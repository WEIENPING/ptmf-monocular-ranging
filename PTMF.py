import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from scipy.interpolate import CubicSpline

def read_data(file_path, delimiter=',', skip_header=False):
    times = []
    distances = []
    with open(file_path, 'r') as file:
        if skip_header:
            next(file)  # Skip the header line
        for line in file:
            parts = line.strip().split(delimiter)
            times.append(float(parts[0]))
            distances.append(float(parts[1]))
    return np.array(times), np.array(distances)

def butterworth_filter(data, cutoff_frequency, fs, order=5, btype='low'):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_frequency / nyquist
    b, a = butter(order, normal_cutoff, btype=btype, analog=False)
    y = filtfilt(b, a, data)
    return y

def find_peaks_and_troughs(data):
    peaks, _ = find_peaks(data)
    troughs, _ = find_peaks(-data)
    return peaks, troughs

def calculate_midpoints(peaks, troughs):
    midpoints = []
    paired_peaks = []
    paired_troughs = []

    # Ensure the pairing of peaks and troughs is correct
    if peaks[0] > troughs[0]:
        paired_peaks = peaks
        paired_troughs = troughs
    else:
        paired_peaks = peaks
        paired_troughs = troughs

    # Calculate the midpoints between peaks and troughs
    for i in range(min(len(paired_peaks), len(paired_troughs))):
        midpoint = (paired_peaks[i] + paired_troughs[i]) // 2
        midpoints.append(midpoint)

    # Calculate the midpoints between troughs and peaks
    for i in range(min(len(paired_troughs), len(paired_peaks) - 1)):
        midpoint = (paired_troughs[i] + paired_peaks[i + 1]) // 2
        midpoints.append(midpoint)

    return np.array(midpoints)

def get_distance_at_midpoints(times, distances, midpoints):
    midpoint_times = times[midpoints]
    midpoint_distances = []

    for t in midpoint_times:
        idx = np.searchsorted(times, t)
        if idx < len(times) and times[idx] == t:
            midpoint_distances.append(distances[idx])
        else:
            if idx == 0 or idx == len(times):
                midpoint_distances.append(np.nan)
            else:
                d1 = distances[idx - 1]
                d2 = distances[idx]
                midpoint_distances.append((d1 + d2) / 2)

    return midpoint_times, np.array(midpoint_distances)

def remove_outliers(data, threshold=1):
    mean = np.mean(data)
    std = np.std(data)
    return np.where(np.abs(data - mean) > threshold * std, mean, data)

def emd(signal, max_imf=-1):
    def is_monotonic(x):
        return np.all(np.diff(x) >= 0) or np.all(np.diff(x) <= 0)

    imfs = []
    residual = signal.copy()

    while (max_imf == -1 or len(imfs) < max_imf) and np.std(residual) > 0.1 * np.std(signal):
        h = residual
        sd = np.inf

        while sd > 0.1:
            local_maxima = (np.diff(np.sign(np.diff(h))) < 0).nonzero()[0] + 1
            local_minima = (np.diff(np.sign(np.diff(h))) > 0).nonzero()[0] + 1

            if len(local_maxima) < 2 or len(local_minima) < 2:
                break

            maxima_spline = CubicSpline(local_maxima, h[local_maxima])
            minima_spline = CubicSpline(local_minima, h[local_minima])

            upper_envelope = maxima_spline(np.arange(len(h)))
            lower_envelope = minima_spline(np.arange(len(h)))

            mean_envelope = (upper_envelope + lower_envelope) / 2
            h1 = h - mean_envelope

            sd = np.sum((h - h1) ** 2) / np.sum(h ** 2 + 1e-10)

            h = h1

        imfs.append(h)
        residual -= h

        if is_monotonic(residual):
            break

    imfs.append(residual)
    return imfs

def eemd(signal, num_ensembles=100, noise_strength=0.2, max_imf=-1):
    signal_length = len(signal)
    imf_accumulator = []

    for _ in range(num_ensembles):
        noise = noise_strength * np.random.normal(size=signal_length)
        noisy_signal = signal + noise
        imfs = emd(noisy_signal, max_imf)

        while len(imf_accumulator) < len(imfs):
            imf_accumulator.append(np.zeros(signal_length))

        for j, imf in enumerate(imfs):
            imf_accumulator[j] += imf

    eIMFs = np.array([imf_sum / num_ensembles for imf_sum in imf_accumulator])
    return eIMFs

def calculate_errors(filtered_values, true_values):
    percentage_errors = np.abs(filtered_values - true_values) / true_values
    mape = np.mean(percentage_errors) * 100  # MAPE
    std_dev = np.std(percentage_errors) * 100  # Standard deviation
    return mape, std_dev

# Read data
file_path = 'D:\\ranging coding\\video distance output\\distance_time_data_original.txt'
times, distances = read_data(file_path)

# Sampling rate
fs = 1 / np.mean(np.diff(times))

# High frequency filter parameters
high_cutoff_frequency = 0.3  # High frequency filter cutoff frequency in Hz
high_order = 1  # Filter order

# Apply high frequency filter to remove high frequency noise
high_filtered = butterworth_filter(distances, high_cutoff_frequency, fs, high_order, btype='low')

# Find peaks and troughs
peaks, troughs = find_peaks_and_troughs(high_filtered)
midpoints = calculate_midpoints(peaks, troughs)

# Get distance values at midpoints
midpoint_times, midpoint_distances = get_distance_at_midpoints(times, high_filtered, midpoints)

# Sort midpoint data to ensure it is connected in time order
sorted_indices = np.argsort(midpoint_times)
sorted_midpoint_times = midpoint_times[sorted_indices]
sorted_midpoint_distances = midpoint_distances[sorted_indices]

# Plot step 1: Original Data

#plt.figure(figsize=(12, 8))
#plt.plot(times, distances, label='Measured Distance', color='blue')
plt.figure(figsize=(12, 8))
plt.plot(times, distances, label='Measured Distance', color='dimgray')

plt.xlabel('Time (seconds)', fontsize=18)  # 调整x轴标题的字体大小
plt.ylabel('Distance (meters)', fontsize=18)  # 调整y轴标题的字体大小
plt.ylim(0, 25000)
plt.xlim(times[0], times[-1])
#plt.title('Original Distance vs. Time', fontsize=18)  # 调整图表标题的字体大小

#plt.xticks(np.arange(times[0], times[-1] + 1, 1), fontsize=18)
plt.xticks(fontsize=18)  # 调整x轴数字的字体大小
plt.yticks(fontsize=18)  # 调整y轴数字的字体大小
plt.legend(fontsize=12)  # 调整图例字体大小
plt.show()

# Plot step 2: Original Data + High Frequency Filtered Data + Midpoints before removing outliers
plt.figure(figsize=(12, 8))
plt.plot(times, distances, label='Measured Distance', color='darkgray')
plt.plot(times, high_filtered, label='Butterworth Filtered Distance', color='green')
plt.plot(times[peaks], high_filtered[peaks], 'rx', label='Peaks')
plt.plot(times[troughs], high_filtered[troughs], 'gx', label='Troughs')
plt.plot(sorted_midpoint_times, sorted_midpoint_distances, 'bo', label='Midpoints Before Removing Outliers')
plt.xlabel('Time (seconds)', fontsize=18)
plt.ylabel('Distance (meters)', fontsize=18)
plt.ylim(0, 25000)
plt.xlim(times[0], times[-1])
#plt.title('Original Distance, Filtered Data, and Midpoints Before Removing Outliers vs. Time', fontsize=18)
plt.xticks(fontsize=18)  # 调整x轴数字的字体大小
plt.yticks(fontsize=18)  # 调整y轴数字的字体大小
plt.legend(fontsize=12)
plt.show()

# Remove outliers from midpoint distances
adjusted_midpoint_distances = remove_outliers(sorted_midpoint_distances)

# Plot step 3: Original Data + Filtered Data + Adjusted Midpoints (Before EEMD Filtering)
plt.figure(figsize=(12, 8))
plt.plot(times, distances, label='Measured Distance', color='darkgray')
plt.plot(times, high_filtered, label='Butterworth Filtered Distance', color='green')
plt.plot(times[peaks], high_filtered[peaks], 'rx', label='Peaks')
plt.plot(times[troughs], high_filtered[troughs], 'gx', label='Troughs')
plt.plot(sorted_midpoint_times, sorted_midpoint_distances, 'bo', label='Midpoints Before Removing Outliers')
plt.plot(sorted_midpoint_times, adjusted_midpoint_distances, 'mo-', label='Adjusted Midpoints')
plt.xlabel('Time (seconds)', fontsize=18)
plt.ylabel('Distance (meters)', fontsize=18)
plt.ylim(0, 25000)
plt.xlim(times[0], times[-1])
#plt.title('Original Distance, Filtered Data, and Adjusted Midpoints (Before EEMD Filtering) vs. Time', fontsize=18)
plt.xticks(fontsize=18)  # 调整x轴数字的字体大小
plt.yticks(fontsize=18)  # 调整y轴数字的字体大小
plt.legend(fontsize=12)
plt.show()

# Apply EEMD to smooth midpoints
eemd_imfs = eemd(adjusted_midpoint_distances, num_ensembles=100, noise_strength=0.2, max_imf=5)
# 选择适当的IMF进行信号重构，这里假设选择IMF 2到IMF 4
reconstructed_midpoint_distances = np.sum(eemd_imfs[3:4], axis=0)

# 调整均值，使重构信号的均值与原始信号一致
reconstructed_mean = np.mean(reconstructed_midpoint_distances)
original_mean = np.mean(adjusted_midpoint_distances)
adjusted_reconstructed_midpoint_distances = reconstructed_midpoint_distances - reconstructed_mean + original_mean

# Read true values
true_file_path = 'D:\\ranging coding\\true_distance_data.txt'
true_distances_raw = np.loadtxt(true_file_path, delimiter='\t', skiprows=1)
true_distances = true_distances_raw[:, 1]

# Scale the true times to match the original times
true_times = np.linspace(times[0], times[-1], len(true_distances))

# Interpolate true distances to the midpoint times
true_distances_interpolated = np.interp(sorted_midpoint_times, true_times, true_distances)

# Calculate errors
mape, std_dev = calculate_errors(adjusted_reconstructed_midpoint_distances, true_distances_interpolated)
print(f"MAPE: {mape:.2f}%, Std Dev: {std_dev:.2f}%")

# Plot step 4: Original Data + Filtered Data + Midpoints + Adjusted Midpoints + Smoothed Midpoints + True Distance
plt.figure(figsize=(12, 8))
plt.plot(times, distances, label='Measured Distance', color='darkgray')
plt.plot(times, high_filtered, label='Butterworth Filtered Distance', color='green')
plt.plot(times[peaks], high_filtered[peaks], 'rx', label='Peaks')
plt.plot(times[troughs], high_filtered[troughs], 'gx', label='Troughs')
plt.plot(sorted_midpoint_times, sorted_midpoint_distances, 'bo', label='Midpoints Before Removing Outliers')
plt.plot(sorted_midpoint_times, adjusted_midpoint_distances, 'mo-', label='Adjusted Midpoints')
plt.plot(sorted_midpoint_times, adjusted_reconstructed_midpoint_distances, 'r-', label='Smoothed Midpoints (EEMD)')
plt.plot(true_times, true_distances, 'k--', label='True Distance')
plt.xlabel('Time (seconds)', fontsize=18)
plt.ylabel('Distance (meters)', fontsize=18)
plt.ylim(0, 25000)
plt.xlim(times[0], times[-1])
#plt.title('Distance vs. Time with All Processing Steps', fontsize=18)
plt.xticks(fontsize=18)  # 调整x轴数字的字体大小
plt.yticks(fontsize=18)  # 调整y轴数字的字体大小
plt.legend(fontsize=12)
plt.show()

# Plot each IMF component
time = np.arange(len(adjusted_midpoint_distances))
plt.figure(figsize=(12, 12))
plt.subplot(len(eemd_imfs) + 1, 1, 1)
plt.plot(time, adjusted_midpoint_distances, 'r')
plt.title("Original Adjusted Midpoint Distances", fontsize=18)
plt.xlabel("Time", fontsize=18)
plt.ylabel("Amplitude", fontsize=18)
plt.xticks(fontsize=18)  # 调整x轴数字的字体大小
plt.yticks(fontsize=18)  # 调整y轴数字的字体大小

for i, imf in enumerate(eemd_imfs):
    plt.subplot(len(eemd_imfs) + 1, 1, i + 2)
    plt.plot(time, imf, 'g')
    plt.title(f"IMF {i + 1}", fontsize=18)
    plt.xlabel("Time", fontsize=18)
    plt.ylabel("Amplitude", fontsize=18)
    plt.xticks(fontsize=16)  # 调整x轴数字的字体大小
    plt.yticks(fontsize=16)  # 调整y轴数字的字体大小
plt.tight_layout()
plt.show()