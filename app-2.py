
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import butter, filtfilt, find_peaks, welch

st.set_page_config(page_title='Walking Motion Analysis', layout='wide')

ACC_DEFAULT = 'Linear Accelerometer-Table 1.csv'
LOC_DEFAULT = 'Location-Table 1.csv'


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [c for c in df.columns if not str(c).startswith('Unnamed')]
    df = df[keep_cols].copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_csv(path: Path) -> pd.DataFrame:
    return clean_dataframe(pd.read_csv(path))


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_m = 6_371_000.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * radius_m * np.arcsin(np.sqrt(a)))


def bandpass_filter(signal: np.ndarray, fs: float, low_hz: float = 0.8, high_hz: float = 3.0) -> np.ndarray:
    nyquist = fs / 2.0
    b, a = butter(4, [low_hz / nyquist, high_hz / nyquist], btype='band')
    return filtfilt(b, a, signal)


def analyze_acceleration(acc_df: pd.DataFrame) -> dict:
    acc_df = acc_df.sort_values('Time (s)').reset_index(drop=True)
    axes = ['X (m/s^2)', 'Y (m/s^2)', 'Z (m/s^2)']
    t = acc_df['Time (s)'].to_numpy()
    fs = float(1.0 / np.mean(np.diff(t)))

    rows = []
    filtered_signals = {}

    for axis in axes:
        x = acc_df[axis].to_numpy(dtype=float)
        x = x - np.nanmean(x)
        filtered = bandpass_filter(x, fs=fs)
        filtered_signals[axis] = filtered

        freq, power = welch(filtered, fs=fs, nperseg=min(2048, len(filtered)))
        mask = (freq >= 0.8) & (freq <= 3.0)
        freq_band = freq[mask]
        power_band = power[mask]

        dominant_idx = int(np.argmax(power_band))
        dominant_frequency_hz = float(freq_band[dominant_idx])
        spectral_ratio = float(power_band[dominant_idx] / np.sum(power_band))

        centered = filtered - np.mean(filtered)
        autocorr = np.correlate(centered, centered, mode='full')[len(centered) - 1 :]
        autocorr = autocorr / autocorr[0]
        lag_s = np.arange(len(autocorr)) / fs

        lag_mask = (lag_s >= 0.3) & (lag_s <= 1.0)
        lag_window = lag_s[lag_mask]
        autocorr_window = autocorr[lag_mask]
        ac_peaks, _ = find_peaks(autocorr_window)
        if len(ac_peaks) > 0:
            autocorrelation_peak = float(np.max(autocorr_window[ac_peaks]))
        else:
            autocorrelation_peak = 0.0

        score = 0.7 * spectral_ratio + 0.3 * autocorrelation_peak

        rows.append({
            'axis': axis,
            'dominant_frequency_hz': dominant_frequency_hz,
            'spectral_ratio': spectral_ratio,
            'autocorrelation_peak': autocorrelation_peak,
            'score': score,
        })

    axis_scores = pd.DataFrame(rows).sort_values('score', ascending=False).reset_index(drop=True)
    selected_axis = axis_scores.loc[0, 'axis']
    filtered = filtered_signals[selected_axis]

    peaks, _ = find_peaks(
        filtered,
        distance=max(1, int(fs * 0.25)),
        prominence=max(1e-6, float(np.std(filtered) * 0.10)),
    )
    peak_times = t[peaks]

    if len(peak_times) >= 2:
        step_interval_s = float(np.median(np.diff(peak_times)))
        step_count = int(round((t[-1] - t[0]) / step_interval_s))
        cadence_hz = 1.0 / step_interval_s
    else:
        step_count = int(len(peak_times))
        cadence_hz = float(axis_scores.loc[0, 'dominant_frequency_hz'])

    return {
        'sample_rate_hz': fs,
        'selected_axis': selected_axis,
        'axis_scores': axis_scores,
        'time_s': t,
        'filtered_signal': filtered,
        'peak_indices': peaks,
        'step_count': step_count,
        'cadence_hz': cadence_hz,
    }


def analyze_location(loc_df: pd.DataFrame) -> dict:
    loc_df = loc_df.sort_values('Time (s)').reset_index(drop=True)
    loc_df = loc_df.dropna(subset=['Latitude (°)', 'Longitude (°)', 'Time (s)']).reset_index(drop=True)

    segment_distances = [0.0]
    for i in range(1, len(loc_df)):
        segment_distances.append(
            haversine_distance_m(
                loc_df.loc[i - 1, 'Latitude (°)'],
                loc_df.loc[i - 1, 'Longitude (°)'],
                loc_df.loc[i, 'Latitude (°)'],
                loc_df.loc[i, 'Longitude (°)'],
            )
        )

    loc_df['segment_distance_m'] = segment_distances
    loc_df['cumulative_distance_m'] = loc_df['segment_distance_m'].cumsum()

    elapsed_time_s = float(loc_df['Time (s)'].iloc[-1] - loc_df['Time (s)'].iloc[0])
    distance_m = float(loc_df['segment_distance_m'].sum())
    average_speed_mps = float(distance_m / elapsed_time_s) if elapsed_time_s > 0 else np.nan

    return {
        'location_df': loc_df,
        'elapsed_time_s': elapsed_time_s,
        'distance_m': distance_m,
        'average_speed_mps': average_speed_mps,
    }


def make_speed_plot(loc_df: pd.DataFrame) -> go.Figure:
    speed = loc_df['Velocity (m/s)'].copy()
    if speed.notna().sum() >= 3:
        speed_smooth = speed.interpolate(limit_direction='both').rolling(5, min_periods=1, center=True).mean()
    else:
        speed_smooth = speed

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=loc_df['Time (s)'], y=speed, mode='lines', name='Recorded speed'))
    fig.add_trace(go.Scatter(x=loc_df['Time (s)'], y=speed_smooth, mode='lines', name='Smoothed speed'))
    fig.update_layout(
        title='Speed over time',
        xaxis_title='Time (s)',
        yaxis_title='Speed (m/s)',
        legend_title='Series',
        margin=dict(l=20, r=20, t=50, b=20),
        height=420,
    )
    return fig


def make_route_map(loc_df: pd.DataFrame) -> go.Figure:
    start = loc_df.iloc[0]
    end = loc_df.iloc[-1]

    fig = go.Figure()
    fig.add_trace(
        go.Scattermapbox(
            lat=loc_df['Latitude (°)'],
            lon=loc_df['Longitude (°)'],
            mode='lines',
            name='Route',
        )
    )
    fig.add_trace(
        go.Scattermapbox(
            lat=[start['Latitude (°)'], end['Latitude (°)']],
            lon=[start['Longitude (°)'], end['Longitude (°)']],
            text=['Start', 'End'],
            mode='markers+text',
            textposition='top right',
            name='Markers',
        )
    )

    fig.update_layout(
        title='Route on the map',
        mapbox=dict(
            style='open-street-map',
            center=dict(
                lat=float(loc_df['Latitude (°)'].mean()),
                lon=float(loc_df['Longitude (°)'].mean()),
            ),
            zoom=16.8,
        ),
        margin=dict(l=20, r=20, t=50, b=20),
        height=520,
        showlegend=True,
    )
    return fig


def try_default_file(filename: str) -> Path | None:
    path = Path(filename)
    return path if path.exists() else None


def main() -> None:
    st.title('Walking motion analysis')
    st.markdown(
        'This app selects the acceleration component that best captures periodic walking motion, '
        'estimates steps from the chosen signal, and computes speed and distance from GPS observations.'
    )

    st.sidebar.header('Input files')
    acc_upload = st.sidebar.file_uploader('Linear accelerometer CSV', type='csv')
    loc_upload = st.sidebar.file_uploader('Location CSV', type='csv')

    if acc_upload is not None:
        acc_df = clean_dataframe(pd.read_csv(acc_upload))
    else:
        acc_path = try_default_file(ACC_DEFAULT)
        acc_df = load_csv(acc_path) if acc_path else None

    if loc_upload is not None:
        loc_df = clean_dataframe(pd.read_csv(loc_upload))
    else:
        loc_path = try_default_file(LOC_DEFAULT)
        loc_df = load_csv(loc_path) if loc_path else None

    if acc_df is None or loc_df is None:
        st.info('Upload the accelerometer and location CSV files, or place them next to app.py using the default filenames.')
        return

    acc_result = analyze_acceleration(acc_df)
    loc_result = analyze_location(loc_df)

    step_count = acc_result['step_count']
    average_speed_mps = loc_result['average_speed_mps']
    distance_m = loc_result['distance_m']

    col1, col2, col3 = st.columns(3)
    col1.metric('Step count', f'{step_count:,}')
    col2.metric('Average speed', f'{average_speed_mps:.2f} m/s', f'{average_speed_mps * 3.6:.2f} km/h')
    col3.metric('Distance travelled', f'{distance_m:.2f} m')

    st.subheader('Selected walking axis')
    st.write(
        f"**{acc_result['selected_axis']}** was selected because it shows the strongest periodic walking pattern in the 0.8-3.0 Hz band."
    )
    axis_scores = acc_result['axis_scores'].copy()
    axis_scores['dominant_frequency_hz'] = axis_scores['dominant_frequency_hz'].round(3)
    axis_scores['spectral_ratio'] = axis_scores['spectral_ratio'].round(3)
    axis_scores['autocorrelation_peak'] = axis_scores['autocorrelation_peak'].round(3)
    axis_scores['score'] = axis_scores['score'].round(3)
    st.dataframe(axis_scores, use_container_width=True)

    st.subheader('Speed line plot')
    st.plotly_chart(make_speed_plot(loc_result['location_df']), use_container_width=True)

    st.subheader('Your route on the map')
    st.plotly_chart(make_route_map(loc_result['location_df']), use_container_width=True)

    with st.expander('How steps were estimated'):
        st.write(
            'The selected axis is band-pass filtered to isolate walking motion. '
            'Peaks are detected in the filtered signal, and the median interval between peaks is used '
            'to estimate the total number of steps across the recording.'
        )

    with st.expander('Acceleration preview'):
        preview_fig = go.Figure()
        preview_fig.add_trace(
            go.Scatter(
                x=acc_result['time_s'],
                y=acc_result['filtered_signal'],
                mode='lines',
                name='Filtered acceleration',
            )
        )
        preview_fig.add_trace(
            go.Scatter(
                x=acc_result['time_s'][acc_result['peak_indices']],
                y=acc_result['filtered_signal'][acc_result['peak_indices']],
                mode='markers',
                name='Detected peaks',
            )
        )
        preview_fig.update_layout(
            title=f"Filtered {acc_result['selected_axis']} acceleration",
            xaxis_title='Time (s)',
            yaxis_title='Acceleration (m/s²)',
            margin=dict(l=20, r=20, t=50, b=20),
            height=420,
        )
        st.plotly_chart(preview_fig, use_container_width=True)


if __name__ == '__main__':
    main()
