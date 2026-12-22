import io

import numpy as np

RATE = 22050
SECONDS = 10
SAMPLES = RATE * SECONDS
FFT, HOP, BANDS = 1024, 512, 128
FRAMES = 1 + SAMPLES // HOP


def mel_settings(device):
    import librosa
    import torch

    mel = librosa.filters.mel(sr=RATE, n_fft=FFT, n_mels=BANDS)
    return torch.from_numpy(mel).to(device), torch.hann_window(FFT, device=device)


def read_audio(path):
    import soundfile as sf

    data = io.BytesIO(path.read_bytes())
    try:
        return sf.read(data, dtype="float32")
    except sf.LibsndfileError:
        data.seek(0)

    import av

    try:
        with av.open(data, options={"protocol_whitelist": "pipe"}) as source:
            if not source.streams.audio:
                raise ValueError(f"В файле нет звуковой дорожки: {path.name}")
            converter = av.AudioResampler(format="fltp")
            chunks = []
            for frame in source.decode(audio=0):
                for block in converter.resample(frame):
                    chunks.append(block.to_ndarray().T)
            if not chunks:
                raise ValueError(f"Пустая звуковая дорожка: {path.name}")
            return np.concatenate(chunks), frame.sample_rate
    except av.FFmpegError as error:
        raise ValueError(f"Не удалось прочитать «{path.name}». Проверьте формат и целостность файла.") from error


def audio_features(path, filters, window, expected_seconds=None):
    import soxr
    import torch

    samples, sr = read_audio(path)
    if expected_seconds is not None and abs(len(samples) / sr - expected_seconds) > 1:
        raise ValueError(f"Длительность не совпадает: {path}")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if sr != RATE:
        samples = soxr.resample(samples, sr, RATE)
    starts = list(range(0, len(samples) - SAMPLES + 1, SAMPLES))
    if not starts:
        raise ValueError(f"Нужна запись длиной от 10 секунд: {path}")
    if len(samples) - starts[-1] - SAMPLES >= RATE:
        starts.append(len(samples) - SAMPLES)
    batches = []
    for pos in range(0, len(starts), 24):
        clips = np.stack([samples[i:i + SAMPLES] for i in starts[pos:pos + 24]])
        clips = clips[np.max(np.abs(clips), axis=1) > 1e-5]
        if not len(clips):
            continue
        x = torch.from_numpy(clips).to(window.device)
        spectrum = torch.stft(x, FFT, HOP, window=window, return_complex=True)
        power = filters @ spectrum.abs().square()
        db = 10 * power.clamp_min(1e-10).log10()
        std, mean = torch.std_mean(db, dim=(1, 2), keepdim=True)
        features = (db - mean) / std.clamp_min(1e-5)
        batches.append(features.half().cpu().numpy())
    if not batches:
        raise ValueError(f"Нет звукового сигнала: {path}")
    result = np.concatenate(batches)
    if not np.isfinite(result).all():
        raise ValueError(f"Некорректная спектрограмма: {path}")
    return result
