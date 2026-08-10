"""
audio_render.py
----------------
Renders a MIDI file to a listenable WAV using pretty_midi's built-in additive
sine-wave synthesizer. Deliberately avoids requiring FluidSynth + a
SoundFont file, which is the #1 thing that breaks "AI music generator" demo
projects when someone else tries to run them. Trades realism for
zero-setup portability -- good enough to audition melodies and rhythm.
"""
import numpy as np
import pretty_midi
from scipy.io import wavfile


def midi_to_wav(midi_path, wav_path, sample_rate=22050):
    pm = pretty_midi.PrettyMIDI(midi_path)
    audio = pm.synthesize(fs=sample_rate)
    if len(audio) == 0:
        audio = np.zeros(sample_rate)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    audio_int16 = (audio * 32767 * 0.9).astype(np.int16)
    wavfile.write(wav_path, sample_rate, audio_int16)
    return wav_path
