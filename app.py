import os
import librosa
import soundfile as sf
import numpy as np
import jiwer
import matplotlib.pyplot as plt
import librosa.display

import wave
import contextlib
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
from moviepy.editor import VideoFileClip
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("Initializing Whisper ASR System")
print("=" * 50)

# Load model
print("Loading Whisper model (tiny)...")
processor = AutoProcessor.from_pretrained("openai/whisper-tiny")
model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-tiny")
print("✓ Model loaded successfully")
print("=" * 50)

def extract_audio_from_video(video_path, audio_out="temp_audio.wav"):
    """Extract audio from video file using moviepy"""
    print(f"Extracting audio from: {os.path.basename(video_path)}")
    try:
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(
            audio_out, 
            fps=16000, 
            nbytes=2, 
            codec="pcm_s16le",
            verbose=False,
            logger=None
        )
        clip.close()
        print(f"✓ Audio extracted to: {audio_out}")
        return audio_out
    except Exception as e:
        print(f"✗ Error extracting audio: {e}")
        raise

def normalize_audio(input_file, output_file="norm.wav", target_sr=16000):
    """Normalize audio to mono, 16kHz"""
    print("Normalizing audio...")
    y, sr = librosa.load(input_file, sr=target_sr, mono=True)
    sf.write(output_file, y, target_sr, subtype='PCM_16')
    print(f"✓ Audio normalized: {output_file}")
    return output_file

def plot_audio_features(y, sr, filename_prefix):
    """Generate and save audio analysis plots"""
    print("Generating audio analysis plots...")
    
    # Create output directory if it doesn't exist
    os.makedirs("/app/output/plots", exist_ok=True)
    
    # 1. Waveform - FIXED VERSION
    plt.figure(figsize=(14, 4))
    # Create a new axis explicitly to avoid the prop_cycler issue
    ax = plt.gca()
    # Use the color directly instead of relying on prop_cycler
    color = plt.cm.tab10(0)  # Use the first color from tab10 colormap
    librosa.display.waveshow(y, sr=sr, alpha=0.7, color=color, ax=ax)
    plt.title(f"Waveform - {filename_prefix}", fontsize=14)
    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("Amplitude", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    waveform_path = f"/app/output/plots/{filename_prefix}_waveform.png"
    plt.savefig(waveform_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Spectrogram
    plt.figure(figsize=(14, 6))
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', 
                            cmap='viridis', hop_length=512)
    plt.colorbar(format='%+2.0f dB')
    plt.title(f"Spectrogram - {filename_prefix}", fontsize=14)
    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("Frequency (Hz)", fontsize=12)
    plt.tight_layout()
    spectrogram_path = f"/app/output/plots/{filename_prefix}_spectrogram.png"
    plt.savefig(spectrogram_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. MFCC
    plt.figure(figsize=(14, 6))
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    librosa.display.specshow(mfccs, sr=sr, x_axis='time', 
                            cmap='coolwarm', hop_length=512)
    plt.colorbar()
    plt.title(f"MFCC - {filename_prefix}", fontsize=14)
    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("MFCC Coefficients", fontsize=12)
    plt.tight_layout()
    mfcc_path = f"/app/output/plots/{filename_prefix}_mfcc.png"
    plt.savefig(mfcc_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Plots saved to /app/output/plots/")
    return [waveform_path, spectrogram_path, mfcc_path]

def analyze_audio_quality(y, sr):
    """Calculate basic audio quality metrics"""
    print("Analyzing audio quality...")
    
    metrics = {}
    
    # Duration
    duration = librosa.get_duration(y=y, sr=sr)
    metrics['duration'] = duration
    
    # RMS Energy
    rms = librosa.feature.rms(y=y)[0]
    metrics['avg_rms'] = np.mean(rms)
    metrics['max_rms'] = np.max(rms)
    
    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    metrics['avg_zcr'] = np.mean(zcr)
    
    # Spectral centroid
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    metrics['avg_spectral_centroid'] = np.mean(spectral_centroids)
    
    # Signal-to-Noise Ratio (approximate)
    signal_power = np.mean(y**2)
    noise = y - librosa.effects.preemphasis(y)
    noise_power = np.mean(noise**2)
    metrics['snr_db'] = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
    
    print(f"  Duration: {duration:.2f}s")
    print(f"  Avg RMS: {metrics['avg_rms']:.4f}")
    print(f"  SNR: {metrics['snr_db']:.2f} dB")
    
    return metrics

def asr_pipeline(file_path, reference_text, language="en"):
    """Complete ASR pipeline"""
    print("\n" + "="*50)
    print(f"Starting ASR Pipeline")
    print(f"Input: {os.path.basename(file_path)}")
    print(f"Language: {language}")
    print("="*50)
    
    # Step 1: Extract audio if video
    if file_path.lower().endswith((".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv")):
        print("\n[1/6] Extracting audio from video...")
        audio_path = extract_audio_from_video(file_path)
    else:
        audio_path = file_path
        print(f"\n[1/6] Audio file detected: {os.path.basename(audio_path)}")
    
    # Step 2: Normalize audio
    print("\n[2/6] Normalizing audio...")
    norm_audio = normalize_audio(audio_path)
    
    # Step 3: Load and analyze
    print("\n[3/6] Loading audio for analysis...")
    y, sr = librosa.load(norm_audio, sr=16000)
    
    # Analyze quality
    quality_metrics = analyze_audio_quality(y, sr)
    
    # Step 4: Generate plots
    print("\n[4/6] Generating audio visualizations...")
    filename_prefix = os.path.splitext(os.path.basename(file_path))[0]
    plot_paths = plot_audio_features(y, sr, filename_prefix)
    
    # Step 5: Transcribe
    print("\n[5/6] Transcribing with Whisper...")
    inputs = processor(y, sampling_rate=sr, return_tensors="pt")

    print("  Generating transcription...")
    # Remove attention_mask parameter since it's not needed for Whisper
    predicted_ids = model.generate(
    inputs.input_features,
    # Remove this line: attention_mask=inputs.attention_mask,
    task="transcribe",
    language=language,
    max_length=448,
    num_beams=5,
    temperature=0.0
    )
    
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    print("  ✓ Transcription complete")
    
    # Step 6: Evaluate
    print("\n[6/6] Evaluating transcription...")
    transform = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip()
    ])
    
    ref = transform(reference_text)
    hyp = transform(transcription)
    measures = jiwer.process_words(ref, hyp)
    
    # Additional metrics
    cer = jiwer.cer(ref, hyp)
    
    return {
        'transcription': transcription,
        'measures': measures,
        'cer': cer,
        'quality_metrics': quality_metrics,
        'plot_paths': plot_paths
    }

def save_results(results, input_filename):
    """Save all results to files"""
    print("\n" + "="*50)
    print("Saving Results")
    print("="*50)
    
    # Create results directory
    results_dir = f"/app/output/results_{os.path.splitext(input_filename)[0]}"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save transcription
    transcription_file = f"{results_dir}/transcription.txt"
    with open(transcription_file, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("TRANSCRIPTION RESULTS\n")
        f.write("="*60 + "\n\n")
        f.write("Transcription:\n")
        f.write("-"*40 + "\n")
        f.write(results['transcription'])
        f.write("\n\n")
    
    # Save evaluation metrics
    metrics_file = f"{results_dir}/evaluation_metrics.txt"
    with open(metrics_file, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("EVALUATION METRICS\n")
        f.write("="*60 + "\n\n")
        
        f.write("Word Error Rate (WER):\n")
        f.write(f"  WER: {results['measures'].wer:.2%}\n")
        f.write(f"  Substitutions: {results['measures'].substitutions}\n")
        f.write(f"  Deletions: {results['measures'].deletions}\n")
        f.write(f"  Insertions: {results['measures'].insertions}\n")
        f.write(f"  Correct: {results['measures'].hits}\n\n")
        
        f.write("Character Error Rate (CER):\n")
        f.write(f"  CER: {results['cer']:.2%}\n\n")
        
        f.write("Audio Quality Metrics:\n")
        for key, value in results['quality_metrics'].items():
            if isinstance(value, float):
                f.write(f"  {key}: {value:.4f}\n")
            else:
                f.write(f"  {key}: {value}\n")
    
    # Save summary
    summary_file = f"{results_dir}/summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("ASR PROCESSING SUMMARY\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Input File: {input_filename}\n")
        f.write(f"Transcription Length: {len(results['transcription'])} characters\n")
        f.write(f"Transcription Words: {len(results['transcription'].split())}\n")
        f.write(f"WER: {results['measures'].wer:.2%}\n")
        f.write(f"CER: {results['cer']:.2%}\n")
        f.write(f"Audio Duration: {results['quality_metrics']['duration']:.2f}s\n")
        f.write(f"Audio SNR: {results['quality_metrics']['snr_db']:.2f} dB\n")
    
    print(f"✓ Results saved to: {results_dir}")
    print(f"  - Transcription: {transcription_file}")
    print(f"  - Metrics: {metrics_file}")
    print(f"  - Summary: {summary_file}")
    
    return results_dir

# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    # Get configuration from environment variables
    file_path = os.getenv("INPUT_FILE", "/app/data/input.mp4")
    reference_text = "Put your reference text there"
    language = "en"
    
    print("\n" + "="*50)
    print("CONFIGURATION")
    print("="*50)
    print(f"Input File: {file_path}")
    print(f"Reference Text: {reference_text[:50]}..." if len(reference_text) > 50 else f"Reference Text: {reference_text}")
    print(f"Language: {language}")
    
    # Check if input file exists
    if not os.path.exists(file_path):
        print(f"\n✗ ERROR: Input file not found at {file_path}")
        print("\nPlease:")
        print("1. Mount your file to /app/data/")
        print("2. Set INPUT_FILE environment variable")
        print("3. Or edit the default in app.py")
        print("\nExample: docker run -v $(pwd)/myvideo.mp4:/app/data/input.mp4 ...")
        exit(1)
    
    try:
        # Run ASR pipeline
        results = asr_pipeline(file_path, reference_text, language)
        
        # Save results
        input_filename = os.path.basename(file_path)
        results_dir = save_results(results, input_filename)
        
        # Display summary
        print("\n" + "="*50)
        print("PROCESSING COMPLETE")
        print("="*50)
        print(f"📝 Transcription (first 200 chars):")
        print("-"*40)
        print(results['transcription'][:200] + "..." if len(results['transcription']) > 200 else results['transcription'])
        print("-"*40)
        
        print(f"\n📊 Performance Metrics:")
        print(f"  Word Error Rate (WER): {results['measures'].wer:.2%}")
        print(f"  Character Error Rate (CER): {results['cer']:.2%}")
        print(f"  Substitutions: {results['measures'].substitutions}")
        print(f"  Deletions: {results['measures'].deletions}")
        print(f"  Insertions: {results['measures'].insertions}")
        print(f"  Correct words: {results['measures'].hits}")
        
        print(f"\n🎧 Audio Quality:")
        print(f"  Duration: {results['quality_metrics']['duration']:.2f}s")
        print(f"  SNR: {results['quality_metrics']['snr_db']:.2f} dB")
        
        print(f"\n💾 All results saved to: {results_dir}")
        print("="*50)
        
    except Exception as e:
        print(f"\n✗ ERROR during processing: {e}")
        import traceback
        traceback.print_exc()
        exit(1)