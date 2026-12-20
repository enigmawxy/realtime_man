export interface AudioLipSyncFeatures {
  rms: number; // 0..1 overall loudness
  lowBand: number; // 0..1 vowel opening (F1 ~ 180-680Hz)
  midBand: number; // 0..1 spread/formant (F2 ~ 680-2200Hz)
  highBand: number; // 0..1 sibilant/fricative (2400-6800Hz)
  speaking: boolean;
}

function floatToPcm16Base64(floatData: Float32Array): string {
  const buffer = new ArrayBuffer(floatData.length * 2);
  const view = new DataView(buffer);
  for (let i = 0; i < floatData.length; i++) {
    const s = Math.max(-1, Math.min(1, floatData[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToInt16(base64: string): Int16Array {
  const binary = atob(base64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Int16Array(bytes.buffer);
}

/**
 * Unified Web Audio engine supporting:
 *  - 16kHz PCM microphone capture for Gemini Live API
 *  - 24kHz gapless queued PCM playback (Live API output)
 *  - Unary 24kHz WAV playback (/api/tutor/tts)
 *  - Real-time FFT formant extraction driving OpenXR lip/jaw/tongue blendshapes
 */
export class VoiceAudioEngine {
  private inputCtx: AudioContext | null = null;
  private outputCtx: AudioContext | null = null;
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private micProcessor: ScriptProcessorNode | null = null;
  private analyser: AnalyserNode | null = null;
  private outputGain: GainNode | null = null;
  private freqBins: Uint8Array<ArrayBuffer> | null = null;
  private timeBins: Uint8Array<ArrayBuffer> | null = null;
  private nextStartTime = 0;
  private activeSources = new Set<AudioBufferSourceNode>();
  private micLevel = 0;

  private ensureOutputCtx(): AudioContext {
    if (!this.outputCtx) {
      this.outputCtx = new AudioContext({ sampleRate: 24000 });
      this.outputGain = this.outputCtx.createGain();
      this.outputGain.gain.value = 1.0;

      this.analyser = this.outputCtx.createAnalyser();
      this.analyser.fftSize = 512;
      this.analyser.smoothingTimeConstant = 0.55;

      this.outputGain.connect(this.analyser);
      this.analyser.connect(this.outputCtx.destination);

      this.freqBins = new Uint8Array(new ArrayBuffer(this.analyser.frequencyBinCount));
      this.timeBins = new Uint8Array(new ArrayBuffer(this.analyser.fftSize));
    }
    if (this.outputCtx.state === 'suspended') {
      void this.outputCtx.resume();
    }
    return this.outputCtx;
  }

  public getMicLevel(): number {
    return this.micLevel;
  }

  public async startMicCapture(onPcmChunk: (base64Pcm16k: string) => void): Promise<void> {
    this.stopMicCapture();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    this.micStream = stream;

    const inputCtx = new AudioContext({ sampleRate: 16000 });
    this.inputCtx = inputCtx;
    if (inputCtx.state === 'suspended') {
      await inputCtx.resume();
    }

    const source = inputCtx.createMediaStreamSource(stream);
    const processor = inputCtx.createScriptProcessor(2048, 1, 1);
    this.micSource = source;
    this.micProcessor = processor;

    processor.onaudioprocess = (event) => {
      const channelData = event.inputBuffer.getChannelData(0);
      // Compute simple live mic level for subtle UI waveform
      let sum = 0;
      for (let i = 0; i < channelData.length; i += 4) {
        sum += channelData[i] * channelData[i];
      }
      this.micLevel = Math.min(1, Math.sqrt(sum / (channelData.length / 4)) * 5.2);
      onPcmChunk(floatToPcm16Base64(channelData));
    };

    source.connect(processor);
    processor.connect(inputCtx.destination);
  }

  public stopMicCapture(): void {
    this.micLevel = 0;
    if (this.micProcessor) {
      this.micProcessor.disconnect();
      this.micProcessor.onaudioprocess = null;
      this.micProcessor = null;
    }
    if (this.micSource) {
      this.micSource.disconnect();
      this.micSource = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((track) => track.stop());
      this.micStream = null;
    }
    if (this.inputCtx) {
      void this.inputCtx.close();
      this.inputCtx = null;
    }
  }

  /**
   * Queues a raw 24kHz mono 16-bit LE PCM chunk from Gemini Live API for gapless playback.
   */
  public queuePcm24k(base64: string): void {
    const ctx = this.ensureOutputCtx();
    if (!this.outputGain) return;

    const pcm16 = base64ToInt16(base64);
    if (pcm16.length === 0) return;

    const audioBuffer = ctx.createBuffer(1, pcm16.length, 24000);
    const channel = audioBuffer.getChannelData(0);
    for (let i = 0; i < pcm16.length; i++) {
      channel[i] = pcm16[i] / 32768;
    }

    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(this.outputGain);

    const now = ctx.currentTime;
    const startAt = this.nextStartTime > now + 0.015 ? this.nextStartTime : now + 0.02;
    this.nextStartTime = startAt + audioBuffer.duration;

    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
    };
    source.start(startAt);
  }

  /**
   * Plays a complete unary WAV clip (from /api/tutor/tts) through the same AnalyserNode.
   */
  public async playWavBase64(base64: string, onEnd?: () => void): Promise<void> {
    this.stopPlayback();
    const ctx = this.ensureOutputCtx();
    if (!this.outputGain) return;

    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }

    const decoded = await ctx.decodeAudioData(bytes.buffer.slice(0));
    const source = ctx.createBufferSource();
    source.buffer = decoded;
    source.connect(this.outputGain);

    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
      onEnd?.();
    };
    this.nextStartTime = ctx.currentTime + decoded.duration;
    source.start();
  }

  public stopPlayback(): void {
    this.activeSources.forEach((src) => {
      try {
        src.stop();
      } catch {
        // already stopped
      }
      src.disconnect();
    });
    this.activeSources.clear();
    if (this.outputCtx) {
      this.nextStartTime = this.outputCtx.currentTime;
    }
  }

  public isSpeaking(): boolean {
    return this.activeSources.size > 0;
  }

  /**
   * Reads real-time FFT formant bands from active playback audio to drive realistic lip-sync.
   */
  public sampleLipSyncFeatures(): AudioLipSyncFeatures {
    const speaking = this.activeSources.size > 0;
    if (!speaking || !this.analyser || !this.freqBins || !this.timeBins || !this.outputCtx) {
      return { rms: 0, lowBand: 0, midBand: 0, highBand: 0, speaking: false };
    }

    this.analyser.getByteFrequencyData(this.freqBins);
    this.analyser.getByteTimeDomainData(this.timeBins);

    // Time-domain RMS amplitude
    let sq = 0;
    for (let i = 0; i < this.timeBins.length; i++) {
      const v = (this.timeBins[i] - 128) / 128;
      sq += v * v;
    }
    const rms = Math.min(1, Math.sqrt(sq / this.timeBins.length) * 3.8);

    // Frequency bin width: sampleRate(24000) / fftSize(512) ~= 46.875 Hz/bin
    const binHz = this.outputCtx.sampleRate / this.analyser.fftSize;
    const avgBand = (minHz: number, maxHz: number) => {
      const start = Math.max(1, Math.floor(minHz / binHz));
      const end = Math.min(this.freqBins!.length - 1, Math.ceil(maxHz / binHz));
      if (end <= start) return 0;
      let total = 0;
      for (let i = start; i <= end; i++) {
        total += this.freqBins![i];
      }
      return Math.min(1, total / ((end - start + 1) * 185));
    };

    const lowBand = avgBand(180, 700);
    const midBand = avgBand(700, 2200);
    const highBand = avgBand(2400, 6800);

    return { rms, lowBand, midBand, highBand, speaking: rms > 0.025 || speaking };
  }

  public dispose(): void {
    this.stopMicCapture();
    this.stopPlayback();
    if (this.outputCtx) {
      void this.outputCtx.close();
      this.outputCtx = null;
    }
  }
}
