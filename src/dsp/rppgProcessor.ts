/**
 * rppgProcessor.ts
 * -----------------------------------------------------------------------------
 * Pure TypeScript, dependency-free rPPG signal processing engine.
 *
 * Pipeline (per incoming frame):
 *   1. Circular buffer (300 samples ≈ 10 s @ 30 FPS) of mean skin RGB values.
 *   2. POS (Plane-Orthogonal-to-Skin, Wang et al. 2017) with l = 45 window,
 *      temporal normalisation, orthogonal projection and overlap-add.
 *   3. 4th-order zero-phase Butterworth band-pass (0.75 – 3.0 Hz), with
 *      coefficients derived from the *measured* frame rate.
 *   4. 1024-point radix-2 FFT for HR + spectral SQI.
 *   5. Time-domain systolic peak detection -> IBIs -> HRV RMSSD.
 *   6. Amplitude-envelope FFT (0.15 – 0.4 Hz) -> respiratory rate.
 */

export interface SkinFrame {
  timestamp: number // ms
  r: number // 0..255 mean red of skin ROIs
  g: number // 0..255 mean green of skin ROIs
  b: number // 0..255 mean blue of skin ROIs
}

export interface RppgMetrics {
  bpm: number
  hrvRmssd: number
  respiratoryRate: number
  sqi: number
  peakFreq: number
  frameRate: number
  sampleCount: number
  /** 0..1, how much motion was detected between consecutive skin samples. */
  motionIndex: number
  /** 0..1, derived from mean skin luminance (darkness warning). */
  luminance: number
  /** Peak mean RGB channel value (0..255) for exposure/clipping warnings. */
  maxChannel: number
  /** Whether RMSSD passed physiological IBI and SQI guardrails. */
  hrvReliable: boolean
  /** Number of outlier IBIs dropped before computing RMSSD. */
  droppedIbiCount: number
  peaks: number[] // indices into waveform of detected systolic peaks
  waveform: number[] // filtered BVP, same ordering as `timestamps`
  timestamps: number[] // ms
  spectrumHz: number[] // frequency bins for the displayed spectrum
  spectrumPower: number[] // normalised power (0..1) for each displayed bin
}

const BUFFER_CAPACITY = 300
const POS_WINDOW = 45
const POS_STRIDE = 5 // overlap-add: 5-frame hop => 9x redundancy
const FFT_SIZE = 1024
const BAND_LOW_HZ = 0.75
const BAND_HIGH_HZ = 3.0
const RESP_LOW_HZ = 0.15
const RESP_HIGH_HZ = 0.4
const MIN_PEAK_DISTANCE_S = 0.33

/** Simple circular buffer with fixed capacity. */
class CircularBuffer<T> {
  private data: T[]
  private head = 0 // next write position
  private count = 0
  readonly capacity: number

  constructor(capacity: number) {
    this.capacity = capacity
    this.data = new Array<T>(capacity)
  }

  get length(): number {
    return this.count
  }

  push(item: T): void {
    this.data[this.head] = item
    this.head = (this.head + 1) % this.capacity
    if (this.count < this.capacity) this.count++
  }

  /** Returns elements from oldest to newest. */
  toArray(): T[] {
    const out: T[] = new Array<T>(this.count)
    const start = (this.head - this.count + this.capacity) % this.capacity
    for (let i = 0; i < this.count; i++) {
      out[i] = this.data[(start + i) % this.capacity]
    }
    return out
  }

  at(index: number): T {
    if (index < 0 || index >= this.count) throw new RangeError('CircularBuffer index out of range')
    const start = (this.head - this.count + this.capacity) % this.capacity
    return this.data[(start + index) % this.capacity]
  }

  clear(): void {
    this.data = new Array<T>(this.capacity)
    this.head = 0
    this.count = 0
  }
}

/** Arithmetic mean of a numeric array. */
function mean(values: number[]): number {
  if (values.length === 0) return 0
  let sum = 0
  for (const v of values) sum += v
  return sum / values.length
}

function std(values: number[], avg = mean(values)): number {
  if (values.length < 2) return 0
  let acc = 0
  for (const v of values) acc += (v - avg) * (v - avg)
  return Math.sqrt(acc / (values.length - 1))
}

/**
 * POS algorithm. Temporally normalise each channel inside sliding l-length
 * windows, project onto the plane orthogonal to the skin chrominance vector,
 * and overlap-add the window outputs into a single pulse waveform.
 */
export function computePosSignal(frames: SkinFrame[], windowFrames = POS_WINDOW): number[] {
  const n = frames.length
  const win = Math.max(15, Math.min(90, Math.round(windowFrames)))
  if (n < win) return new Array<number>(n).fill(0)

  const accumulator = new Float64Array(n)
  const weights = new Float64Array(n)

  for (let start = 0; start + win <= n; start += POS_STRIDE) {
    const rs: number[] = []
    const gs: number[] = []
    const bs: number[] = []
    for (let i = start; i < start + win; i++) {
      rs.push(frames[i].r)
      gs.push(frames[i].g)
      bs.push(frames[i].b)
    }

    const mr = mean(rs) || 1e-6
    const mg = mean(gs) || 1e-6
    const mb = mean(bs) || 1e-6

    const s1: number[] = []
    const s2: number[] = []
    for (let i = 0; i < win; i++) {
      const rn = rs[i] / mr - 1
      const gn = gs[i] / mg - 1
      const bn = bs[i] / mb - 1
      s1.push(gn - bn)
      s2.push(gn + bn - 2 * rn)
    }

    // Adaptive weighting: std(S1)/std(S2) (Eq. 5 in Wang et al.).
    const ratio = std(s2) > 1e-9 ? -std(s1) / std(s2) : 0
    // Hann window reduces overlap-add seam artefacts.
    const hann = (i: number) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (win - 1))
    for (let i = 0; i < win; i++) {
      const w = hann(i)
      accumulator[start + i] += (s1[i] + ratio * s2[i]) * w
      weights[start + i] += w
    }
  }

  const result = new Array<number>(n)
  for (let i = 0; i < n; i++) {
    result[i] = weights[i] > 1e-9 ? accumulator[i] / weights[i] : 0
  }
  return result
}

/** A single biquad section (transposed direct form II). */
interface BiquadCoefficients {
  b0: number
  b1: number
  b2: number
  a1: number
  a2: number
}

class Biquad {
  private z1 = 0
  private z2 = 0
  private readonly c: BiquadCoefficients

  constructor(coefficients: BiquadCoefficients) {
    this.c = coefficients
  }

  reset(): void {
    this.z1 = 0
    this.z2 = 0
  }

  process(x: number): number {
    const y = this.c.b0 * x + this.z1
    this.z1 = this.c.b1 * x - this.c.a1 * y + this.z2
    this.z2 = this.c.b2 * x - this.c.a2 * y
    return y
  }
}

/**
 * Design a 4th-order Butterworth band-pass as two cascaded 2nd-order
 * sections, using the bilinear transform with frequency pre-warping.
 */
export function designButterworthBandpass(fs: number, lowHz: number, highHz: number): BiquadCoefficients[] {
  // RBJ Audio EQ Cookbook constant-peak-gain band-pass biquads. Cascading two
  // Butterworth-Q sections yields a 4th-order band-pass with maximally flat
  // passband; the bilinear transform pre-warps the digital cut-off frequencies.
  const safeFs = Math.max(fs, 2 * highHz + 1)
  const omega0 = (2 * Math.PI * Math.sqrt(lowHz * highHz)) / safeFs
  const cos0 = Math.cos(omega0)
  const sin0 = Math.sin(omega0)
  const alpha = sin0 / 2 / Math.sqrt(2) // Q = 1/√2 per Butterworth section

  const sections: BiquadCoefficients[] = [0, 1].map(() => {
    const a0 = 1 + alpha
    return {
      b0: alpha / a0,
      b1: 0,
      b2: -alpha / a0,
      a1: (-2 * cos0) / a0,
      a2: (1 - alpha) / a0,
    }
  })

  // Normalise the overall passband gain at the geometric centre frequency.
  const centreHz = Math.sqrt(lowHz * highHz)
  const omega = (2 * Math.PI * centreHz) / safeFs
  let gain = 1
  for (const c of sections) {
    const cw = Math.cos(omega)
    const cw2 = Math.cos(2 * omega)
    const sw = Math.sin(omega)
    const sw2 = Math.sin(2 * omega)
    const numReal = c.b0 + c.b1 * cw + c.b2 * cw2
    const numImag = -(c.b1 * sw + c.b2 * sw2)
    const denReal = 1 + c.a1 * cw + c.a2 * cw2
    const denImag = -(c.a1 * sw + c.a2 * sw2)
    const denMagSq = denReal * denReal + denImag * denImag
    const mag = Math.sqrt((numReal * numReal + numImag * numImag) / denMagSq) || 1e-9
    gain *= mag
  }
  if (gain > 1e-9) {
    for (const c of sections) {
      c.b0 /= gain
      c.b1 /= gain
      c.b2 /= gain
    }
  }

  return sections
}

/** Zero-phase filtering: forward pass then reversed pass (filtfilt). */
export function zeroPhaseBandpass(input: number[], fs: number, lowHz: number, highHz: number): number[] {
  const n = input.length
  if (n < 4) return [...input]
  const coeffs = designButterworthBandpass(fs, lowHz, highHz)

  const forward = new Biquad(coeffs[0])
  const forward2 = new Biquad(coeffs[1])
  const f = new Float64Array(n)
  for (let i = 0; i < n; i++) f[i] = forward2.process(forward.process(input[i]))

  const backward = new Biquad(coeffs[0])
  const backward2 = new Biquad(coeffs[1])
  const out = new Array<number>(n)
  for (let i = n - 1; i >= 0; i--) out[i] = backward2.process(backward.process(f[i]))
  return out
}

/** In-place iterative Cooley-Tukey radix-2 FFT. */
export function fft(real: Float64Array, imag: Float64Array): void {
  const n = real.length
  if (n === 0 || (n & (n - 1)) !== 0) throw new Error('FFT size must be a power of two')

  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    while (j & bit) {
      j ^= bit
      bit >>= 1
    }
    j ^= bit
    if (i < j) {
      ;[real[i], real[j]] = [real[j], real[i]]
      ;[imag[i], imag[j]] = [imag[j], imag[i]]
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const angle = (-2 * Math.PI) / len
    const wLenRe = Math.cos(angle)
    const wLenIm = Math.sin(angle)
    for (let i = 0; i < n; i += len) {
      let wRe = 1
      let wIm = 0
      for (let j = 0; j < len / 2; j++) {
        const uRe = real[i + j]
        const uIm = imag[i + j]
        const vRe = real[i + j + len / 2] * wRe - imag[i + j + len / 2] * wIm
        const vIm = real[i + j + len / 2] * wIm + imag[i + j + len / 2] * wRe
        real[i + j] = uRe + vRe
        imag[i + j] = uIm + vIm
        real[i + j + len / 2] = uRe - vRe
        imag[i + j + len / 2] = uIm - vIm
        const nextRe = wRe * wLenRe - wIm * wLenIm
        wIm = wRe * wLenIm + wIm * wLenRe
        wRe = nextRe
      }
    }
  }
}

/** Magnitude spectrum (one-sided) of a real signal, zero-padded to `fftSize`. */
export function magnitudeSpectrum(signal: number[], fs: number, fftSize = FFT_SIZE): Float64Array {
  const real = new Float64Array(fftSize)
  const imag = new Float64Array(fftSize)
  const count = Math.min(signal.length, fftSize)
  const signalMean = mean(signal)
  for (let i = 0; i < count; i++) {
    // Hann window limits spectral leakage from the signal endpoints.
    const window = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (count - 1))
    real[i] = (signal[i] - signalMean) * window
  }
  fft(real, imag)

  const bins = new Float64Array(fftSize / 2)
  for (let i = 0; i < bins.length; i++) {
    bins[i] = Math.hypot(real[i], imag[i]) / (fftSize / 2)
  }
  void fs
  return bins
}

/** Parabolic interpolation of a spectral peak for sub-bin frequency accuracy. */
function interpolatePeak(mags: Float64Array, bin: number, fs: number, size: number): number {
  if (bin <= 0 || bin >= mags.length - 1) return (bin * fs) / size
  const a = mags[bin - 1]
  const b = mags[bin]
  const c = mags[bin + 1]
  const denom = a - 2 * b + c
  const delta = Math.abs(denom) < 1e-12 ? 0 : (0.5 * (a - c)) / denom
  return ((bin + Math.max(-1, Math.min(1, delta))) * fs) / size
}

/** Detect local maxima with a minimum inter-peak distance. */
export function detectPeaks(signal: number[], fs: number, minDistanceSeconds: number): number[] {
  const n = signal.length
  if (n < 5) return []
  const avg = mean(signal)
  const sigma = std(signal, avg)
  const threshold = avg + 0.25 * sigma
  const minDistance = Math.max(2, Math.round(minDistanceSeconds * fs))
  const candidates: { idx: number; value: number }[] = []

  for (let i = 2; i < n - 2; i++) {
    const v = signal[i]
    if (
      v > threshold &&
      v >= signal[i - 1] &&
      v > signal[i + 1] &&
      v >= signal[i - 2] &&
      v > signal[i + 2]
    ) {
      candidates.push({ idx: i, value: v })
    }
  }
  candidates.sort((a, b) => b.value - a.value)

  const chosen: number[] = []
  for (const c of candidates) {
    if (chosen.every((idx) => Math.abs(idx - c.idx) >= minDistance)) chosen.push(c.idx)
  }
  return chosen.sort((a, b) => a - b)
}

/** 3-point parabolic interpolation of a systolic peak to sub-frame timestamp (ms). */
function interpolatePeakTime(signal: number[], timestamps: number[], idx: number): number {
  if (idx <= 0 || idx >= signal.length - 1) return timestamps[idx]
  const a = signal[idx - 1]
  const b = signal[idx]
  const c = signal[idx + 1]
  const denom = a - 2 * b + c
  const delta = Math.abs(denom) < 1e-12 ? 0 : Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / denom))
  if (delta >= 0) return timestamps[idx] + delta * (timestamps[idx + 1] - timestamps[idx])
  return timestamps[idx] + delta * (timestamps[idx] - timestamps[idx - 1])
}

export interface RmssdResult {
  rmssd: number
  hrvReliable: boolean
  droppedIbiCount: number
}

/** Root-mean-square of successive differences of physiologically guarded IBIs. */
export function computeRmssd(
  peaks: number[],
  timestamps: number[],
  signal?: number[],
  expectedBpm = 0,
  sqi = 100,
): RmssdResult {
  if (peaks.length < 4) return { rmssd: 0, hrvReliable: false, droppedIbiCount: 0 }

  const peakTimes = peaks.map((idx) =>
    signal ? interpolatePeakTime(signal, timestamps, idx) : timestamps[idx],
  )

  const inRangeIbis: number[] = []
  let droppedIbiCount = 0
  for (let i = 1; i < peakTimes.length; i++) {
    const diff = peakTimes[i] - peakTimes[i - 1]
    if (diff >= 330 && diff <= 2000) inRangeIbis.push(diff)
    else droppedIbiCount++
  }

  if (inRangeIbis.length < 3) {
    return { rmssd: 0, hrvReliable: false, droppedIbiCount }
  }

  const sorted = [...inRangeIbis].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  const medianIbi = sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid]
  const refIbi = expectedBpm > 0 ? 60000 / expectedBpm : medianIbi

  const validIbis: number[] = []
  for (const ibi of inRangeIbis) {
    if (Math.abs(ibi - refIbi) / refIbi <= 0.25) validIbis.push(ibi)
    else droppedIbiCount++
  }

  // Require at least 3 valid consecutive IBI pairs (>= 4 IBIs) and SQI >= 50%.
  if (validIbis.length < 4 || sqi < 50) {
    return { rmssd: 0, hrvReliable: false, droppedIbiCount }
  }

  let acc = 0
  for (let i = 1; i < validIbis.length; i++) acc += (validIbis[i] - validIbis[i - 1]) ** 2
  return {
    rmssd: Math.sqrt(acc / (validIbis.length - 1)),
    hrvReliable: true,
    droppedIbiCount,
  }
}

/** Estimate breathing rate from the 0.15–0.4 Hz amplitude envelope of the pulse. */
export function estimateRespiratoryRate(waveform: number[], fs: number): number {
  if (waveform.length < 60) return 0

  // Hilbert-like amplitude envelope: absolute value, detrended, then smoothed
  // with a ~0.8 s moving average (removes the 1 Hz cardiac carrier).
  const envelope = waveform.map((v) => Math.abs(v))
  const avg = mean(envelope)
  for (let i = 0; i < envelope.length; i++) envelope[i] -= avg

  const smoothWindow = Math.max(5, Math.round(fs * 0.8))
  const smoothed: number[] = []
  let running = 0
  for (let i = 0; i < envelope.length; i++) {
    running += envelope[i]
    if (i >= smoothWindow) running -= envelope[i - smoothWindow]
    smoothed.push(running / Math.min(i + 1, smoothWindow))
  }

  const lowCut = zeroPhaseBandpass(smoothed, fs, RESP_LOW_HZ, RESP_HIGH_HZ)
  const mags = magnitudeSpectrum(lowCut, fs, FFT_SIZE)
  const df = fs / FFT_SIZE
  const lowBin = Math.ceil(RESP_LOW_HZ / df)
  const highBin = Math.floor(RESP_HIGH_HZ / df)
  let bestBin = -1
  let bestMag = 0
  for (let i = lowBin; i <= highBin && i < mags.length; i++) {
    if (mags[i] > bestMag) {
      bestMag = mags[i]
      bestBin = i
    }
  }
  if (bestBin < 1) return 0
  const respHz = interpolatePeak(mags, bestBin, fs, FFT_SIZE)
  return Math.min(30, Math.max(6, respHz * 60))
}

export class RppgProcessor {
  private buffer = new CircularBuffer<SkinFrame>(BUFFER_CAPACITY)
  private lastRgb: { r: number; g: number; b: number } | null = null
  private motionReadings: number[] = []

  /** Feed one camera frame. Timestamp should be `performance.now()` (ms). */
  push(frame: SkinFrame): void {
    if (!Number.isFinite(frame.timestamp)) return
    if (this.lastRgb) {
      const delta =
        Math.abs(frame.r - this.lastRgb.r) +
        Math.abs(frame.g - this.lastRgb.g) +
        Math.abs(frame.b - this.lastRgb.b)
      // 765 = max possible change; typical stable skin jitter is < 3 per channel.
      this.motionReadings.push(Math.min(1, delta / 60))
      if (this.motionReadings.length > 90) this.motionReadings.shift()
    }
    this.lastRgb = { r: frame.r, g: frame.g, b: frame.b }
    this.buffer.push(frame)
  }

  reset(): void {
    this.buffer.clear()
    this.lastRgb = null
    this.motionReadings = []
  }

  get sampleCount(): number {
    return this.buffer.length
  }

  /** Measure the actual acquisition FPS from the buffered timestamps. */
  private measuredFrameRate(frames: SkinFrame[]): number {
    if (frames.length < 2) return 30
    const duration = (frames[frames.length - 1].timestamp - frames[0].timestamp) / 1000
    if (duration <= 0) return 30
    const fps = (frames.length - 1) / duration
    return Math.min(120, Math.max(10, fps))
  }

  /** Compute all live metrics from the current rolling buffer. */
  compute(): RppgMetrics {
    const frames = this.buffer.toArray()
    const n = frames.length
    const fs = this.measuredFrameRate(frames)
    const emptySpectrum = {
      spectrumHz: [] as number[],
      spectrumPower: [] as number[],
    }

    const windowFrames = Math.max(15, Math.min(90, Math.round(fs * 1.5)))
    const maxChannel = frames.length ? Math.max(...frames.map((f) => Math.max(f.r, f.g, f.b))) : 0
    if (n < windowFrames) {
      return {
        bpm: 0,
        hrvRmssd: 0,
        respiratoryRate: 0,
        sqi: 0,
        peakFreq: 0,
        frameRate: fs,
        sampleCount: n,
        motionIndex: mean(this.motionReadings),
        luminance: frames.length ? mean(frames.map((f) => (f.r + f.g + f.b) / 3)) / 255 : 0,
        maxChannel,
        hrvReliable: false,
        droppedIbiCount: 0,
        peaks: [],
        waveform: frames.map(() => 0),
        timestamps: frames.map((f) => f.timestamp),
        ...emptySpectrum,
      }
    }

    const pos = computePosSignal(frames, windowFrames)
    const waveform = zeroPhaseBandpass(pos, fs, BAND_LOW_HZ, BAND_HIGH_HZ)
    const filteredMean = mean(waveform)
    for (let i = 0; i < waveform.length; i++) waveform[i] -= filteredMean

    const timestamps = frames.map((f) => f.timestamp)
    const peaks = detectPeaks(waveform, fs, MIN_PEAK_DISTANCE_S)
    const respiratoryRate = estimateRespiratoryRate(waveform, fs)

    const mags = magnitudeSpectrum(waveform, fs, FFT_SIZE)
    const df = fs / FFT_SIZE
    const lowBin = Math.ceil(BAND_LOW_HZ / df)
    const highBin = Math.min(mags.length - 2, Math.floor(BAND_HIGH_HZ / df))
    let bestBin = -1
    let bestMag = 0
    for (let i = lowBin; i <= highBin; i++) {
      if (mags[i] > bestMag) {
        bestMag = mags[i]
        bestBin = i
      }
    }

    const peakFreq = bestBin > 0 ? interpolatePeak(mags, bestBin, fs, FFT_SIZE) : 0
    const bpm = peakFreq > 0 ? peakFreq * 60 : 0

    // SQI = power around the dominant peak (±0.15 Hz) / total in-band power.
    let peakPower = 0
    let totalPower = 0
    const halfWidthBins = Math.round(0.15 / df)
    for (let i = lowBin; i <= highBin; i++) {
      const power = mags[i] * mags[i]
      totalPower += power
      if (bestBin > 0 && Math.abs(i - bestBin) <= halfWidthBins) peakPower += power
    }
    const sqi =
      totalPower > 1e-12 && Number.isFinite(totalPower)
        ? Math.max(0, Math.min(100, (peakPower / totalPower) * 100))
        : 0

    const { rmssd: hrvRmssd, hrvReliable, droppedIbiCount } = computeRmssd(
      peaks,
      timestamps,
      waveform,
      bpm,
      sqi,
    )

    // Displayed spectrum: 40–180 BPM (0.667–3.0 Hz).
    const spectrumHz: number[] = []
    const spectrumPower: number[] = []
    const displayLow = 40 / 60
    const displayHigh = 180 / 60
    const startBin = Math.max(1, Math.floor(displayLow / df))
    const endBin = Math.min(mags.length - 1, Math.ceil(displayHigh / df))
    let displayMax = 1e-9
    for (let i = startBin; i <= endBin; i++) displayMax = Math.max(displayMax, mags[i])
    for (let i = startBin; i <= endBin; i++) {
      spectrumHz.push((i * fs) / FFT_SIZE)
      spectrumPower.push(mags[i] / displayMax)
    }

    const luminance = mean(frames.map((f) => (f.r + f.g + f.b) / 3)) / 255

    return {
      bpm,
      hrvRmssd,
      respiratoryRate,
      sqi,
      peakFreq,
      frameRate: fs,
      sampleCount: n,
      motionIndex: mean(this.motionReadings),
      luminance,
      maxChannel,
      hrvReliable,
      droppedIbiCount,
      peaks,
      waveform,
      timestamps,
      spectrumHz,
      spectrumPower,
    }
  }
}

/** Default singleton used by the React application. */
export const rppgProcessor = new RppgProcessor()
