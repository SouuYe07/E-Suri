import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { FftSpectrumChart } from './components/FftSpectrumChart'
import { LiveOscilloscope } from './components/LiveOscilloscope'
import { rppgProcessor, type RppgMetrics } from './dsp/rppgProcessor'
import {
  classifyTriage,
  DEFAULT_CHECK_IN,
  sortedQueue,
  type CheckIn,
  type QueuePatient,
  type TriageResult,
} from './triage/psychiatricTriage'
import { FaceRoiExtractor } from './vision/faceRoiExtractor'

const CAPTURE_MS = 20_000
const SETTLE_MS = 2_000

type View = 'scan' | 'clinician'
type Preset = 'baseline' | 'stress'
type Warmth = 'neutral' | 'warm'

const EMPTY_METRICS: RppgMetrics = {
  bpm: 0,
  hrvRmssd: 0,
  respiratoryRate: 0,
  sqi: 0,
  peakFreq: 0,
  frameRate: 30,
  sampleCount: 0,
  motionIndex: 0,
  luminance: 0,
  maxChannel: 0,
  hrvReliable: false,
  droppedIbiCount: 0,
  peaks: [],
  waveform: [],
  timestamps: [],
  spectrumHz: [],
  spectrumPower: [],
}

/** Synthetic but physiologically shaped skin RGB samples for calibration. */
function syntheticFrame(elapsedSeconds: number, preset: Preset) {
  const hr = preset === 'stress' ? 122 : 72
  const bpmVariability = preset === 'stress' ? 2.5 : 5
  const rr = preset === 'stress' ? 24 : 14
  const cardiacPhase = (2 * Math.PI * hr * elapsedSeconds) / 60
  const respiratoryPhase = (2 * Math.PI * rr * elapsedSeconds) / 60
  const hrvPhase = (2 * Math.PI * bpmVariability * elapsedSeconds) / 60
  const jitter = (Math.random() - 0.5) * 0.05

  const pulse =
    Math.sin(cardiacPhase + 0.35 * Math.sin(hrvPhase)) +
    0.28 * Math.sin(2 * cardiacPhase + 0.4) +
    0.08 * Math.sin(3 * cardiacPhase)
  const respiration = 1 + 0.055 * Math.sin(respiratoryPhase)

  const base = 148 * respiration + jitter * 12
  const amplitude = preset === 'stress' ? 13 : 12
  const r = base + amplitude * 1.1 * pulse
  const g = base + amplitude * 0.85 * pulse
  const b = base + amplitude * 0.55 * pulse
  return {
    timestamp: performance.now(),
    // POS operates on each channel's *relative* AC/DC ratio. The synthetic
    // capillary colour uses unequal per-channel modulation depths so the
    // skin-normalised projection retains the cardiac pulsation.
    r: base + (r - base) * 3,
    g: base + (g - base) * 3,
    b: base + (b - base) * 3,
  }
}

function MetricTile({
  label,
  value,
  unit,
  accent,
  light = false,
}: {
  label: string
  value: string
  unit: string
  accent: string
  light?: boolean
}) {
  return (
    <div
      className={`rounded-xl border p-3 ${
        light ? 'border-slate-200/90 bg-slate-50/90' : 'border-white/[0.08] bg-[#0e1117]/70'
      }`}
    >
      <div
        className={`text-[10px] font-medium uppercase tracking-[0.14em] ${
          light ? 'text-slate-500' : 'text-[#667085]'
        }`}
      >
        {label}
      </div>
      <div className="mt-1 flex items-baseline gap-1">
        <span className={`font-mono text-2xl font-semibold tabular-nums ${accent}`}>{value}</span>
        <span className={`text-xs ${light ? 'text-slate-500' : 'text-[#667085]'}`}>{unit}</span>
      </div>
    </div>
  )
}

function ProgressRing({
  progress,
  label,
  totalMs,
  light = false,
}: {
  progress: number
  label: string
  totalMs: number
  light?: boolean
}) {
  const radius = 44
  const circumference = 2 * Math.PI * radius
  const remaining = Math.max(0, Math.ceil((1 - progress) * totalMs / 1000))
  return (
    <div className="relative h-28 w-28 shrink-0">
      <svg viewBox="0 0 100 100" className="h-full w-full -rotate-90">
        <circle
          cx="50"
          cy="50"
          r={radius}
          fill="none"
          stroke={light ? 'rgba(15,23,42,0.12)' : 'rgba(148,163,184,0.14)'}
          strokeWidth="7"
        />
        <circle
          cx="50"
          cy="50"
          r={radius}
          fill="none"
          stroke="#3b6ef6"
          strokeWidth="7"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={circumference * (1 - progress)}
          className="transition-[stroke-dashoffset] duration-200"
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span
          className={`font-mono text-2xl font-bold tabular-nums ${
            light ? 'text-slate-900' : 'text-[#f3f5f8]'
          }`}
        >
          {remaining}
        </span>
        <span
          className={`text-[9px] uppercase tracking-wider ${
            light ? 'text-slate-500' : 'text-[#667085]'
          }`}
        >
          {label}
        </span>
      </div>
    </div>
  )
}

export default function App() {
  const [view, setView] = useState<View>('scan')
  const [metrics, setMetrics] = useState<RppgMetrics>(EMPTY_METRICS)
  const [triage, setTriage] = useState<TriageResult | null>(null)
  const [checkIn, setCheckIn] = useState<CheckIn>(DEFAULT_CHECK_IN)
  const [capturing, setCapturing] = useState(false)
  const [captureProgress, setCaptureProgress] = useState(0)
  const [simulation, setSimulation] = useState(false)
  const [preset, setPreset] = useState<Preset>('stress')
  const [faceDetected, setFaceDetected] = useState(false)
  const [visionReady, setVisionReady] = useState(false)
  const [visionFps, setVisionFps] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [summaryReady, setSummaryReady] = useState(false)
  const [fillLight, setFillLight] = useState(false)
  const [fillBrightness, setFillBrightness] = useState(75)
  const [fillWarmth, setFillWarmth] = useState<Warmth>('neutral')
  const [settling, setSettling] = useState(false)
  const [settleProgress, setSettleProgress] = useState(0)

  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const extractorRef = useRef<FaceRoiExtractor | null>(null)
  const simTimerRef = useRef<number | null>(null)
  const metricsTimerRef = useRef<number | null>(null)
  const progressTimerRef = useRef<number | null>(null)
  const finalizeTimerRef = useRef<number | null>(null)
  const settleTimerRef = useRef<number | null>(null)
  const settleStartTimerRef = useRef<number | null>(null)
  const captureStartRef = useRef(0)
  const simStartRef = useRef(0)
  const finalizedRef = useRef(false)

  const isLive = capturing && metrics.sampleCount > 0
  const isBusy = capturing || settling
  const displayMetrics = metrics

  /** Stop all timers without touching the camera preview. */
  const stopTimers = useCallback(() => {
    if (simTimerRef.current !== null) window.clearInterval(simTimerRef.current)
    if (metricsTimerRef.current !== null) window.clearInterval(metricsTimerRef.current)
    if (progressTimerRef.current !== null) window.clearInterval(progressTimerRef.current)
    if (finalizeTimerRef.current !== null) window.clearTimeout(finalizeTimerRef.current)
    if (settleTimerRef.current !== null) window.clearInterval(settleTimerRef.current)
    if (settleStartTimerRef.current !== null) window.clearTimeout(settleStartTimerRef.current)
    simTimerRef.current = null
    metricsTimerRef.current = null
    progressTimerRef.current = null
    finalizeTimerRef.current = null
    settleTimerRef.current = null
    settleStartTimerRef.current = null
  }, [])

  /** Close timers and (optionally) the camera itself. */
  const stopAcquisition = useCallback(
    (releaseCamera = true) => {
      stopTimers()
      finalizedRef.current = true
      if (releaseCamera) extractorRef.current?.stop()
      else extractorRef.current?.setSamplingEnabled(false)
      setCapturing(false)
      setSettling(false)
      setSettleProgress(0)
    },
    [stopTimers],
  )

  useEffect(() => {
    return () => {
      stopAcquisition()
      extractorRef.current?.dispose()
    }
  }, [stopAcquisition])

  /** Refresh derived metrics on a modest 8 Hz cadence (canvas renders at 60 FPS). */
  const startMetricsPolling = useCallback(() => {
    if (metricsTimerRef.current !== null) window.clearInterval(metricsTimerRef.current)
    metricsTimerRef.current = window.setInterval(() => {
      setMetrics(rppgProcessor.compute())
    }, 125)
  }, [])

  const finalizeCapture = useCallback(() => {
    if (finalizedRef.current) return
    finalizedRef.current = true
    stopTimers()
    // Stop camera/simulation acquisition completely after capture. Keeping the
    // MediaPipe RAF + canvas sampling loop alive was causing post-capture hangs
    // on some machines.
    extractorRef.current?.stop()
    if (simTimerRef.current !== null) window.clearInterval(simTimerRef.current)
    simTimerRef.current = null

    const finalMetrics = rppgProcessor.compute()
    setMetrics(finalMetrics)
    setCaptureProgress(1)

    if (finalMetrics.sampleCount < 45) {
      setError('Not enough clean frames were captured. Check lighting / face position and try again.')
      setCapturing(false)
      setSettling(false)
      return
    }

    const result = classifyTriage(
      {
        hr: finalMetrics.bpm,
        hrvRmssd: finalMetrics.hrvRmssd,
        respiratoryRate: finalMetrics.respiratoryRate,
        sqi: finalMetrics.sqi,
      },
      checkIn,
    )
    setTriage(result)
    setCapturing(false)
    setSettling(false)
    setNotice('Scan complete · review the pre-consult summary when ready')
    setSummaryReady(true)
  }, [checkIn, stopTimers])

  const finalizeRef = useRef(finalizeCapture)
  finalizeRef.current = finalizeCapture

  useEffect(() => {
    if (!capturing) return
    finalizedRef.current = false

    // Tick at 10 Hz instead of once per animation frame. Updating React state
    // 60 times a second was the main cause of the post-capture UI stall.
    const tick = () => {
      const progress = Math.min(1, (performance.now() - captureStartRef.current) / CAPTURE_MS)
      setCaptureProgress(progress)
    }
    tick()
    progressTimerRef.current = window.setInterval(tick, 100)
    finalizeTimerRef.current = window.setTimeout(() => finalizeRef.current(), CAPTURE_MS)

    return () => {
      if (progressTimerRef.current !== null) window.clearInterval(progressTimerRef.current)
      if (finalizeTimerRef.current !== null) window.clearTimeout(finalizeTimerRef.current)
      progressTimerRef.current = null
      finalizeTimerRef.current = null
    }
  }, [capturing])

  const startTimedCapture = useCallback(() => {
    rppgProcessor.reset()
    setMetrics(EMPTY_METRICS)
    setCaptureProgress(0)
    captureStartRef.current = performance.now()
    simStartRef.current = captureStartRef.current
    setCapturing(true)
    startMetricsPolling()
    if (simulation) {
      simTimerRef.current = window.setInterval(() => {
        const elapsed = (performance.now() - simStartRef.current) / 1000
        rppgProcessor.push(syntheticFrame(elapsed, preset))
      }, 33)
    } else {
      extractorRef.current?.setSamplingEnabled(true)
    }
  }, [preset, simulation, startMetricsPolling])

  const beginCapture = async () => {
    stopTimers()
    finalizedRef.current = false
    setError(null)
    setNotice(null)
    setTriage(null)
    setSummaryReady(false)
    setCaptureProgress(0)
    setSettling(false)
    setSettleProgress(0)
    rppgProcessor.reset()
    setMetrics(EMPTY_METRICS)

    if (!simulation) {
      if (!videoRef.current || !canvasRef.current) return
      if (!extractorRef.current) {
        extractorRef.current = new FaceRoiExtractor(videoRef.current, canvasRef.current, {
          onFrame: (frame) => rppgProcessor.push(frame),
          onFaceStatus: setFaceDetected,
          onError: (message) => setError(message),
        })
      }
      try {
        setNotice('Loading MediaPipe face model…')
        await extractorRef.current.initialize()
        setVisionReady(true)
        setNotice(null)
        await extractorRef.current.start()
        extractorRef.current.setSamplingEnabled(false)
        setVisionFps(extractorRef.current.state.fps)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
        return
      }
    }

    // When fill light is enabled, let webcam auto-exposure settle before
    // filling the POS buffer and starting the 20-second capture window.
    if (fillLight && !simulation) {
      setSettling(true)
      setNotice('Adjusting camera exposure…')
      const settleStarted = performance.now()
      settleTimerRef.current = window.setInterval(() => {
        setSettleProgress(Math.min(1, (performance.now() - settleStarted) / SETTLE_MS))
      }, 100)
      settleStartTimerRef.current = window.setTimeout(() => {
        if (settleTimerRef.current !== null) window.clearInterval(settleTimerRef.current)
        settleTimerRef.current = null
        setSettling(false)
        setSettleProgress(1)
        setNotice(null)
        startTimedCapture()
      }, SETTLE_MS)
      return
    }

    startTimedCapture()
  }

  const handleToggleSimulation = (next: boolean) => {
    stopAcquisition()
    setSimulation(next)
    setCaptureProgress(0)
    setFaceDetected(false)
  }

  useEffect(() => {
    if (!isBusy) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') stopAcquisition()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [isBusy, stopAcquisition])

  // Safety: turn fill light off when scan is no longer active or user leaves scan view.
  useEffect(() => {
    if (!isBusy) setFillLight(false)
  }, [isBusy])

  useEffect(() => {
    if (view !== 'scan') setFillLight(false)
  }, [view])

  const confidenceBand =
    displayMetrics.sqi >= 70 ? 'good' : displayMetrics.sqi >= 40 ? 'fair' : 'poor'
  const tooDark = displayMetrics.luminance > 0 && displayMetrics.luminance < 0.22
  const tooMuchMotion = displayMetrics.motionIndex > 0.18
  const channelClipping = isLive && displayMetrics.maxChannel > 245
  const fillColor = fillWarmth === 'warm' ? '#FFF4E4' : '#FFFFFF'
  const showFillLight = fillLight && isBusy
  const isLight = fillLight

  const currentQueuePatient = useMemo<QueuePatient>(() => {
    const result = triage
    return {
      id: 'EK-2045',
      name: 'Current intake',
      initials: 'CU',
      reason: checkIn.primaryReason,
      waitMinutes: 0,
      tier: result?.tier ?? 'routine',
      score: result?.priorityScore ?? 0,
      source: simulation ? 'manual' : 'rPPG scan',
    }
  }, [triage, checkIn.primaryReason, simulation])

  const queue = useMemo(() => sortedQueue(currentQueuePatient), [currentQueuePatient])

  return (
    <div className={`min-h-screen transition-colors ${isLight ? 'bg-[#f5f7fb]/90 text-slate-900' : 'bg-[#0b0d12] text-[#f3f5f8]'}`}>
      {showFillLight && (
        <div
          className="pointer-events-none fixed inset-0 z-30"
          style={{ backgroundColor: fillColor, opacity: fillBrightness / 100 }}
          aria-hidden="true"
        />
      )}
      <header
        className={`relative z-40 border-b backdrop-blur-md transition-colors ${
          isLight ? 'border-slate-200/90 bg-white/95 shadow-sm' : 'border-white/[0.08] bg-[#0e1117]/90'
        }`}
      >
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#3b6ef6] text-xl font-bold text-white shadow-lg shadow-[#3b6ef6]/20">
              +
            </div>
            <div>
              <h1 className={`text-lg font-semibold tracking-tight ${isLight ? 'text-slate-900' : 'text-[#f3f5f8]'}`}>E-Konsulta Vitals</h1>
              <p className={`text-xs ${isLight ? 'text-slate-600' : 'text-[#9aa3b2]'}`}>
                Contactless rPPG pre-consultation &amp; telepsychiatry triage
              </p>
            </div>
          </div>

          <nav
            className={`flex items-center gap-1 rounded-xl border p-1 ${
              isLight ? 'border-slate-200/90 bg-slate-100/90' : 'border-white/[0.08] bg-[#131720]'
            }`}
          >
            <button
              onClick={() => setView('scan')}
              className={`rounded-lg px-4 py-2 text-sm font-medium transition ${
                view === 'scan'
                  ? 'bg-[#3b6ef6] text-white'
                  : isLight
                    ? 'text-slate-600 hover:text-slate-900'
                    : 'text-[#9aa3b2] hover:text-[#f3f5f8]'
              }`}
            >
              01 · Patient Scan
            </button>
            <button
              onClick={() => setView('clinician')}
              className={`rounded-lg px-4 py-2 text-sm font-medium transition ${
                view === 'clinician'
                  ? 'bg-[#3b6ef6] text-white'
                  : isLight
                    ? 'text-slate-600 hover:text-slate-900'
                    : 'text-[#9aa3b2] hover:text-[#f3f5f8]'
              }`}
            >
              02 · Clinician Triage
            </button>
          </nav>

          <div className={`flex items-center gap-2 text-xs ${isLight ? 'text-slate-600' : 'text-[#9aa3b2]'}`}>
            <span
              className={`h-2 w-2 rounded-full ${
                isBusy ? 'live-dot bg-[#10b981]' : isLight ? 'bg-slate-400' : 'bg-[#667085]'
              }`}
            />
            {settling ? 'ADJUSTING EXPOSURE' : capturing ? 'CAPTURING' : visionReady ? 'MODEL READY' : 'STANDBY'}
          </div>
        </div>
      </header>

      <main className="relative z-40 mx-auto max-w-7xl px-5 py-6">
        {error && (
          <div className="mb-5 flex items-start justify-between gap-4 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="text-rose-300 hover:text-white">
              ✕
            </button>
          </div>
        )}
        {notice && (
          <div className="mb-5 rounded-xl border border-teal-500/25 bg-teal-500/10 px-4 py-3 text-sm text-teal-200">
            {notice}
          </div>
        )}
        {summaryReady && view === 'scan' && (
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-400/30 bg-emerald-500/10 px-4 py-3">
            <div>
              <p className="text-sm font-semibold text-emerald-200">20-second capture complete</p>
              <p className="text-xs text-emerald-200/70">
                Vitals and triage summary are ready for the clinician dashboard.
              </p>
            </div>
            <button
              onClick={() => {
                setSummaryReady(false)
                setView('clinician')
              }}
              className="rounded-lg bg-emerald-400 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-300"
            >
              Review triage summary →
            </button>
          </div>
        )}

        {view === 'scan' ? (
          <div className="space-y-5">
            <div className="grid gap-5 lg:grid-cols-[minmax(0,1.25fr)_minmax(320px,0.9fr)]">
              {/* Webcam + controls */}
              <section
                className={`overflow-hidden rounded-2xl border backdrop-blur-md transition-colors ${
                  isLight
                    ? 'border-slate-200/90 bg-white/95 shadow-sm'
                    : 'border-white/[0.08] bg-[#0e1117]/90 shadow-2xl shadow-black/40'
                }`}
              >
                <div
                  className={`flex items-center justify-between border-b px-5 py-3 ${
                    isLight ? 'border-slate-200/90' : 'border-white/[0.08]'
                  }`}
                >
                  <div>
                    <h2 className={`text-sm font-semibold ${isLight ? 'text-slate-900' : 'text-[#f3f5f8]'}`}>
                      Patient Waiting-Room Scan
                    </h2>
                    <p className={`text-xs ${isLight ? 'text-slate-600' : 'text-[#9aa3b2]'}`}>
                      20-second contactless capture · sit still, face the camera
                    </p>
                  </div>
                  <span
                    className={`rounded-full px-3 py-1 text-[10px] font-semibold uppercase tracking-wider ${
                      faceDetected
                        ? isLight
                          ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200'
                          : 'bg-[#10b981]/15 text-[#10b981]'
                        : isLight
                          ? 'bg-amber-50 text-amber-700 ring-1 ring-amber-200'
                          : 'bg-[#f59e0b]/15 text-[#f59e0b]'
                    }`}
                  >
                    {simulation ? 'SIM MODE' : faceDetected ? 'SIGNAL LOCK' : 'NO SIGNAL'}
                  </span>
                </div>

                <div className="relative aspect-[4/3] w-full bg-slate-950">
                  <video ref={videoRef} className="pointer-events-none absolute h-px w-px opacity-0" muted playsInline />
                  <canvas ref={canvasRef} width={640} height={480} className="h-full w-full object-cover" />
                  {!simulation && !capturing && (
                    <div className="absolute inset-0 flex items-center justify-center bg-slate-950/45 backdrop-blur-[1px]">
                      <div className="rounded-xl border border-white/10 bg-slate-950/70 px-5 py-4 text-center">
                        <p className="text-sm font-medium text-white">Ready for capture</p>
                        <p className="mt-1 text-xs text-slate-400">
                          Grant camera access, keep your face centred and well lit.
                        </p>
                      </div>
                    </div>
                  )}
                  {simulation && (
                    <div className="absolute bottom-3 left-3 rounded-lg bg-slate-950/75 px-3 py-2 text-[11px] text-teal-200">
                      Synthetic {preset === 'stress' ? 'stress-response' : 'resting-baseline'} signal · no camera required
                    </div>
                  )}
                </div>

                <div className="space-y-3 border-t border-white/8 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <label
                      className={`flex cursor-pointer items-center gap-2 text-sm ${
                        isLight ? 'text-slate-700' : 'text-slate-300'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={simulation}
                        onChange={(e) => handleToggleSimulation(e.target.checked)}
                        className="h-4 w-4 accent-[#3b6ef6]"
                      />
                      Simulate / Calibration Mode
                    </label>
                    <label
                      className={`flex cursor-pointer items-center gap-2 text-sm ${
                        isLight ? 'text-slate-700' : 'text-slate-300'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={fillLight}
                        onChange={(e) => setFillLight(e.target.checked)}
                        className="h-4 w-4 accent-[#3b6ef6]"
                        disabled={simulation}
                      />
                      Screen Fill Light
                    </label>
                  </div>
                  {simulation && (
                    <div className="flex gap-2">
                      {(['baseline', 'stress'] as Preset[]).map((p) => (
                        <button
                          key={p}
                          onClick={() => setPreset(p)}
                          className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                            preset === p
                              ? 'bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/40'
                              : 'bg-white/5 text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {p === 'baseline' ? 'Resting baseline' : 'Acute stress test'}
                        </button>
                      ))}
                    </div>
                  )}
                  {!simulation && (
                    <div
                      className={`grid gap-3 rounded-xl border p-3 sm:grid-cols-[1fr_auto] ${
                        isLight
                          ? 'border-slate-200/90 bg-slate-50 text-slate-800'
                          : 'border-white/10 bg-slate-950/50'
                      }`}
                    >
                      <label className="block">
                        <div
                          className={`mb-1 flex items-center justify-between text-[11px] uppercase tracking-wider ${
                            isLight ? 'text-slate-600' : 'text-slate-400'
                          }`}
                        >
                          <span>Fill brightness</span>
                          <span className={`font-mono ${isLight ? 'text-slate-900' : 'text-slate-300'}`}>
                            {fillBrightness}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={40}
                          max={90}
                          value={fillBrightness}
                          onChange={(e) => setFillBrightness(Number(e.target.value))}
                          className="w-full accent-[#3b6ef6]"
                          disabled={!fillLight}
                        />
                      </label>
                      <div>
                        <div
                          className={`mb-1 text-[11px] uppercase tracking-wider ${
                            isLight ? 'text-slate-600' : 'text-slate-400'
                          }`}
                        >
                          Warmth
                        </div>
                        <div className="flex gap-2">
                          {([
                            { id: 'neutral', label: 'Neutral White' },
                            { id: 'warm', label: 'Soft Warm' },
                          ] as const).map((w) => (
                            <button
                              key={w.id}
                              onClick={() => setFillWarmth(w.id)}
                              disabled={!fillLight}
                              className={`rounded-lg border px-3 py-2 text-xs font-medium transition disabled:opacity-40 ${
                                fillWarmth === w.id
                                  ? isLight
                                    ? 'border-[#3b6ef6] bg-[#3b6ef6] text-white'
                                    : 'border-teal-400/40 bg-teal-500/20 text-teal-200'
                                  : isLight
                                    ? 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100'
                                    : 'border-transparent bg-white/5 text-slate-400 hover:text-slate-200'
                              }`}
                            >
                              {w.label}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}

                  {simulation && (
                    <p className="rounded-lg border border-cyan-500/20 bg-cyan-500/5 px-3 py-2 text-xs leading-relaxed text-cyan-200/80">
                      <strong className="font-semibold text-cyan-200">Fingertip flash guidance:</strong> for poor
                      stage lighting, gently cup a fingertip over the front camera so its pulsing capillary
                      signal fills the ROI — or use the synthetic stress-test preset above.
                    </p>
                  )}
                  {!simulation && (
                    <p
                      className={`rounded-lg border px-3 py-2 text-xs leading-relaxed ${
                        isLight
                          ? 'border-slate-200 bg-slate-50 text-slate-600'
                          : 'border-slate-500/20 bg-slate-500/5 text-slate-300/80'
                      }`}
                    >
                      <strong className={`font-semibold ${isLight ? 'text-slate-900' : 'text-slate-200'}`}>
                        Screen Fill Light:
                      </strong>{' '}
                      uses your display as soft front illumination. A 2-second exposure-settle delay runs before capture;
                      lower brightness if you see an overexposure warning.
                    </p>
                  )}

                  <div className="flex flex-wrap items-center gap-3">
                    <button
                      onClick={beginCapture}
                      disabled={isBusy}
                      className="rounded-lg bg-[#3b6ef6] px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-[#3b6ef6]/90 disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {settling ? 'Adjusting exposure…' : capturing ? 'Capturing…' : simulation ? 'Run synthetic capture' : 'Start 20s scan'}
                    </button>
                    <button
                      onClick={() => {
                        stopAcquisition()
                        rppgProcessor.reset()
                        setMetrics(EMPTY_METRICS)
                        setCaptureProgress(0)
                        setTriage(null)
                        setSummaryReady(false)
                        setNotice(null)
                        setError(null)
                      }}
                      className={`rounded-lg border px-4 py-2.5 text-sm transition ${
                        isLight
                          ? 'border-slate-300 bg-slate-100 text-slate-800 hover:bg-slate-200'
                          : 'border-white/[0.08] bg-[#131720] text-[#9aa3b2] hover:text-[#f3f5f8]'
                      }`}
                    >
                      {isBusy ? 'Stop / Cancel (Esc)' : 'Reset'}
                    </button>
                  </div>
                </div>
              </section>

              {/* Live vitals, quality and check-in */}
              <div className="space-y-5">
                <section
                  className={`rounded-2xl border p-5 backdrop-blur-md transition-colors ${
                    isLight
                      ? 'border-slate-200/90 bg-white/95 shadow-sm'
                      : 'border-white/[0.08] bg-[#0e1117]/90 shadow-xl shadow-black/30'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <div>
                      <h2 className={`text-sm font-semibold ${isLight ? 'text-slate-900' : 'text-[#f3f5f8]'}`}>
                        Live Signal Capture
                      </h2>
                      <p className={`text-xs ${isLight ? 'text-slate-600' : 'text-[#9aa3b2]'}`}>
                        {settling ? 'Adjusting camera exposure…' : 'Rolling 10-second skin-intensity window'}
                      </p>
                    </div>
                    <ProgressRing
                      progress={settling ? settleProgress : captureProgress}
                      label={settling ? 'settle' : 'seconds'}
                      totalMs={settling ? SETTLE_MS : CAPTURE_MS}
                      light={isLight}
                    />
                  </div>

                  <div className="mt-4 grid grid-cols-2 gap-3">
                    <MetricTile
                      label="Heart Rate"
                      value={displayMetrics.bpm > 0 ? String(Math.round(displayMetrics.bpm)) : '—'}
                      unit="BPM"
                      accent="text-[#3b6ef6]"
                      light={isLight}
                    />
                    <MetricTile
                      label="HRV RMSSD"
                      value={displayMetrics.hrvRmssd > 0 ? String(Math.round(displayMetrics.hrvRmssd)) : '—'}
                      unit="ms"
                      accent="text-[#8b5cf6]"
                      light={isLight}
                    />
                    <MetricTile
                      label="Respiratory"
                      value={displayMetrics.respiratoryRate > 0 ? String(Math.round(displayMetrics.respiratoryRate)) : '—'}
                      unit="rpm"
                      accent={isLight ? 'text-slate-900' : 'text-[#f3f5f8]'}
                      light={isLight}
                    />
                    <MetricTile
                      label="Signal Quality"
                      value={displayMetrics.sqi > 0 ? String(Math.round(displayMetrics.sqi)) : '—'}
                      unit="%"
                      accent={
                        confidenceBand === 'good'
                          ? isLight
                            ? 'text-emerald-600'
                            : 'text-[#10b981]'
                          : confidenceBand === 'fair'
                            ? isLight
                              ? 'text-amber-600'
                              : 'text-[#f59e0b]'
                            : 'text-rose-500'
                      }
                      light={isLight}
                    />
                  </div>

                  <div className="mt-4">
                    <div
                      className={`mb-1 flex items-center justify-between text-[11px] ${
                        isLight ? 'text-slate-600' : 'text-[#9aa3b2]'
                      }`}
                    >
                      <span>SQI · spectral concentration</span>
                      <span className="uppercase tracking-wide">{confidenceBand}</span>
                    </div>
                    <div
                      className={`h-2 overflow-hidden rounded-full ${
                        isLight ? 'bg-slate-200' : 'bg-white/[0.08]'
                      }`}
                    >
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          confidenceBand === 'good'
                            ? 'bg-[#10b981]'
                            : confidenceBand === 'fair'
                              ? 'bg-[#f59e0b]'
                              : 'bg-rose-400'
                        }`}
                        style={{ width: `${Math.max(0, Math.min(100, displayMetrics.sqi))}%` }}
                      />
                    </div>
                    {(tooDark || tooMuchMotion || channelClipping || (!simulation && !faceDetected && isBusy)) && (
                      <div className="mt-2 space-y-1">
                        <p className="text-[11px] text-amber-300">
                          {tooDark
                            ? 'Low light detected — move toward diffuse lighting or enable Screen Fill Light.'
                            : tooMuchMotion
                              ? 'Hold Still — movement detected.'
                              : channelClipping
                                ? 'Overexposed — lower fill brightness.'
                                : 'No Signal Lock — centre your face in the frame.'}
                        </p>
                        {tooDark && !fillLight && !simulation && (
                          <button
                            onClick={() => setFillLight(true)}
                            className="rounded-md border border-amber-300/30 bg-amber-400/10 px-2 py-1 text-[10px] font-medium text-amber-200 hover:bg-amber-400/20"
                          >
                            Enable Screen Fill Light
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                </section>

                <section
                  className={`rounded-2xl border p-5 transition-colors ${
                    isLight
                      ? 'border-slate-200/90 bg-white/95 shadow-sm'
                      : 'border-white/[0.08] bg-[#131720]'
                  }`}
                >
                  <h2 className={`text-sm font-semibold ${isLight ? 'text-slate-900' : 'text-[#f3f5f8]'}`}>
                    Optional Pre-Consult Check-In
                  </h2>
                  <p className={`mt-1 text-xs ${isLight ? 'text-slate-600' : 'text-[#9aa3b2]'}`}>
                    Subjective context is combined with objective autonomic measures at triage.
                  </p>
                  <div className="mt-4 space-y-3">
                    <div>
                      <label
                        className={`mb-1 block text-[11px] uppercase tracking-wider ${
                          isLight ? 'text-slate-600' : 'text-slate-400'
                        }`}
                      >
                        Primary reason
                      </label>
                      <select
                        value={checkIn.primaryReason}
                        onChange={(e) => setCheckIn({ ...checkIn, primaryReason: e.target.value })}
                        className={`w-full rounded-lg border px-3 py-2 text-sm outline-none focus:border-[#3b6ef6] ${
                          isLight
                            ? 'border-slate-300 bg-white text-slate-900'
                            : 'border-white/10 bg-slate-950/60 text-slate-200'
                        }`}
                      >
                        {[
                          'Anxiety / stress',
                          'Low mood',
                          'Sleep concerns',
                          'Medication review',
                          'Panic symptoms',
                          'General consultation',
                        ].map((r) => (
                          <option key={r}>{r}</option>
                        ))}
                      </select>
                    </div>
                    <div className="flex items-center justify-between gap-4">
                      <label
                        className={`text-[11px] uppercase tracking-wider ${
                          isLight ? 'text-slate-600' : 'text-slate-400'
                        }`}
                      >
                        Subjective distress
                      </label>
                      <div className="flex items-center gap-2">
                        <input
                          type="range"
                          min={1}
                          max={5}
                          value={checkIn.distress}
                          onChange={(e) => setCheckIn({ ...checkIn, distress: Number(e.target.value) })}
                          className="w-32 accent-[#3b6ef6]"
                        />
                        <span className={`w-6 font-mono text-sm ${isLight ? 'text-[#3b6ef6]' : 'text-teal-300'}`}>
                          {checkIn.distress}
                        </span>
                      </div>
                    </div>
                    <div>
                      <label
                        className={`mb-1 block text-[11px] uppercase tracking-wider ${
                          isLight ? 'text-slate-600' : 'text-slate-400'
                        }`}
                      >
                        Sleep quality
                      </label>
                      <div className="flex gap-2">
                        {(['poor', 'fair', 'good'] as const).map((sq) => (
                          <button
                            key={sq}
                            onClick={() => setCheckIn({ ...checkIn, sleepQuality: sq })}
                            className={`flex-1 rounded-lg border px-3 py-2 text-xs font-medium capitalize transition ${
                              checkIn.sleepQuality === sq
                                ? isLight
                                  ? 'border-emerald-600 bg-emerald-600 text-white'
                                  : 'border-teal-400/40 bg-teal-500/20 text-teal-200'
                                : isLight
                                  ? 'border-slate-200 bg-slate-100 text-slate-700 hover:bg-slate-200'
                                  : 'border-transparent bg-white/5 text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            {sq}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </section>
              </div>
            </div>

            {/* Collapsed-by-default diagnostics & live signal charts */}
            <details
              className={`rounded-2xl border p-4 backdrop-blur-md transition-colors ${
                isLight
                  ? 'border-slate-200/90 bg-white/95 shadow-sm'
                  : 'border-white/[0.08] bg-[#0e1117]/90 shadow-xl shadow-black/30'
              }`}
            >
              <summary
                className={`cursor-pointer select-none text-sm font-semibold ${
                  isLight ? 'text-slate-900 hover:text-slate-700' : 'text-[#f3f5f8] hover:text-white'
                }`}
              >
                Diagnostics
              </summary>
              <div className="mt-4 space-y-4">
                <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-5">
                  <div
                    className={`rounded-lg border px-3 py-2 ${
                      isLight ? 'border-slate-200 bg-slate-50' : 'border-white/8 bg-white/[0.03]'
                    }`}
                  >
                    <div className={`text-[10px] uppercase tracking-wider ${isLight ? 'text-slate-600' : 'text-slate-400'}`}>
                      Frames
                    </div>
                    <div className={`mt-0.5 font-mono ${isLight ? 'text-slate-900' : 'text-slate-200'}`}>
                      {displayMetrics.sampleCount}/300
                    </div>
                  </div>
                  <div
                    className={`rounded-lg border px-3 py-2 ${
                      isLight ? 'border-slate-200 bg-slate-50' : 'border-white/8 bg-white/[0.03]'
                    }`}
                  >
                    <div className={`text-[10px] uppercase tracking-wider ${isLight ? 'text-slate-600' : 'text-slate-400'}`}>
                      FPS
                    </div>
                    <div className={`mt-0.5 font-mono ${isLight ? 'text-slate-900' : 'text-slate-200'}`}>
                      {Math.round(displayMetrics.frameRate)}
                      {!simulation && visionFps > 0 ? ` (vision ${Math.round(visionFps)})` : ''}
                    </div>
                  </div>
                  <div
                    className={`rounded-lg border px-3 py-2 ${
                      isLight ? 'border-slate-200 bg-slate-50' : 'border-white/8 bg-white/[0.03]'
                    }`}
                  >
                    <div className={`text-[10px] uppercase tracking-wider ${isLight ? 'text-slate-600' : 'text-slate-400'}`}>
                      Dominant Freq
                    </div>
                    <div className={`mt-0.5 font-mono ${isLight ? 'text-slate-900' : 'text-slate-200'}`}>
                      {displayMetrics.peakFreq > 0 ? `${displayMetrics.peakFreq.toFixed(2)} Hz` : '—'}
                    </div>
                  </div>
                  <div
                    className={`rounded-lg border px-3 py-2 ${
                      isLight ? 'border-slate-200 bg-slate-50' : 'border-white/8 bg-white/[0.03]'
                    }`}
                  >
                    <div className={`text-[10px] uppercase tracking-wider ${isLight ? 'text-slate-600' : 'text-slate-400'}`}>
                      Motion Index
                    </div>
                    <div className={`mt-0.5 font-mono ${isLight ? 'text-slate-900' : 'text-slate-200'}`}>
                      {displayMetrics.motionIndex.toFixed(2)}
                    </div>
                  </div>
                  <div
                    className={`rounded-lg border px-3 py-2 ${
                      isLight ? 'border-slate-200 bg-slate-50' : 'border-white/8 bg-white/[0.03]'
                    }`}
                  >
                    <div className={`text-[10px] uppercase tracking-wider ${isLight ? 'text-slate-600' : 'text-slate-400'}`}>
                      Luminance
                    </div>
                    <div className={`mt-0.5 font-mono ${isLight ? 'text-slate-900' : 'text-slate-200'}`}>
                      {Math.round(displayMetrics.luminance * 100)}%
                    </div>
                  </div>
                </div>
                <div className="grid gap-5 lg:grid-cols-2">
                  <section className="rounded-2xl border border-white/10 bg-[#08171d] p-4">
                    <div className="mb-3 flex items-center justify-between">
                      <h2 className="text-sm font-semibold text-white">Blood Volume Pulse</h2>
                      <span className="text-[10px] uppercase tracking-wider text-slate-400">
                        amber dots · systolic peaks
                      </span>
                    </div>
                    <div className="h-44">
                      <LiveOscilloscope
                        waveform={displayMetrics.waveform}
                        peaks={displayMetrics.peaks}
                        isLive={isLive}
                        bpm={displayMetrics.bpm}
                      />
                    </div>
                  </section>
                  <section className="rounded-2xl border border-white/10 bg-[#08171d] p-4">
                    <div className="mb-3 flex items-center justify-between">
                      <h2 className="text-sm font-semibold text-white">FFT Spectrum Lock</h2>
                      <span className="text-[10px] uppercase tracking-wider text-slate-400">
                        1024-point · 40–180 BPM
                      </span>
                    </div>
                    <div className="h-44">
                      <FftSpectrumChart
                        spectrumHz={displayMetrics.spectrumHz}
                        spectrumPower={displayMetrics.spectrumPower}
                        bpm={displayMetrics.bpm}
                        isLive={isLive}
                      />
                    </div>
                  </section>
                </div>
              </div>
            </details>
          </div>
        ) : (
          <div className="space-y-5">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <h2 className="text-xl font-semibold text-white">Clinician &amp; Triage Coordinator</h2>
                <p className="mt-1 text-sm text-slate-400">
                  Objective vitals and autonomic summary prepared for intake review.
                </p>
              </div>
              <button
                onClick={() => setView('scan')}
                className="rounded-lg border border-white/10 px-4 py-2 text-sm text-slate-300 transition hover:bg-white/5"
              >
                ← New patient scan
              </button>
            </div>

            <div className="grid gap-5 lg:grid-cols-[minmax(0,1.15fr)_minmax(320px,0.85fr)]">
              {/* Summary card */}
              <section className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#131720] shadow-2xl shadow-black/30">
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-white/[0.08] p-6">
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-[0.2em] text-[#8b5cf6]">
                      E-Konsulta · Pre-Consult Vitals
                    </div>
                    <h3 className="mt-2 text-2xl font-semibold text-[#f3f5f8]">Autonomic Summary Card</h3>
                    <p className="mt-1 text-xs text-[#9aa3b2]">
                      Captured {triage ? 'just now' : '—'} · contactless rPPG · 10 s rolling analysis
                    </p>
                  </div>
                  {triage ? (
                    <span
                      className={`rounded-xl px-4 py-2 text-xs font-bold uppercase tracking-wider ${
                        triage.color === 'rose'
                          ? 'bg-rose-500/15 text-rose-300 ring-1 ring-rose-400/40'
                          : triage.color === 'amber'
                            ? 'bg-amber-500/15 text-amber-300 ring-1 ring-amber-400/40'
                            : 'bg-teal-500/15 text-teal-300 ring-1 ring-teal-400/40'
                      }`}
                    >
                      {triage.badge}
                    </span>
                  ) : (
                    <span className="rounded-xl bg-white/5 px-4 py-2 text-xs text-slate-400 ring-1 ring-white/10">
                      AWAITING SCAN
                    </span>
                  )}
                </div>

                <div className="grid grid-cols-2 gap-3 p-6 sm:grid-cols-4">
                  <MetricTile
                    label="Resting HR"
                    value={triage ? String(Math.round(triage.metrics.hr)) : '—'}
                    unit="BPM"
                    accent="text-teal-300"
                  />
                  <MetricTile
                    label="HRV RMSSD"
                    value={triage ? String(Math.round(triage.metrics.hrvRmssd)) : '—'}
                    unit={triage && !displayMetrics.hrvReliable ? 'ms · low-confidence HRV (motion/FPS)' : 'ms'}
                    accent="text-cyan-300"
                  />
                  <MetricTile
                    label="Respiratory"
                    value={triage ? String(Math.round(triage.metrics.respiratoryRate)) : '—'}
                    unit="rpm"
                    accent="text-sky-300"
                  />
                  <MetricTile
                    label="Signal Confidence"
                    value={triage ? String(Math.round(triage.metrics.sqi)) : '—'}
                    unit="%"
                    accent="text-emerald-300"
                  />
                </div>

                <div className="px-6 pb-6">
                  <div className="rounded-xl border border-teal-500/15 bg-teal-500/[0.06] p-4">
                    <div className="mb-2 flex items-center gap-2">
                      <span className="h-1.5 w-1.5 rounded-full bg-teal-400" />
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-teal-300">
                        Auto-generated clinical note
                      </h4>
                    </div>
                    <p className="text-sm leading-relaxed text-slate-300">
                      {triage?.clinicalNote ??
                        'Complete a patient scan to generate the pre-consult clinical note.'}
                    </p>
                  </div>

                  {triage && triage.riskFlags.length > 0 && (
                    <div className="mt-4">
                      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Detected risk flags
                      </h4>
                      <div className="flex flex-wrap gap-2">
                        {triage.riskFlags.map((flag) => (
                          <span
                            key={flag}
                            className="rounded-full border border-rose-400/25 bg-rose-500/10 px-3 py-1 text-xs text-rose-200"
                          >
                            {flag}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {triage && triage.reasons.length > 0 && (
                    <div className="mt-4">
                      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Decision rationale
                      </h4>
                      <ul className="space-y-1.5">
                        {triage.reasons.map((reason) => (
                          <li key={reason} className="flex gap-2 text-xs leading-relaxed text-slate-400">
                            <span className="mt-1 text-teal-400">•</span>
                            {reason}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              </section>

              {/* Queue + rationale */}
              <div className="space-y-5">
                <section className="rounded-2xl border border-white/[0.08] bg-[#0e1117]/90 p-5 shadow-xl shadow-black/30 backdrop-blur-md">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-sm font-semibold text-[#f3f5f8]">Clinical Acuity Flagging</h3>
                      <p className="text-xs text-[#9aa3b2]">Pre-Consult Acuity Tier (Routine, Elevated Attention, Urgent Review)</p>
                    </div>
                    <span className="rounded-full bg-[#8b5cf6]/15 px-3 py-1 text-[10px] font-semibold text-[#8b5cf6]">
                      ACUITY TIERED
                    </span>
                  </div>
                  <div className="mt-4 space-y-2">
                    {queue.map((patient, index) => (
                      <div
                        key={patient.id}
                        className={`flex items-center gap-3 rounded-xl border p-3 transition ${
                          patient.id === currentQueuePatient.id
                            ? 'border-teal-400/40 bg-teal-500/10'
                            : 'border-white/8 bg-white/[0.02]'
                        }`}
                      >
                        <span className="w-5 text-center font-mono text-xs text-slate-500">{index + 1}</span>
                        <span
                          className={`flex h-9 w-9 items-center justify-center rounded-full text-xs font-bold ${
                            patient.tier === 'urgent'
                              ? 'bg-rose-500/20 text-rose-300'
                              : patient.tier === 'elevated'
                                ? 'bg-amber-500/20 text-amber-300'
                                : 'bg-teal-500/20 text-teal-300'
                          }`}
                        >
                          {patient.initials}
                        </span>
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-sm font-medium text-slate-200">
                            {patient.name}
                            {patient.id === currentQueuePatient.id && (
                              <span className="ml-2 text-[10px] font-normal text-teal-300">CURRENT</span>
                            )}
                          </div>
                          <div className="truncate text-xs text-slate-500">
                            {patient.id} · {patient.reason}
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="font-mono text-sm text-slate-200">{patient.score}</div>
                          <div className="text-[10px] uppercase text-slate-500">priority</div>
                        </div>
                        <div className="text-right">
                          <div className="font-mono text-sm text-slate-300">{patient.waitMinutes}m</div>
                          <div className="text-[10px] uppercase text-slate-500">wait</div>
                        </div>
                      </div>
                    ))}
                  </div>
                  <p className="mt-4 text-[11px] leading-relaxed text-slate-500">
                    Triage scores combine objective autonomic arousal markers with subjective distress and
                    sleep quality, reducing manual bottleneck at intake.
                  </p>
                </section>

                <section className="rounded-2xl border border-white/[0.08] bg-[#131720] p-5">
                  <h3 className="text-sm font-semibold text-[#f3f5f8]">Acquisition Diagnostics</h3>
                  <div className="mt-3 space-y-2 text-xs">
                    <div className="flex justify-between">
                      <span className="text-slate-500">Frames analysed</span>
                      <span className="font-mono text-slate-300">{metrics.sampleCount} / 300</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500">Dominant frequency</span>
                      <span className="font-mono text-slate-300">
                        {metrics.peakFreq > 0 ? `${metrics.peakFreq.toFixed(2)} Hz` : '—'}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500">Measured sample rate</span>
                      <span className="font-mono text-slate-300">{metrics.frameRate.toFixed(1)} FPS</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500">Motion index</span>
                      <span className="font-mono text-slate-300">
                        {(metrics.motionIndex * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500">Mean skin luminance</span>
                      <span className="font-mono text-slate-300">
                        {(metrics.luminance * 100).toFixed(0)}%
                      </span>
                    </div>
                  </div>
                </section>
              </div>
            </div>
          </div>
        )}
      </main>

      <footer className="mx-auto max-w-7xl px-5 pb-8 pt-2 text-center text-[11px] text-slate-600">
        E-Konsulta Vitals MVP · Decision-support demonstration · Not a medical diagnostic device
      </footer>
    </div>
  )
}
