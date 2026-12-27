/**
 * faceRoiExtractor.ts
 * -----------------------------------------------------------------------------
 * Webcam + MediaPipe FaceLandmarker integration.
 *
 * - Loads the WASM runtime and the FaceMesh model directly from the official
 *   jsDelivr CDN, so there are no local binary assets to bundle.
 * - Tracks a face on a hidden 640x480 <video> at ~30 FPS.
 * - Builds three skin-sampling polygons from canonical FaceMesh landmark
 *   indices (forehead + left/right cheek), deliberately avoiding the eyes,
 *   eyebrows, nostrils and lips.
 * - Samples mean RGB inside those polygons and paints a calm clinical HUD
 *   overlay onto a display <canvas>.
 */

import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision'
import type { NormalizedLandmark } from '@mediapipe/tasks-vision'
import type { SkinFrame } from '../dsp/rppgProcessor'

const WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm'
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'

export interface Point2D {
  x: number
  y: number
}

export interface RoiPolygon {
  name: 'Forehead' | 'Left Cheek' | 'Right Cheek'
  points: Point2D[]
}

/**
 * Canonical FaceMesh landmark indices used to define skin patches.
 * Forehead: glabella (9, 151) + temple/upper-brow anchors (67, 297, 332, 123)
 * so the patch stays above the eyebrows and hairline.
 * Left cheek (subject's left, image right): 205, 50, 36, 264, 206.
 * Right cheek (subject's right, image left): 425, 280, 266, 432, 426.
 * These avoid eye sockets (33, 133, 362, 263), nostrils (1, 2, 98, 327)
 * and the lip region (13, 14, 61, 291).
 */
const FOREHEAD_INDICES = [10, 67, 297, 9, 151, 332, 123]
const LEFT_CHEEK_INDICES = [205, 50, 36, 264, 206]
const RIGHT_CHEEK_INDICES = [425, 280, 266, 432, 426]

function meanOf(indices: number[], landmarks: NormalizedLandmark[]): Point2D {
  let x = 0
  let y = 0
  for (const i of indices) {
    const lm = landmarks[i]
    if (!lm) return { x: 0, y: 0 }
    x += lm.x
    y += lm.y
  }
  return { x: x / indices.length, y: y / indices.length }
}

/** Build the three skin ROI polygons in normalised (0..1) video coordinates. */
export function buildRoiPolygons(landmarks: NormalizedLandmark[]): RoiPolygon[] {
  const foreheadC = meanOf(FOREHEAD_INDICES, landmarks)
  const leftC = meanOf(LEFT_CHEEK_INDICES, landmarks)
  const rightC = meanOf(RIGHT_CHEEK_INDICES, landmarks)

  const faceWidth = Math.abs(leftC.x - rightC.x) || 0.25
  const faceHeight = Math.abs(leftC.y - foreheadC.y) || 0.3
  const rx = faceWidth * 0.16
  const ry = faceHeight * 0.12
  const cheekRx = faceWidth * 0.13
  const cheekRy = faceHeight * 0.11

  const ellipse = (center: Point2D, radiusX: number, radiusY: number, points = 12): Point2D[] => {
    const out: Point2D[] = []
    for (let i = 0; i < points; i++) {
      const angle = (2 * Math.PI * i) / points
      out.push({
        x: Math.min(1, Math.max(0, center.x + radiusX * Math.cos(angle))),
        y: Math.min(1, Math.max(0, center.y + radiusY * Math.sin(angle))),
      })
    }
    return out
  }

  return [
    { name: 'Forehead', points: ellipse(foreheadC, rx, ry, 12) },
    { name: 'Left Cheek', points: ellipse(leftC, cheekRx, cheekRy, 12) },
    { name: 'Right Cheek', points: ellipse(rightC, cheekRx, cheekRy, 12) },
  ]
}

export interface VisionCallbacks {
  onFrame: (sample: SkinFrame) => void
  onFaceStatus: (detected: boolean) => void
  onError: (message: string) => void
}

export interface VisionState {
  ready: boolean
  running: boolean
  faceDetected: boolean
  frameCount: number
  fps: number
}

/** Encapsulates camera, FaceLandmarker, ROI sampling and canvas drawing. */
export class FaceRoiExtractor {
  private landmarker: FaceLandmarker | null = null
  private stream: MediaStream | null = null
  private rafId = 0
  private lastVideoTime = -1
  private frameCount = 0
  private lastFpsAt = 0
  private lastFpsCount = 0
  private fps = 0
  private faceDetected = false
  private running = false
  private disposed = false
  private lastOnFrame = 0
  private landmarks: NormalizedLandmark[] | null = null
  private rois: RoiPolygon[] = []
  private samplingEnabled = true
  private startGeneration = 0

  private readonly video: HTMLVideoElement
  private readonly canvas: HTMLCanvasElement
  private readonly callbacks: VisionCallbacks

  constructor(video: HTMLVideoElement, canvas: HTMLCanvasElement, callbacks: VisionCallbacks) {
    this.video = video
    this.canvas = canvas
    this.callbacks = callbacks
    this.video.width = 640
    this.video.height = 480
    this.video.muted = true
    this.video.playsInline = true
  }

  get state(): VisionState {
    return {
      ready: this.landmarker !== null,
      running: this.running,
      faceDetected: this.faceDetected,
      frameCount: this.frameCount,
      fps: this.fps,
    }
  }

  /** Load the CDN model + WASM runtime. Safe to call once per instance. */
  async initialize(): Promise<void> {
    if (this.landmarker || this.disposed) return
    const fileset = await FilesetResolver.forVisionTasks(WASM_ROOT)
    const options = (delegate: 'GPU' | 'CPU') => ({
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: 'VIDEO' as const,
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    })
    try {
      this.landmarker = await FaceLandmarker.createFromOptions(fileset, options('GPU'))
    } catch {
      // Some presentation machines disable WebGL; fall back to CPU inference.
      this.landmarker = await FaceLandmarker.createFromOptions(fileset, options('CPU'))
    }
  }

  /** Enable/disable RGB sampling while keeping the preview/HUD running. */
  setSamplingEnabled(enabled: boolean): void {
    this.samplingEnabled = enabled
    if (!enabled) this.lastOnFrame = 0
  }

  /** Request camera access and start the detection/sampling loop. */
  async start(): Promise<void> {
    if (this.running) return
    const generation = ++this.startGeneration
    if (!this.landmarker) await this.initialize()
    if (this.disposed || generation !== this.startGeneration || !this.landmarker) return

    if (!navigator.mediaDevices?.getUserMedia) {
      this.callbacks.onError('Camera API is unavailable in this browser/context.')
      return
    }

    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } },
        audio: false,
      })
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      this.callbacks.onError(`Camera permission denied or unavailable: ${message}`)
      return
    }

    if (generation !== this.startGeneration || this.disposed) {
      stream.getTracks().forEach((track) => track.stop())
      return
    }

    this.stream = stream
    this.video.srcObject = stream
    try {
      await this.video.play()
    } catch (error) {
      this.callbacks.onError(error instanceof Error ? error.message : String(error))
      this.stop()
      return
    }
    if (generation !== this.startGeneration || this.disposed) {
      this.stop()
      return
    }

    this.running = true
    this.lastVideoTime = -1
    this.loop()
  }

  stop(): void {
    this.startGeneration++
    this.running = false
    cancelAnimationFrame(this.rafId)
    this.stream?.getTracks().forEach((track) => track.stop())
    this.stream = null
    this.video.srcObject = null
    const wasDetected = this.faceDetected
    this.faceDetected = false
    this.landmarks = null
    this.rois = []
    if (wasDetected) this.callbacks.onFaceStatus(false)
  }

  dispose(): void {
    this.stop()
    this.disposed = true
    this.landmarker?.close()
    this.landmarker = null
  }

  private loop = (): void => {
    if (!this.running || this.disposed) return
    this.rafId = requestAnimationFrame(this.loop)
    if (!this.landmarker || this.video.readyState < 2) return

    const now = performance.now()
    if (this.video.currentTime !== this.lastVideoTime) {
      this.lastVideoTime = this.video.currentTime
      try {
        const result = this.landmarker.detectForVideo(this.video, now)
        const detected = result.faceLandmarks.length > 0
        if (detected !== this.faceDetected) {
          this.faceDetected = detected
          // Only notify React on an actual state change; doing this every frame
          // caused a 30 FPS re-render storm on slower stage machines.
          this.callbacks.onFaceStatus(detected)
        }

        if (detected) {
          this.landmarks = result.faceLandmarks[0]
          this.rois = buildRoiPolygons(this.landmarks)
          // Throttle DSP sampling to ~30 FPS even on 60/120 Hz displays, and
          // stop feeding the DSP after the capture window closes.
          if (this.samplingEnabled && now - this.lastOnFrame >= 30) {
            this.lastOnFrame = now
            const sample = this.sampleMeanRgb()
            if (sample) this.callbacks.onFrame(sample)
          }
        } else {
          this.landmarks = null
          this.rois = []
        }
      } catch (error) {
        this.callbacks.onError(error instanceof Error ? error.message : String(error))
      }

      this.frameCount++
      if (now - this.lastFpsAt >= 1000) {
        this.fps = (this.frameCount - this.lastFpsCount) / ((now - this.lastFpsAt) / 1000)
        this.lastFpsCount = this.frameCount
        this.lastFpsAt = now
      }
    }

    this.drawOverlay()
  }

  /** Sample mean RGB over the union of the three polygon interiors. */
  private sampleMeanRgb(): SkinFrame | null {
    if (!this.landmarks || this.rois.length === 0) return null
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return null

    const w = this.canvas.width
    const h = this.canvas.height
    let r = 0
    let g = 0
    let b = 0
    let count = 0

    // One offscreen sampling pass per ROI using point-in-polygon tests.
    const image = ctx.getImageData(0, 0, w, h)
    const data = image.data
    for (const roi of this.rois) {
      const minX = Math.min(...roi.points.map((p) => p.x * w))
      const maxX = Math.max(...roi.points.map((p) => p.x * w))
      const minY = Math.min(...roi.points.map((p) => p.y * h))
      const maxY = Math.max(...roi.points.map((p) => p.y * h))
      for (let y = Math.floor(minY); y <= Math.ceil(maxY); y += 2) {
        for (let x = Math.floor(minX); x <= Math.ceil(maxX); x += 2) {
          if (x < 0 || y < 0 || x >= w || y >= h) continue
          if (!pointInPolygon(x, y, roi.points.map((p) => ({ x: p.x * w, y: p.y * h })))) continue
          const offset = (y * w + x) * 4
          r += data[offset]
          g += data[offset + 1]
          b += data[offset + 2]
          count++
        }
      }
    }

    if (count === 0) return null
    return { timestamp: performance.now(), r: r / count, g: g / count, b: b / count }
  }

  /** Draw the mirrored webcam feed + subtle clinical HUD and ROI polygons. */
  private drawOverlay(): void {
    const ctx = this.canvas.getContext('2d')
    if (!ctx) return
    const w = this.canvas.width
    const h = this.canvas.height

    if (this.video.readyState >= 2) {
      ctx.save()
      ctx.translate(w, 0)
      ctx.scale(-1, 1) // mirror for a natural patient-facing preview
      ctx.drawImage(this.video, 0, 0, w, h)
      ctx.restore()
    } else {
      ctx.fillStyle = '#0b1a22'
      ctx.fillRect(0, 0, w, h)
    }

    // Dim the image slightly so the green skin polygons read clearly.
    ctx.fillStyle = 'rgba(6, 20, 26, 0.28)'
    ctx.fillRect(0, 0, w, h)

    if (this.faceDetected && this.landmarks && this.rois.length) {
      for (const roi of this.rois) {
        ctx.beginPath()
        roi.points.forEach((p, i) => {
          const x = (1 - p.x) * w // mirrored x
          const y = p.y * h
          if (i === 0) ctx.moveTo(x, y)
          else ctx.lineTo(x, y)
        })
        ctx.closePath()
        ctx.fillStyle = 'rgba(45, 212, 191, 0.12)'
        ctx.fill()
        ctx.strokeStyle = 'rgba(94, 234, 212, 0.95)'
        ctx.lineWidth = 2
        ctx.setLineDash([6, 4])
        ctx.stroke()
        ctx.setLineDash([])

        ctx.fillStyle = 'rgba(167, 243, 208, 0.95)'
        ctx.font = '10px ui-monospace, monospace'
        ctx.fillText(roi.name.toUpperCase(), (1 - roi.points[0].x) * w + 4, roi.points[0].y * h - 6)
      }
    }

    // Corner brackets and header strip for the "clinical HUD" feel.
    ctx.strokeStyle = 'rgba(94, 234, 212, 0.55)'
    ctx.lineWidth = 2
    const m = 14
    const len = 22
    ctx.beginPath()
    ctx.moveTo(m, m + len)
    ctx.lineTo(m, m)
    ctx.lineTo(m + len, m)
    ctx.moveTo(w - m - len, m)
    ctx.lineTo(w - m, m)
    ctx.lineTo(w - m, m + len)
    ctx.moveTo(m, h - m - len)
    ctx.lineTo(m, h - m)
    ctx.lineTo(m + len, h - m)
    ctx.moveTo(w - m - len, h - m)
    ctx.lineTo(w - m, h - m)
    ctx.lineTo(w - m, h - m - len)
    ctx.stroke()

    ctx.fillStyle = 'rgba(6, 24, 30, 0.72)'
    ctx.fillRect(0, 0, w, 26)
    ctx.font = '11px ui-monospace, monospace'
    ctx.fillStyle = this.faceDetected ? '#5eead4' : '#fbbf24'
    ctx.fillText(
      this.faceDetected ? '● FACE LOCK · 3 ROI ACTIVE' : '○ SEARCHING FOR FACE',
      12,
      17,
    )
    ctx.textAlign = 'right'
    ctx.fillStyle = 'rgba(226, 232, 240, 0.85)'
    ctx.fillText(`rPPG · ${Math.round(this.fps)} FPS`, w - 12, 17)
    ctx.textAlign = 'left'
  }
}

/** Ray-casting point-in-polygon test. */
function pointInPolygon(x: number, y: number, polygon: Point2D[]): boolean {
  let inside = false
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x
    const yi = polygon[i].y
    const xj = polygon[j].x
    const yj = polygon[j].y
    const intersect = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi
    if (intersect) inside = !inside
  }
  return inside
}
