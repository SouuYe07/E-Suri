import { useEffect, useRef } from 'react'

interface Props {
  waveform: number[]
  peaks: number[]
  isLive: boolean
  bpm: number
}

/**
 * 60 FPS canvas oscilloscope for the filtered blood-volume-pulse waveform.
 * The parent metrics update at ~10 Hz; this component interpolates smoothly
 * between snapshots with its own animation frame for fluid clinical visuals.
 */
export function LiveOscilloscope({ waveform, peaks, isLive, bpm }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const dataRef = useRef({ waveform, peaks, bpm, isLive })
  dataRef.current = { waveform, peaks, bpm, isLive }

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    let raf = 0
    let phase = 0

    const render = () => {
      const { waveform: wave, peaks: peakIdx, bpm: currentBpm, isLive: live } = dataRef.current
      const dpr = window.devicePixelRatio || 1
      const width = canvas.clientWidth
      const height = canvas.clientHeight
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr)
        canvas.height = Math.round(height * dpr)
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, width, height)

      // Background + grid.
      ctx.fillStyle = '#08171d'
      ctx.fillRect(0, 0, width, height)
      ctx.strokeStyle = 'rgba(45, 212, 191, 0.09)'
      ctx.lineWidth = 1
      for (let x = 0; x <= width; x += width / 12) {
        ctx.beginPath()
        ctx.moveTo(x, 0)
        ctx.lineTo(x, height)
        ctx.stroke()
      }
      for (let y = 0; y <= height; y += height / 5) {
        ctx.beginPath()
        ctx.moveTo(0, y)
        ctx.lineTo(width, y)
        ctx.stroke()
      }

      const pad = 14
      const plotWidth = width - pad * 2
      const mid = height / 2
      const visible = wave.length > 0 ? wave : new Array<number>(120).fill(0)
      const avg = visible.reduce((a, b) => a + b, 0) / visible.length
      const maxDev = Math.max(1e-6, ...visible.map((v) => Math.abs(v - avg)))
      const amplitude = (height / 2 - pad - 8) / maxDev
      const step = plotWidth / Math.max(1, visible.length - 1)

      if (live) phase = (phase + 0.35) % step

      // Glow pass + main waveform.
      for (const pass of [0, 1]) {
        ctx.beginPath()
        ctx.lineWidth = pass === 0 ? 6 : 1.8
        ctx.strokeStyle = pass === 0 ? 'rgba(45, 212, 191, 0.10)' : '#5eead4'
        visible.forEach((v, i) => {
          const x = pad + i * step - (live ? phase : 0)
          const y = mid - (v - avg) * amplitude
          if (i === 0) ctx.moveTo(x, y)
          else ctx.lineTo(x, y)
        })
        ctx.stroke()
      }

      // Systolic peak markers.
      ctx.fillStyle = '#fbbf24'
      for (const idx of peakIdx) {
        if (idx < 0 || idx >= visible.length) continue
        const x = pad + idx * step - (live ? phase : 0)
        const y = mid - (visible[idx] - avg) * amplitude
        ctx.beginPath()
        ctx.arc(x, y, 3, 0, 2 * Math.PI)
        ctx.fill()
        ctx.fillRect(x - 0.5, y + 6, 1, height - y - 12)
      }

      // Sweep line.
      if (live) {
        const sweepX = width - pad - phase
        const gradient = ctx.createLinearGradient(sweepX - 30, 0, sweepX, 0)
        gradient.addColorStop(0, 'rgba(94, 234, 212, 0)')
        gradient.addColorStop(1, 'rgba(94, 234, 212, 0.16)')
        ctx.fillStyle = gradient
        ctx.fillRect(sweepX - 30, 0, 30, height)
      }

      ctx.font = '10px ui-monospace, monospace'
      ctx.fillStyle = 'rgba(148, 163, 184, 0.8)'
      ctx.textAlign = 'left'
      ctx.fillText('FILTERED BVP · 0.75–3.0 Hz', pad, 14)
      ctx.textAlign = 'right'
      ctx.fillText(currentBpm > 0 ? `${Math.round(currentBpm)} BPM` : 'ACQUIRING…', width - pad, 14)
      ctx.textAlign = 'left'
    }

    const tick = () => {
      render()
      raf = requestAnimationFrame(tick)
    }
    render()
    if (isLive) raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [isLive])

  return <canvas ref={canvasRef} className="h-full w-full rounded-lg" aria-label="Live blood volume pulse waveform" />
}
