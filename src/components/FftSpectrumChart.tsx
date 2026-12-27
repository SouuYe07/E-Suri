import { useEffect, useRef } from 'react'

interface Props {
  spectrumHz: number[]
  spectrumPower: number[]
  bpm: number
  isLive: boolean
}

/** 60 FPS canvas FFT spectrum (40–180 BPM) with a dominant-peak lock marker. */
export function FftSpectrumChart({ spectrumHz, spectrumPower, bpm, isLive }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const dataRef = useRef({ spectrumHz, spectrumPower, bpm, isLive })
  dataRef.current = { spectrumHz, spectrumPower, bpm, isLive }

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    let raf = 0
    let smoothedPeakHz = 0
    const draw = () => {
      if (dataRef.current.isLive) raf = requestAnimationFrame(draw)
      const { spectrumHz: hz, spectrumPower: power, bpm: currentBpm, isLive: live } = dataRef.current
      const dpr = window.devicePixelRatio || 1
      const width = canvas.clientWidth
      const height = canvas.clientHeight
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr)
        canvas.height = Math.round(height * dpr)
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, width, height)
      ctx.fillStyle = '#08171d'
      ctx.fillRect(0, 0, width, height)

      const padL = 32
      const padR = 38
      const padT = 20
      const padB = 22
      const plotW = width - padL - padR
      const plotH = height - padT - padB

      // Grid and BPM axis labels.
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.13)'
      ctx.fillStyle = 'rgba(148, 163, 184, 0.75)'
      ctx.font = '9px ui-monospace, monospace'
      ctx.lineWidth = 1
      const ticks = [40, 60, 80, 100, 120, 140, 160, 180]
      for (const tick of ticks) {
        const x = padL + ((tick - 40) / 140) * plotW
        ctx.beginPath()
        ctx.moveTo(x, padT)
        ctx.lineTo(x, height - padB)
        ctx.stroke()
        ctx.textAlign = 'center'
        ctx.fillText(String(tick), x, height - 7)
      }
      for (let i = 0; i <= 4; i++) {
        const y = padT + (i / 4) * plotH
        ctx.beginPath()
        ctx.moveTo(padL, y)
        ctx.lineTo(width - padR, y)
        ctx.stroke()
      }

      if (hz.length > 1 && power.length > 1) {
        // Filled spectrum area.
        ctx.beginPath()
        ctx.moveTo(padL, height - padB)
        hz.forEach((f, i) => {
          const x = padL + ((Math.min(180, Math.max(40, f * 60)) - 40) / 140) * plotW
          const y = height - padB - Math.max(0, Math.min(1, power[i])) * plotH
          ctx.lineTo(x, y)
        })
        ctx.lineTo(width - padR, height - padB)
        ctx.closePath()
        const gradient = ctx.createLinearGradient(0, padT, 0, height - padB)
        gradient.addColorStop(0, 'rgba(34, 211, 238, 0.55)')
        gradient.addColorStop(1, 'rgba(34, 211, 238, 0.02)')
        ctx.fillStyle = gradient
        ctx.fill()

        ctx.beginPath()
        hz.forEach((f, i) => {
          const x = padL + ((Math.min(180, Math.max(40, f * 60)) - 40) / 140) * plotW
          const y = height - padB - Math.max(0, Math.min(1, power[i])) * plotH
          if (i === 0) ctx.moveTo(x, y)
          else ctx.lineTo(x, y)
        })
        ctx.strokeStyle = '#22d3ee'
        ctx.lineWidth = 1.6
        ctx.stroke()
      }

      // Smoothed dominant cardiac peak marker.
      const targetHz = currentBpm / 60
      if (targetHz > 0.6) {
        smoothedPeakHz = smoothedPeakHz === 0 ? targetHz : smoothedPeakHz * 0.88 + targetHz * 0.12
        const x = padL + ((Math.min(180, Math.max(40, smoothedPeakHz * 60)) - 40) / 140) * plotW
        if (x >= padL && x <= width - padR) {
          ctx.setLineDash([4, 4])
          ctx.strokeStyle = live ? '#f472b6' : 'rgba(244, 114, 182, 0.5)'
          ctx.lineWidth = 1.5
          ctx.beginPath()
          ctx.moveTo(x, padT)
          ctx.lineTo(x, height - padB)
          ctx.stroke()
          ctx.setLineDash([])
          ctx.fillStyle = '#f472b6'
          ctx.beginPath()
          ctx.arc(x, padT + 3, 3, 0, 2 * Math.PI)
          ctx.fill()
          ctx.textAlign = x > width - 90 ? 'right' : 'left'
          ctx.fillText(`LOCK ${Math.round(smoothedPeakHz * 60)}`, x + (x > width - 90 ? -6 : 6), padT + 8)
        }
      }

      ctx.textAlign = 'left'
      ctx.fillStyle = 'rgba(148, 163, 184, 0.8)'
      ctx.fillText('POWER', 4, padT + 2)
      ctx.textAlign = 'right'
      ctx.fillText('BPM', width - padR, height - 7)
      ctx.textAlign = 'left'
    }

    // Draw once for the initial/idle state; keep animating only during capture.
    draw()
    return () => cancelAnimationFrame(raf)
  }, [isLive, bpm, spectrumHz, spectrumPower])

  return <canvas ref={canvasRef} className="h-full w-full rounded-lg" aria-label="FFT cardiac frequency spectrum" />
}
