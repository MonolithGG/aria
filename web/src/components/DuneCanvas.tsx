import { useEffect, useRef, useState } from 'react'
import { Pause, Play } from 'lucide-react'

const motion = window.matchMedia('(prefers-reduced-motion: reduce)')

// One shared 128px tile of gray noise. Painted over the ridges with
// 'source-atop' it dithers the 8-bit gradient strokes, so quantization
// steps stop forming visible vertical bands. Transparent sky stays clean.
let dither: HTMLCanvasElement | null = null

function ditherPattern(ctx: CanvasRenderingContext2D) {
  if (!dither) {
    dither = document.createElement('canvas')
    dither.width = dither.height = 128
    const noise = dither.getContext('2d')!
    const img = noise.createImageData(128, 128)
    for (let i = 0; i < img.data.length; i += 4) {
      const v = (Math.random() * 255) | 0
      img.data[i] = img.data[i + 1] = img.data[i + 2] = v
      img.data[i + 3] = 255
    }
    noise.putImageData(img, 0, 0)
  }
  return ctx.createPattern(dither, 'repeat')!
}

function paint(ctx: CanvasRenderingContext2D, width: number, height: number, layer: number) {
  ctx.fillStyle = '#050505'
  const time = 0.8
  const drift = Math.sin(time * 0.43)
  // Draw each ridge from its silhouette towards the viewer. The change
  // in spacing between contour lines gives the surface its highlights.

  const peak = [0.798, 0.99, 0.61][layer] + drift * 0.022 * (layer === 1 ? -1 : 1)
  const light = ctx.createLinearGradient(0, 0, width, 0)
  const stops =
    layer === 0
      ? [0, 0, 15, 85, 248, 102, 34]
      : layer === 1
        ? [0, 0, 4, 18, 88, 231, 101]
        : [0, 7, 52, 152, 23, 6, 0]
  ;[0, 0.28, 0.45, 0.62, 0.79, 0.94, 1].forEach((x, i) => {
    const c = stops[i]
    light.addColorStop(x, 'rgb(' + c + ' ' + c + ' ' + c + ')')
  })
  ctx.strokeStyle = light
  const n = Math.min(310, Math.round(height / 3.5))
  for (let j = 0; j <= n * [0.9, 0.72, 0.46][layer]; j++) {
    const t = j / n
    const center = peak + t * (layer === 1 ? -0.55 : 0.49) + 0.028 * Math.sin(9 * t + time * 0.54)
    const wave = 0.05 * Math.sin(6 * t + time * 0.36)
    ctx.beginPath()
    for (let i = 0; i <= 180; i++) {
      const x = i / 180
      const dx = (x - center) / (x < center ? 0.18 + wave + 0.11 * t : 0.128 + t * 0.22)
      const crest = Math.exp(-dx * dx)
      const y =
        [0.7, 0.8, 0.945][layer] +
        0.81 * t -
        [0.51, 0.43, 0.24][layer] * crest +
        (0.052 + 0.04 * t) * Math.sin(x * 12 + t * 6 + layer * 2 + time * 0.29) +
        0.012 * Math.sin(x * 27 - t * 9 + time * 0.47)
      ctx.lineTo(x * width, y * height)
    }
    if (j === 0) {
      ctx.save()
      ctx.lineTo(width, height)
      ctx.lineTo(0, height)
      ctx.fill()
      ctx.restore()
    }
    ctx.globalAlpha = Math.exp(-t * 4.7) * (0.82 + 0.18 * Math.cos(t * 27 - time * 0.65))
    ctx.lineWidth = j === 0 ? 1.7 : 1.05
    ctx.stroke()
    ctx.globalAlpha = 1
  }
  ctx.fillStyle = ditherPattern(ctx)
  ctx.globalCompositeOperation = 'source-atop'
  ctx.globalAlpha = 0.045
  ctx.fillRect(0, 0, width, height)
  ctx.globalAlpha = 1
  const fade = ctx.createLinearGradient(0, 0, 0, height)
  fade.addColorStop(0.65, '#000')
  fade.addColorStop(0.92, 'transparent')
  ctx.globalCompositeOperation = 'destination-in'
  ctx.fillStyle = fade
  ctx.fillRect(0, 0, width, height)
}

export default function DuneCanvas() {
  const art = useRef<HTMLDivElement>(null)
  const [playing, setPlaying] = useState(!motion.matches)
  useEffect(() => {
    const node = art.current!
    // Rasterize only at the display size. The compositor moves each ridge independently.
    const resize = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      if (!width || !height) return
      const scale = Math.min(devicePixelRatio, 2, Math.sqrt(3200000 / (width * height)))
      node.querySelectorAll('canvas').forEach((canvas, layer) => {
        canvas.width = Math.round(width * scale)
        canvas.height = Math.round(height * scale)
        const ctx = canvas.getContext('2d')
        if (!ctx) return
        ctx.setTransform(scale, 0, 0, scale, 0, 0)
        paint(ctx, width, height, layer)
      })
    })
    const observer = new IntersectionObserver(([entry]) => {
      node.toggleAttribute('data-hidden', !entry.isIntersecting)
    })
    resize.observe(node)
    observer.observe(node)
    return () => {
      observer.disconnect()
      resize.disconnect()
    }
  }, [])

  return (
    <>
      <div ref={art} className="ridges" aria-hidden="true" data-playing={playing}>
        <canvas />
        <canvas />
        <canvas />
      </div>
      <button
        className="button motion"
        aria-label={playing ? 'Pause animation' : 'Play animation'}
        onClick={() => setPlaying(!playing)}
      >
        {playing ? <Pause size={14} fill="currentColor" /> : <Play size={14} fill="currentColor" />}
      </button>
    </>
  )
}
