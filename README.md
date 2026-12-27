# E-Konsulta Vitals

Contactless rPPG (remote photoplethysmography) pre-consultation vital-sign capture
and telepsychiatry triage MVP. Client-side only — no backend, no API keys.

## Run

```bash
npm install
npm run dev
```

Open the local URL shown by Vite. Grant webcam permission for the live scan, or enable
**Simulate / Calibration Mode** and choose the acute-stress preset for a deterministic
demo that needs no camera.

```bash
npm run build   # type-check + production bundle
```

## Architecture

- `src/dsp/rppgProcessor.ts` — circular 300-frame skin-RGB buffer, POS algorithm
  (Wang et al. 2017) with 45-frame overlap-add windows, measured-FPS 4th-order
  zero-phase Butterworth band-pass (0.75–3.0 Hz), 1024-point radix-2 FFT HR
  estimation + spectral SQI, systolic peak detection → RMSSD HRV, and a
  0.15–0.4 Hz envelope FFT for respiratory rate.
- `src/vision/faceRoiExtractor.ts` — MediaPipe `FaceLandmarker` loaded from CDN
  WASM/model URLs, three FaceMesh-derived skin ROIs (forehead + cheeks), live
  clinical HUD overlay, and mean RGB sampling at ~30 FPS.
- `src/triage/psychiatricTriage.ts` — rule-based triage tiers, risk flags,
  auto clinical note, and priority-sorted mock intake queue.
- `src/components/` — dependency-free 60 FPS `<canvas>` oscilloscope and FFT
  spectrum renderer.
- `src/App.tsx` — dual-view patient scan / clinician triage interface with a
  20-second capture ring, SQI/lighting/motion warnings, check-in form, and
  auto-prioritized booking queue.

## Notes

This is a decision-support demonstration, not a certified medical device. rPPG
accuracy depends on diffuse lighting, stable head position and skin tone; always
correlate with clinical judgement and a validated measurement device.
