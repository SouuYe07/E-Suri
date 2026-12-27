/**
 * psychiatricTriage.ts
 * -----------------------------------------------------------------------------
 * Clinical triage engine combining objective rPPG autonomic measures with a
 * short, optional patient check-in. This is a decision-support demo, not a
 * diagnostic device.
 */

export type TriageTier = 'urgent' | 'elevated' | 'routine'

export interface PhysioMetrics {
  hr: number
  hrvRmssd: number
  respiratoryRate: number
  sqi: number
}

export interface CheckIn {
  primaryReason: string
  distress: number // 1..5
  sleepQuality: 'poor' | 'fair' | 'good'
}

export interface TriageResult {
  tier: TriageTier
  badge: string
  label: string
  color: 'rose' | 'amber' | 'teal'
  priorityScore: number
  reasons: string[]
  riskFlags: string[]
  clinicalNote: string
  metrics: PhysioMetrics
  checkIn: CheckIn
}

/** Rule-based tier assignment. Higher score = higher acuity. */
export function classifyTriage(metrics: PhysioMetrics, checkIn: CheckIn): TriageResult {
  const reasons: string[] = []
  const riskFlags: string[] = []
  let score = 0

  const hrHigh = metrics.hr > 105
  const hrvLow = metrics.hrvRmssd < 25
  const rrHigh = metrics.respiratoryRate > 22
  const distressHigh = checkIn.distress >= 4

  if (hrHigh && hrvLow) {
    score += 100
    reasons.push('HR > 105 BPM with RMSSD < 25 ms — sympathetic dominance / reduced vagal tone.')
    riskFlags.push('Autonomic hyperarousal', 'Acute panic / anxiety risk', 'Stimulant or medication side-effect risk')
  } else if (hrHigh) {
    score += 62
    reasons.push('Elevated heart rate (> 105 BPM) during intake.')
    riskFlags.push('Tachycardic arousal')
  }

  if (hrvLow) {
    score += 45
    if (!hrHigh) reasons.push('Low RMSSD (< 25 ms) suggests reduced parasympathetic recovery.')
    if (!riskFlags.includes('Reduced vagal tone')) riskFlags.push('Reduced vagal tone')
  }

  if (rrHigh) {
    score += 38
    reasons.push('Respiratory rate > 22/min — possible hyperventilatory pattern.')
    if (!riskFlags.includes('Tachypnoea')) riskFlags.push('Tachypnoea')
  }

  if (rrHigh && distressHigh) {
    score += 35
    reasons.push('High subjective distress (≥ 4/5) combined with rapid breathing.')
    riskFlags.push('Acute distress')
  }

  if (metrics.hr >= 90 && metrics.hr <= 105) {
    score += 25
    reasons.push('Mild tachycardia (90–105 BPM).')
  }
  if (metrics.hrvRmssd >= 25 && metrics.hrvRmssd <= 40) {
    score += 18
    reasons.push('Moderately reduced HRV (25–40 ms).')
  }
  if (metrics.hr >= 60 && metrics.hr <= 90 && metrics.hrvRmssd > 40) {
    score += 2
    reasons.push('Heart rate and HRV within expected resting baseline.')
  }

  if (checkIn.distress >= 4) score += 25
  else if (checkIn.distress === 3) score += 10
  if (checkIn.sleepQuality === 'poor') score += 12
  else if (checkIn.sleepQuality === 'fair') score += 5

  const urgent = hrHigh && hrvLow ? true : score >= 85
  const elevated = !urgent && (score >= 23 || (metrics.hr >= 90 && metrics.hr <= 105) || (metrics.hrvRmssd >= 25 && metrics.hrvRmssd <= 40))
  const tier: TriageTier = urgent ? 'urgent' : elevated ? 'elevated' : 'routine'

  const labels: Record<TriageTier, { badge: string; label: string; color: TriageResult['color'] }> = {
    urgent: {
      badge: 'P1 · PRIORITY PSYCHIATRIC',
      label: 'Urgent Review',
      color: 'rose',
    },
    elevated: {
      badge: 'P2 · ELEVATED STRESS',
      label: 'Moderate Priority',
      color: 'amber',
    },
    routine: {
      badge: 'P3 · ROUTINE BASELINE',
      label: 'Routine',
      color: 'teal',
    },
  }

  const note = buildClinicalNote(tier, metrics, checkIn)

  return {
    tier,
    badge: labels[tier].badge,
    label: labels[tier].label,
    color: labels[tier].color,
    priorityScore: Math.min(100, score),
    reasons,
    riskFlags,
    clinicalNote: note,
    metrics,
    checkIn,
  }
}

function buildClinicalNote(tier: TriageTier, m: PhysioMetrics, c: CheckIn): string {
  const prefix =
    tier === 'urgent'
      ? 'Objective autonomic hyperarousal detected during intake; recommend prioritizing psychiatric triage.'
      : tier === 'elevated'
        ? 'Mild sympathetic activation noted during intake; clinician review advised within the routine session window.'
        : 'Resting autonomic measures within expected baseline; suitable for standard consultation flow.'

  const parts = [
    `HR ${Math.round(m.hr)} BPM`,
    `RMSSD ${Math.round(m.hrvRmssd)} ms`,
    `RR ${Math.round(m.respiratoryRate)}/min`,
    `SQI ${Math.round(m.sqi)}%`,
  ]
  const subjective = `Patient reports "${c.primaryReason || 'general consultation'}" (distress ${c.distress}/5, sleep ${c.sleepQuality}).`

  return `${prefix} ${parts.join(', ')}. ${subjective}`
}

export const DEFAULT_CHECK_IN: CheckIn = {
  primaryReason: 'Anxiety / stress',
  distress: 3,
  sleepQuality: 'fair',
}

/** Mock intake queue used by the coordinator dashboard. */
export interface QueuePatient {
  id: string
  name: string
  initials: string
  reason: string
  waitMinutes: number
  tier: TriageTier
  score: number
  source: 'rPPG scan' | 'manual'
}

export const MOCK_QUEUE: QueuePatient[] = [
  {
    id: 'EK-2041',
    name: 'Maya Lin',
    initials: 'ML',
    reason: 'Panic symptoms',
    waitMinutes: 4,
    tier: 'urgent',
    score: 94,
    source: 'rPPG scan',
  },
  {
    id: 'EK-2042',
    name: 'David Miller',
    initials: 'DM',
    reason: 'Medication review',
    waitMinutes: 11,
    tier: 'elevated',
    score: 58,
    source: 'rPPG scan',
  },
  {
    id: 'EK-2043',
    name: 'Sarah Jenkins',
    initials: 'SJ',
    reason: 'Sleep concerns',
    waitMinutes: 18,
    tier: 'routine',
    score: 21,
    source: 'manual',
  },
  {
    id: 'EK-2044',
    name: 'Marcus Vance',
    initials: 'MV',
    reason: 'Follow-up',
    waitMinutes: 25,
    tier: 'routine',
    score: 12,
    source: 'rPPG scan',
  },
]

export function sortedQueue(current: QueuePatient): QueuePatient[] {
  return [current, ...MOCK_QUEUE].sort((a, b) => b.score - a.score)
}
