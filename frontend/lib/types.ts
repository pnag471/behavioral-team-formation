// ---------------------------------------------------------------------------
// Backend model mirrors — keep in sync with backend/app/models.py
// ---------------------------------------------------------------------------

export interface CompetenceSignature {
  skills: string[]
  roles: string[]
  experience_level: string
}

export interface WorkRhythmSignature {
  planning_style: string
  communication_style: string
  execution_style: string
  availability: string[]
}

export interface CollaborationSignature {
  conflict_style: string
  leadership_style: string
  accountability: string
  help_seeking: string
}

export interface MotivationLayer {
  interests: string[]
  learning_goals: string[]
}

export interface ConfidenceLayer {
  confidence_score: number
}

export interface Student {
  id: string
  name: string
  competence_signature: CompetenceSignature
  work_rhythm_signature: WorkRhythmSignature
  collaboration_signature: CollaborationSignature
  motivation_layer: MotivationLayer
  confidence_layer: ConfidenceLayer
}

// Assessment

export interface ScenarioOption {
  id: string
  label: string
}

export interface Scenario {
  id: string
  title: string
  description: string
  options: ScenarioOption[]
}

export interface AssessmentResponse {
  scenario_id: string
  option_id: string
  response_text: string
}

export interface AssessmentRequest {
  student_name: string
  student_id?: string
  responses: AssessmentResponse[]
}

export interface BehavioralSignature {
  planning_style: string
  communication_style: string
  execution_style: string
  conflict_style: string
  leadership_style: string
  accountability: string
  help_seeking: string
  confidence_score: number
}

export interface AssessmentResult {
  student_id: string
  signature: BehavioralSignature
}

// Teams

export interface TeamMember {
  student_id: string
  name: string
  roles: string[]
  experience_level: string
}

export interface TeamScoreBreakdown {
  skill_coverage: number
  behavioral_compat: number
  availability_overlap: number
  conflict_risk: number
  match_confidence: number
  total: number
}

export interface TeamNorm {
  category: string
  norm: string
}

export interface Team {
  id: string
  members: TeamMember[]
  score_breakdown: TeamScoreBreakdown
  team_norms: TeamNorm[]
}

export interface TeamGenerationRequest {
  team_size: number
  formation_mode: 'behavioral' | 'skill' | 'random'
  // 'behavior_only' (the paper's configuration) hides skills, availability and
  // interests from placement entirely; 'legacy' uses the weighted objective.
  profile?: 'behavior_only' | 'legacy'
  weights: {
    skill_coverage: number
    behavioral_compat: number
    availability_overlap: number
    shared_interests: number
  }
}

export interface ComparisonResult {
  mode: 'behavioral' | 'skill' | 'random'
  teams: Team[]
  avg_behavioral_compat: number
  avg_skill_coverage: number
  avg_confidence: number
  avf_conflict_risk: number
}

export interface TeamExplanation {
  team_id: string
  compatibility_score: number
  match_confidence: number
  strengths: string[]
  risks: string[]
  explanation: string
  team_norms: TeamNorm[]
  // Always 'deterministic_template': no language model writes the explanation.
  generated_by: string
  floor: FloorStatus[]
  trait_mix: { dimension: string; counts: { label: string; count: number }[] }[]
  norms_note: string
}

// Floor + evidence (GET /teams/{id}/evidence). Deterministic and model-free.

export type FloorState = 'holds' | 'holds_vacuously' | 'unknown' | 'violated'

export interface FloorStatus {
  dimension: string
  policy: string
  max_low_members: number
  low_level: string
  status: FloorState
  members: { student_id: string; name: string; label: string }[]
  low_members: string[]
  unknown_members: string[]
  summary: string
}

export interface EvidenceQuote {
  dimension: string
  indicator: string
  polarity: 'supporting' | 'contradicting'
  strength: 'weak' | 'medium' | 'strong'
  quote: string
  quote_start: number | null
}

export interface MemberEvidence {
  student_id: string
  name: string
  evidence_available: boolean
  session_id: string | null
  run_id: string | null
  traits: { dimension: string; label: string; evidence: EvidenceQuote[] }[]
}

export interface TeamEvidence {
  team_id: string
  generated_by: string
  formation: { formation_run_id: string; formation_mode: string; profile: string; floor_policy: string } | null
  floor: FloorStatus[]
  members: MemberEvidence[]
  note: string
}

// Model-off re-score (POST /teams/rescore)

export interface RescoreResult {
  model_calls: number
  formation_run_id: string
  profile: string
  floor_policy: string
  students_total: number
  students_rescored: number
  profiles_identical: number
  teams_identical: boolean
  stored_teams: string[][]
  rescored_teams: string[][]
  students: {
    student_id: string
    name: string
    rescored: boolean
    reason?: string
    run_id?: string
    profile_identical?: boolean
    labels_identical?: boolean
    label_differences?: Record<string, { stored: string; rescored: string }>
  }[]
  method: string
}

// Radar

export interface MemberRadarData {
  student_id: string
  name: string
  values: number[]
  // Axes with no evidence, drawn at the midpoint rather than as a measurement.
  unknown_axes: string[]
}

export interface RadarData {
  labels: string[]
  values: number[]
  members_radar: MemberRadarData[]
}
