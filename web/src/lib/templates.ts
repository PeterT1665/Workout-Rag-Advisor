// The quick templates offered under "Use a template" when building a session (Peter 1/12): the common gym and football sessions,
// each one a normal session that opens in the builder as a copy to tailor. Order is the order shown.
export const GYM_TEMPLATES = ['gym-upper-core', 'gym-lower-legs', 'gym-push', 'gym-pull', 'recovery-hips', 'gym-upper-power', 'gym-explosive-lower', 'gym-core-prevention']
export const FOOTBALL_TEMPLATES = ['fb-touches', 'fb-dribbling', 'fb-finishing', 'fb-sprints-cod', 'fb-winger-session', 'fb-striker-session', 'fb-defender-session']
// What each one is called on its card (the sessions keep their longer planner names).
export const TEMPLATE_NAMES: Record<string, string> = {
  'gym-upper-core': 'Upper body', 'gym-lower-legs': 'Lower body: legs', 'gym-push': 'Push: chest, triceps, shoulders', 'gym-pull': 'Pull: back, biceps, shoulders',
  'recovery-hips': 'Recovery', 'gym-upper-power': 'Explosive upper', 'gym-explosive-lower': 'Explosive lower', 'gym-core-prevention': 'Core and injury prevention',
  'fb-touches': 'Touches', 'fb-dribbling': 'Dribbling', 'fb-finishing': 'Finishing', 'fb-sprints-cod': 'Sprints & change of direction',
  'fb-winger-session': 'Winger', 'fb-striker-session': 'Striker', 'fb-defender-session': 'Defender',
}
