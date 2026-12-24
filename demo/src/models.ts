// Block diagrams and explanations of the pipeline and of every model (thesis chapter 4, docs/evaluation_protocol.md, configs/)
import type { DiagramEdge, DiagramNode } from './components/NodeDiagram'
import type { Glyph } from './icons'

export type Detail = { title: string; text: string; tex?: string[]; facts?: [string, string][] }
export type Diagram = { nodes: DiagramNode[]; edges: DiagramEdge[]; width: number; height: number; details: Record<string, Detail>; start: string }

export const PIPELINE: Diagram = {
  width: 1240, height: 282, start: 'truth',
  nodes: [
    { id: 'sim', x: 10, y: 59, w: 165, label: 'Simulated bank', sub: 'AMLSim, 720 days', icon: 'landmark' },
    { id: 'tx', x: 236, y: 59, w: 178, label: 'Transfers', sub: 'who paid whom, when', icon: 'arrowLeftRight' },
    { id: 'features', x: 474, y: 14, w: 178, label: 'Behaviour features', sub: '72 per account and day', icon: 'activity' },
    { id: 'graph', x: 474, y: 104, w: 178, label: 'Transfer graph', sub: 'up to the scoring day', icon: 'waypoints' },
    { id: 'truth', x: 474, y: 212, w: 178, label: 'Ground truth', sub: 'who, when, which case', icon: 'key', tone: 'truth' },
    { id: 'models', x: 719, y: 45, core: true, label: 'Models', sub: 'one score per account' },
    { id: 'alerts', x: 870, y: 59, w: 160, label: 'Daily alerts', sub: '10 new accounts', icon: 'bellRing' },
    { id: 'eval', x: 1086, y: 59, w: 144, label: 'Evaluation', sub: 'was it in time?', icon: 'target' },
  ],
  edges: [['sim', 'tx'], ['tx', 'features'], ['tx', 'graph'], ['features', 'models'], ['graph', 'models'], ['models', 'alerts'], ['alerts', 'eval'],
          ['sim', 'truth', { truth: true, route: 'drop' }], ['truth', 'models', { truth: true }], ['truth', 'eval', { truth: true, route: 'run' }]],
  details: {
    sim: { title: 'Simulated bank', text: 'AMLSim generates normal customers and laundering cases. The fork used here adds layered mule patterns, legitimate accounts that look like mules, and a log of the true milestones.',
      facts: [['In', 'account and pattern settings, one random seed per bank'], ['Out', '96,344 accounts, 1,789,235 transfers, 500 cases'], ['Code', 'AMLSim/']] },
    tx: { title: 'Transfers', text: 'Models may read the sender, the receiver, the amount and the day, plus the opening deposit. The columns that mark illicit transfers cannot be loaded by the feature code.',
      facts: [['In', 'the transaction log of the simulator'], ['Out', 'transfers in day order'], ['Code', 'src/earlymule/data/amlsim.py, leakage.py']] },
    features: { title: 'Behaviour features', text: '13 families over the last 1, 7 and 30 days: activity, partners, new partners, money passed on, how long money stays, two-step flows and others. Every window ends on the scoring day.',
      facts: [['In', 'transfers up to day t'], ['Out', '72 numbers per account and day'], ['Code', 'src/earlymule/features/point_in_time.py']] },
    graph: { title: 'Transfer graph', text: 'Accounts are nodes and transfers are edges with a day and an amount. TGN reads the whole history as a stream. GraphSAGE, STA-GT and DyGFormer read the last 30 days.',
      facts: [['In', 'transfers up to day t'], ['Out', 'an event stream, or one graph per day'], ['Code', 'src/earlymule/data/export_events.py']] },
    models: { title: 'Models', text: 'All models get the same days, accounts, labels and features, so a difference comes from the model. Training labels come from the training days; the validation days decide when to stop.',
      facts: [['In', 'features, graph, training labels'], ['Out', 'a score for about 15,000 accounts every day'], ['Code', 'src/earlymule/models/']] },
    alerts: { title: 'Daily alerts', text: 'The 10 highest accounts outside their 30-day rest are alerted. Ties are broken the same way for every model.',
      facts: [['In', 'scores of the day'], ['Out', '1,800 alerts over 180 test days'], ['Code', 'src/earlymule/evaluation/early_detection.py']] },
    eval: { title: 'Evaluation', text: 'Each alert is compared with the true milestones: did it fall after the dirty money arrived and before it left? Intervals resample whole laundering cases.',
      facts: [['In', 'alerts, ground truth'], ['Out', 'share of mules caught in time, with intervals'], ['Code', 'src/earlymule/evaluation/uncertainty.py, confirmatory.py']] },
    truth: { title: 'Ground truth', text: 'The true role and milestones of every case member. The dashed lines are its only two uses: labels for training, and scoring the result. No line goes from here to the features or the graph.',
      facts: [['In', 'the case files of the simulator'], ['Out', '942 mules with first inflow, first outflow and end of case'], ['Code', 'src/earlymule/data/ground_truth.py']] },
  },
}

const HEAD: Detail = { title: 'Account head', text: 'A two-layer network that reads the graph embedding, the opening deposit and the 72 features, and returns the suspicion score. The graph models share this head, so they differ only in how they read the graph.',
  tex: [String.raw`s(v,t) = f_{\text{head}}\bigl([\,h_v(t)\,;\,b_v\,;\,x_v(t)\,]\bigr)`] }
const FEATURES: Detail = { title: '72 features', text: 'The same behaviour features for every model. For the neural models they are put on a log scale, scaled with training days only, and missing values get a flag.' }
const SCORE: Detail = { title: 'Score', text: 'One number per account at the end of the day. Only the order matters: the 10 highest become alerts.' }
const WINDOW: Detail = { title: 'Transfers of the last 30 days', text: 'One graph per scoring day, built when needed. An edge joins a sender and a receiver. Nothing before the window is seen by the graph part.' }

type Block = { id: string; label: string; sub: string; icon: Glyph; detail: Detail }
// A model whose graph part is one chain of blocks: transfers, blocks, then the shared head next to the features
function chain(blocks: Block[], first: Omit<Block, 'id'>): Diagram {
  // Equal gaps between the first card, the blocks, the core and the score
  const gap = (1220 - 170 - 180 * blocks.length - 84 - 130) / (blocks.length + 2)
  const nodes: DiagramNode[] = [
    { id: 'in', x: 10, y: 14, label: first.label, sub: first.sub, icon: first.icon },
    ...blocks.map((b, i) => ({ id: b.id, x: 180 + gap + (180 + gap) * i, y: 14, w: 180, label: b.label, sub: b.sub, icon: b.icon })),
    { id: 'features', x: 10, y: 150, label: '72 features', sub: 'and the deposit', icon: 'activity' },
    { id: 'head', x: 1100 - gap - 84, y: 68, core: true, label: 'Account head', sub: 'two layers' },
    { id: 'score', x: 1100, y: 82, w: 130, label: 'Score', icon: 'gauge' },
  ]
  const line = ['in', ...blocks.map((b) => b.id), 'head', 'score']
  return {
    nodes, width: 1240, height: 218, start: blocks[0].id,
    edges: [...line.slice(1).map((b, i): DiagramEdge => [line[i], b]), ['features', 'head', { route: 'run' }]],
    details: { in: first.detail, features: FEATURES, head: HEAD, score: SCORE, ...Object.fromEntries(blocks.map((b) => [b.id, b.detail])) },
  }
}

export type ModelView = { key: string; name: string; past: string; summary: string; diagram: Diagram }
const TGN_BLOCKS: Block[] = [
  { id: 'memory', label: 'Account memory', sub: '100 numbers each', icon: 'notebook', detail: { title: 'Account memory', text: 'Every account keeps a memory that a gated recurrent unit updates after each day on which it sends or receives. The transfers of one day enter together, because their order within the day is not known.',
    tex: [String.raw`m_v \leftarrow \mathrm{GRU}\bigl(m_v,\ \overline{\mathrm{msg}}_v(t)\bigr) \in \mathbb{R}^{100}`] } },
  { id: 'attention', label: 'Graph attention', sub: '10 latest partners', icon: 'scanEye', detail: { title: 'Graph attention', text: 'The embedding combines the memory of the account with the memories of its 10 latest partners, weighted by attention with two heads. Amounts and the time since each transfer are part of the weighting.',
    tex: [String.raw`h_v(t) = \mathrm{Attn}\bigl(m_v,\ \{m_u : u \in \mathcal{N}_{10}(v,t)\}\bigr)`] } },
]
const STREAM: Omit<Block, 'id'> = { label: 'All transfers', sub: 'day 0 to day t', icon: 'arrowLeftRight', detail: { title: 'All transfers up to day t', text: 'TGN reads the full history as a stream, one day at a time. For each day it first tries to predict the transfers, then adds them to the memory, then scores the accounts.' } }

export const MODEL_VIEWS: ModelView[] = [
  {
    key: 'emtg', name: 'EarlyMule-TG', past: 'whole history, and 1, 7 and 30 days',
    summary: 'The proposed model. It adds two parts to TGN with features (orange): what role the account plays in each window, and how that role is changing.',
    diagram: {
      width: 1140, height: 346, start: 'transition',
      nodes: [
        { id: 'in', x: 10, y: 14, label: 'All transfers', sub: 'day 0 to day t', icon: 'arrowLeftRight' },
        { id: 'memory', x: 245, y: 14, w: 180, label: 'Account memory', sub: '100 numbers each', icon: 'notebook' },
        { id: 'attention', x: 490, y: 14, w: 180, label: 'Graph attention', sub: '10 latest partners', icon: 'scanEye' },
        { id: 'features', x: 10, y: 160, label: '72 features', sub: 'split by window', icon: 'activity' },
        { id: 'w1', x: 245, y: 100, w: 180, h: 44, label: 'Role, 1 day', icon: 'calendar', tone: 'role' },
        { id: 'w7', x: 245, y: 158, w: 180, h: 44, label: 'Role, 7 days', icon: 'calendar', tone: 'role' },
        { id: 'w30', x: 245, y: 216, w: 180, h: 44, label: 'Role, 30 days', icon: 'calendar', tone: 'role' },
        { id: 'role', x: 490, y: 108, w: 180, label: 'Role', sub: 'weighted over windows', icon: 'user', tone: 'role' },
        { id: 'transition', x: 490, y: 200, w: 180, label: 'Role transition', sub: 'change over windows', icon: 'repeat', tone: 'role' },
        { id: 'rest', x: 245, y: 280, w: 180, label: 'Other inputs', sub: 'deposit, recency, ratios', icon: 'sliders' },
        { id: 'head', x: 810, y: 114, core: true, label: 'Account head', sub: 'two layers' },
        { id: 'score', x: 1000, y: 128, w: 130, label: 'Score', icon: 'gauge' },
      ],
      edges: [['in', 'memory'], ['memory', 'attention'], ['attention', 'head'], ['features', 'w1'], ['features', 'w7'], ['features', 'w30'],
              ['features', 'rest'], ['w1', 'role'], ['w7', 'role'], ['w30', 'role'], ['w1', 'transition'], ['w7', 'transition'],
              ['w30', 'transition'], ['role', 'transition'], ['role', 'head'], ['transition', 'head'], ['rest', 'head', { route: 'run' }], ['head', 'score']],
      details: {
        in: STREAM.detail, memory: TGN_BLOCKS[0].detail, attention: TGN_BLOCKS[1].detail, features: FEATURES, score: SCORE,
        w1: { title: 'Role in one window', text: 'The features of each window pass through their own small network and become a role vector of 32 numbers. The numbers are learned and have no meaning one by one.',
          tex: [String.raw`r^{(w)}_v(t) = \mathrm{MLP}_w\bigl(x^{(w)}_v(t)\bigr) \in \mathbb{R}^{32},\quad w \in \{1, 7, 30\}`] },
        role: { title: 'Role', text: 'One role vector per account: the weighted sum of the three windows. The weights are learned, so the model decides which window matters.',
          tex: [String.raw`r_v(t) = \sum_w \alpha_w\, r^{(w)}_v(t),\quad \alpha_w = \mathrm{softmax}_w\bigl(u^\top \tanh(W r^{(w)}_v(t))\bigr)`] },
        transition: { title: 'Role transition', text: 'The differences between windows: today against the past week, and the past week against the past month. An account that turns from receiving to passing money on shows a large difference while the long window still looks normal. It is computed from the same 72 features, so it adds a view and no new data.',
          tex: [String.raw`q_v(t) = \mathrm{MLP}\bigl([\,r_v\,;\, r^{(1)}_v - r^{(7)}_v\,;\, r^{(7)}_v - r^{(30)}_v\,]\bigr) \in \mathbb{R}^{32}`] },
        rest: { title: 'Other inputs', text: 'The opening deposit and the features that belong to no single window: ratios between windows and days since the last transfer.' },
        head: { title: 'Account head', text: 'A two-layer network reads all parts side by side. A gated mix of the parts was also tried and dropped, because it lowered the result on the validation days.',
          tex: [String.raw`s(v,t) = f_{\text{head}}\bigl([\,h_v\,;\,b_v\,;\,r_v\,;\,q_v\,;\,x^{\text{rest}}_v\,]\bigr)`] },
      },
    },
  },
  {
    key: 'lgbm', name: 'LightGBM', past: '30 days, through the features',
    summary: 'The strong baseline: decision trees on the 72 features, with no graph.',
    diagram: {
      width: 1240, height: 172, start: 'trees',
      nodes: [
        { id: 'features', x: 10, y: 38, label: '72 features', sub: 'and the deposit', icon: 'activity' },
        { id: 'trees', x: 578, y: 24, core: true, label: 'Boosted trees', sub: 'each corrects the last' },
        { id: 'score', x: 1100, y: 38, w: 130, label: 'Score', icon: 'gauge' },
      ],
      edges: [['features', 'trees'], ['trees', 'score']],
      details: { score: SCORE, features: { ...FEATURES, text: 'The behaviour features, unscaled. An extended version also reads five counterparty features: who pays the account, and how fresh those links are.' },
        trees: { title: 'Boosted trees', text: 'Up to 10,000 trees with 31 leaves and a learning rate of 0.01. Training stops when the validation days have not improved for 1,000 trees.' } },
    },
  },
  { key: 'tgn', name: 'TGN with features', past: 'whole history, as memory', summary: 'A temporal graph network with a memory per account. EarlyMule-TG is built on top of it.', diagram: chain(TGN_BLOCKS, STREAM) },
  {
    key: 'sage', name: 'GraphSAGE', past: '30 days', summary: 'The static graph baseline: it knows who paid whom in the window, but not in which order.',
    diagram: chain([
      { id: 'l1', label: 'First layer', sub: 'direct partners', icon: 'network', detail: { title: 'First layer', text: 'Each account averages the inputs of its partners, separately for those who paid it and those it paid.' } },
      { id: 'l2', label: 'Second layer', sub: 'partners of partners', icon: 'waypoints', detail: { title: 'Second layer', text: 'The same step again, so the embedding covers accounts two steps away.' } },
    ], { label: '30-day graph', sub: 'one edge per pair', icon: 'waypoints', detail: WINDOW }),
  },
  {
    key: 'stagt', name: 'STA-GT-inspired', past: '30 days', summary: 'Adapted from a published graph transformer for transaction fraud (Tian and Liu, 2024): accounts replace transactions as nodes.',
    diagram: chain([
      { id: 'rel', label: 'Three relations', sub: 'paid by, paid, shared', icon: 'link', detail: { title: 'Three relations', text: 'Accounts are linked as payer, as payee, or because they share a partner. Each relation is aggregated on its own, including how much an account differs from its neighbours.' } },
      { id: 'mix', label: 'Relation attention', sub: 'which link matters', icon: 'scale', detail: { title: 'Relation attention', text: 'Attention weighs the three relations for each account.' } },
      { id: 'tr', label: 'Transformer', sub: '32 latest partners', icon: 'brainCircuit', detail: { title: 'Transformer', text: 'A Transformer layer with four heads reads the account next to its 32 most recent partners.' } },
    ], { label: '30-day graph', sub: 'with transfer times', icon: 'history', detail: WINDOW }),
  },
  {
    key: 'dyg', name: 'DyGFormer', past: 'latest 32 transfers in 30 days', summary: 'A published model (Yu et al., 2023) that reads the latest transfers of an account as a sequence.',
    diagram: chain([
      { id: 'enc', label: 'Four encodings', sub: 'per transfer', icon: 'binary', detail: { title: 'Four encodings', text: 'Each transfer is described by its partner, its amount, how long ago it happened, and how often this partner appears in the sequence.' } },
      { id: 'patch', label: 'Patches', sub: '4 transfers each', icon: 'blocks', detail: { title: 'Patches', text: 'The sequence is cut into 8 patches of 4 transfers, which shortens what the Transformer has to read.' } },
      { id: 'tr', label: 'Transformer', sub: 'two layers', icon: 'layers', detail: { title: 'Transformer', text: 'Two Transformer layers read the patches; their average is the account embedding.' } },
    ], { label: 'Latest transfers', sub: 'up to 32', icon: 'arrowLeftRight', detail: { title: 'Latest transfers', text: 'The most recent transfers of the account inside the 30-day window, sent and received.' } }),
  },
]
