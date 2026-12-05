// Mindscope (fork addition, see FORK_CHANGES.md): a live view of the
// assistant's thinking. Polls GET /v1/mindscope for Tempo's mode, Compass
// goals, Hindsight memories, recent mind events and the concept graph.
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Brain, Compass as CompassIcon, Database, Network, Activity } from 'lucide-react';
import { apiFetch } from '../../lib/api';

export interface MindEvent {
  kind: string;
  ts: number;
  [key: string]: unknown;
}

interface Goal {
  id: number;
  text: string;
  priority: string;
  note: string;
}

interface MemoryItem {
  id: number;
  kind: string;
  text: string;
  importance: number;
  pinned: boolean;
}

interface GraphData {
  nodes: { id: string; name: string; type: string }[];
  edges: { source: string; target: string; relation: string }[];
}

export interface MindscopeSnapshot {
  tempo: { mode: string; reason: string; episodes_pending: number } | null;
  compass: {
    coherence: string;
    tension: string;
    narrative: string;
    open_goals: Goal[];
  } | null;
  memory: {
    counts: Record<string, number>;
    untrusted: number;
    top: MemoryItem[];
  } | null;
  graph: GraphData | null;
  events: MindEvent[];
}

const MODE_COLORS: Record<string, string> = {
  focus: 'var(--color-accent)',
  calm: 'var(--color-success)',
  rest: 'var(--color-accent-purple)',
};

const KIND_COLORS: Record<string, string> = {
  recall: 'var(--color-success)',
  council: 'var(--color-warning)',
  nightshift: 'var(--color-accent-purple)',
  tempo: 'var(--color-accent)',
  compass: 'var(--color-error)',
  pricewatch: 'var(--color-success)',
};

export async function fetchMindscope(limit = 50): Promise<MindscopeSnapshot> {
  const res = await apiFetch(`/v1/mindscope?limit=${limit}`);
  if (!res.ok) throw new Error(`Failed: ${res.status}`);
  return res.json();
}

export function describeEvent(e: MindEvent): string {
  switch (e.kind) {
    case 'recall': {
      const hits = (e.hits as unknown[] | undefined)?.length ?? 0;
      return `Recalled ${hits} memor${hits === 1 ? 'y' : 'ies'} for "${String(e.query ?? '')}"`;
    }
    case 'council':
      return `${String(e.stage ?? '').replace(/^./, (c) => c.toUpperCase())}: ${String(e.text ?? '').slice(0, 140)}`;
    case 'nightshift':
      return e.directive
        ? `Consolidated ${String(e.consolidated ?? 0)} episodes into: ${String(e.directive)}`
        : `Consolidated ${String(e.consolidated ?? 0)} episodes, pruned ${String(e.pruned ?? 0)}`;
    case 'tempo':
      return `Mode ${String(e.from)} → ${String(e.to)}`;
    case 'compass': {
      const goal = e.goal as Goal | undefined;
      if (goal) return `${String(e.action).replace('_', ' ')}: ${goal.text}`;
      return String(e.action ?? 'update').replace('_', ' ');
    }
    case 'pricewatch':
      return `Price alert: ${String(e.name ?? '')} now ${String(e.currency ?? '')} ${String(e.price ?? '')} (target ${String(e.target_price ?? '')})`;
    default:
      return e.kind;
  }
}

function Badge({ label, color }: { label: string; color: string }) {
  return (
    <span
      className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-medium"
      style={{ background: `color-mix(in srgb, ${color} 15%, transparent)`, color }}
    >
      <span className="w-1.5 h-1.5 rounded-full" style={{ background: color }} />
      {label}
    </span>
  );
}

function Section({ icon: Icon, title, children }: {
  icon: typeof Brain;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="hud-panel p-4 min-w-0">
      <h3 className="hud-label flex items-center gap-2 mb-3">
        <Icon size={12} style={{ color: 'var(--color-accent)' }} />
        {title}
      </h3>
      {children}
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return <p className="text-xs" style={{ color: 'var(--color-text-tertiary)' }}>{text}</p>;
}

function ConceptGraph({ graph }: { graph: GraphData }) {
  const size = 280;
  const layout = useMemo(() => {
    const r = size / 2 - 28;
    const pos: Record<string, { x: number; y: number }> = {};
    graph.nodes.forEach((n, i) => {
      const a = (2 * Math.PI * i) / Math.max(1, graph.nodes.length) - Math.PI / 2;
      pos[n.id] = { x: size / 2 + r * Math.cos(a), y: size / 2 + r * Math.sin(a) };
    });
    return pos;
  }, [graph]);
  if (graph.nodes.length === 0) return <Empty text="No concepts yet." />;
  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[320px] mx-auto" role="img" aria-label="Concept graph">
      {graph.edges.map((e, i) => {
        const s = layout[e.source];
        const t = layout[e.target];
        if (!s || !t) return null;
        return (
          <line key={i} x1={s.x} y1={s.y} x2={t.x} y2={t.y}
            stroke="var(--color-border)" strokeWidth={1}>
            <title>{e.relation}</title>
          </line>
        );
      })}
      {graph.nodes.map((n) => {
        const p = layout[n.id];
        return (
          <g key={n.id}>
            <circle cx={p.x} cy={p.y} r={4} fill="var(--color-accent)" />
            <text x={p.x} y={p.y - 7} textAnchor="middle" fontSize={8}
              fill="var(--color-text-secondary)">
              {n.name.slice(0, 18)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function Mindscope({ pollMs = 3000 }: { pollMs?: number }) {
  const [snap, setSnap] = useState<MindscopeSnapshot | null>(null);
  const [error, setError] = useState(false);

  const load = useCallback(async () => {
    try {
      setSnap(await fetchMindscope());
      setError(false);
    } catch {
      setError(true);
    }
  }, []);

  useEffect(() => {
    load();
    const id = setInterval(load, pollMs);
    return () => clearInterval(id);
  }, [load, pollMs]);

  const mode = snap?.tempo?.mode ?? 'unknown';

  return (
    <div className="mt-4">
      <header className="flex items-center gap-3 mb-3">
        <Brain size={14} style={{ color: 'var(--color-accent)' }} />
        <h2 className="text-sm font-semibold" style={{ color: 'var(--color-text)' }}>Mindscope</h2>
        {snap?.tempo && (
          <span title={snap.tempo.reason}>
            <Badge label={mode} color={MODE_COLORS[mode] ?? 'var(--color-text-tertiary)'} />
          </span>
        )}
        {snap?.tempo && (
          <span className="text-xs" style={{ color: 'var(--color-text-tertiary)' }}>
            {snap.tempo.reason}
          </span>
        )}
        {error && (
          <span className="text-xs" style={{ color: 'var(--color-error)' }}>Mindscope unavailable</span>
        )}
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Section icon={Activity} title="Live thoughts">
          {snap && snap.events.length > 0 ? (
            <ul className="space-y-2 max-h-72 overflow-y-auto">
              {snap.events.map((e, i) => (
                <li key={`${e.ts}-${i}`} className="flex items-start gap-2 text-xs">
                  <Badge label={e.kind} color={KIND_COLORS[e.kind] ?? 'var(--color-text-tertiary)'} />
                  <span className="min-w-0 break-words" style={{ color: 'var(--color-text-secondary)' }}>
                    {describeEvent(e)}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <Empty text="Nothing yet. Recall, Council, Nightshift and goal changes appear here." />
          )}
        </Section>

        <Section icon={CompassIcon} title="Compass">
          {snap?.compass ? (
            <div className="space-y-3 text-xs">
              <div className="flex gap-2">
                <Badge label={snap.compass.coherence} color={snap.compass.coherence === 'clear' ? 'var(--color-success)' : 'var(--color-warning)'} />
                <Badge label={`tension ${snap.compass.tension}`} color="var(--color-text-tertiary)" />
              </div>
              {snap.compass.open_goals.length > 0 ? (
                <ul className="space-y-1.5">
                  {snap.compass.open_goals.map((g) => (
                    <li key={g.id} style={{ color: 'var(--color-text)' }}>
                      <span className="hud-label mr-1">{g.priority}</span>
                      {g.text}
                      {g.note && (
                        <div style={{ color: 'var(--color-text-tertiary)' }}>{g.note}</div>
                      )}
                    </li>
                  ))}
                </ul>
              ) : (
                <Empty text="No open goals." />
              )}
              {snap.compass.narrative && (
                <p className="whitespace-pre-line" style={{ color: 'var(--color-text-secondary)' }}>
                  {snap.compass.narrative}
                </p>
              )}
            </div>
          ) : (
            <Empty text="Compass isn't in use yet." />
          )}
        </Section>

        <Section icon={Database} title="Hindsight memory">
          {snap?.memory ? (
            <div className="space-y-2 text-xs">
              <div className="flex flex-wrap gap-2">
                {Object.entries(snap.memory.counts).map(([k, n]) => (
                  <Badge key={k} label={`${k.toLowerCase()} ${n}`} color="var(--color-accent)" />
                ))}
                {snap.memory.untrusted > 0 && (
                  <Badge label={`quarantined ${snap.memory.untrusted}`} color="var(--color-error)" />
                )}
              </div>
              <ul className="space-y-1 max-h-48 overflow-y-auto">
                {snap.memory.top.map((m) => (
                  <li key={m.id} style={{ color: 'var(--color-text-secondary)' }}>
                    <span className="hud-label mr-1">{m.kind.toLowerCase()}</span>
                    {m.pinned ? '📌 ' : ''}
                    {m.text}
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <Empty text='Set [memory] backend = "hindsight" to see memories here.' />
          )}
        </Section>

        <Section icon={Network} title="Concept graph">
          {snap?.graph ? <ConceptGraph graph={snap.graph} /> : <Empty text="No knowledge graph yet." />}
        </Section>
      </div>
    </div>
  );
}
