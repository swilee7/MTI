type P = [number, number];
interface Pose { head: P; lines: P[][] }

/** Position de départ (trait fin) et position d'effort (trait plein), dessinées au trait dans une grille 48 × 48. */
const POSES: Record<string, [Pose, Pose]> = {
  squat: [
    { head: [27, 7], lines: [[[27, 12], [27, 26], [27, 35], [27, 44], [32, 44]]] },
    { head: [27, 14], lines: [[[25, 19], [17, 31], [30, 32], [26, 44], [32, 44]], [[25, 21], [38, 22]]] },
  ],
  lunge: [
    { head: [23, 6], lines: [[[23, 11], [23, 26], [23, 44], [27, 44]]] },
    { head: [23, 11], lines: [[[23, 16], [23, 30], [36, 31], [36, 44], [41, 44]], [[23, 30], [18, 41], [6, 43]]] },
  ],
  pushup: [
    { head: [41, 20], lines: [[[36, 23], [6, 40]], [[36, 23], [36, 42]]] },
    { head: [42, 33], lines: [[[36, 35], [6, 40]], [[36, 35], [28, 32], [35, 42]]] },
  ],
  arm_abduction: [
    { head: [24, 7], lines: [[[24, 13], [24, 28], [20, 44]], [[24, 28], [28, 44]], [[24, 14], [18, 28]], [[24, 14], [30, 28]]] },
    { head: [24, 7], lines: [[[24, 13], [24, 28], [20, 44]], [[24, 28], [28, 44]], [[24, 14], [18, 28]], [[24, 14], [41, 11]]] },
  ],
  leg_abduction: [
    { head: [22, 7], lines: [[[22, 13], [22, 27], [19, 44]], [[22, 27], [25, 44]]] },
    { head: [22, 7], lines: [[[22, 13], [22, 27], [20, 44]], [[22, 27], [37, 39]], [[22, 14], [16, 26]], [[22, 14], [28, 26]]] },
  ],
  shoulder_extension: [
    { head: [27, 7], lines: [[[26, 13], [26, 28], [26, 44], [31, 44]], [[26, 14], [27, 29]]] },
    { head: [27, 7], lines: [[[26, 13], [26, 28], [26, 44], [31, 44]], [[26, 14], [13, 24]]] },
  ],
};

const Figure = ({ pose, width }: { pose: Pose; width: number }) => (
  <g strokeWidth={width}>
    <circle cx={pose.head[0]} cy={pose.head[1]} r="3.4" />
    {pose.lines.map((pts, i) => <polyline key={i} points={pts.map((p) => p.join(",")).join(" ")} />)}
  </g>
);

export function Pictogram({ name, className }: { name: string; className?: string }) {
  const [rest, effort] = POSES[name] ?? POSES.arm_abduction;
  return (
    <svg viewBox="0 0 48 48" className={className} fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <g opacity="0.3"><Figure pose={rest} width={1.5} /></g>
      <Figure pose={effort} width={2.75} />
    </svg>
  );
}
