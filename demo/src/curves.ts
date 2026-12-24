// Curved lines between the cards of a money-flow picture

/** S-curve that leaves and arrives level; points almost above each other get a bow to the side of `bow` instead. */
export function curve(x1: number, y1: number, x2: number, y2: number, bow = 1): string {
  if (Math.abs(x2 - x1) < 60) return `M${x1},${y1}C${x1 + bow * 60},${y1} ${x2 + bow * 60},${y2} ${x2},${y2}`
  const mid = (x1 + x2) / 2
  return `M${x1},${y1}C${mid},${y1} ${mid},${y2} ${x2},${y2}`
}

/** Point at share t (0 to 1) of an S-curve drawn by `curve`. */
export function onCurve(x1: number, y1: number, x2: number, y2: number, t: number): [number, number] {
  const s = 1 - t, mid = (x1 + x2) / 2
  return [s ** 3 * x1 + 3 * s * t * mid + t ** 3 * x2, y1 + (y2 - y1) * t * t * (3 - 2 * t)]
}
