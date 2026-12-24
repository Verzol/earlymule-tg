// Lucide glyphs used inside SVG diagrams, where the arc-icon element cannot go. Do not import a glyph that the sidebar
// uses: the dev server then leaves that sidebar icon empty
import activity from '@arclux/arc-ui-icons/lucide/activity'
import arrowLeftRight from '@arclux/arc-ui-icons/lucide/arrow-left-right'
import bellRing from '@arclux/arc-ui-icons/lucide/bell-ring'
import binary from '@arclux/arc-ui-icons/lucide/binary'
import blocks from '@arclux/arc-ui-icons/lucide/blocks'
import brainCircuit from '@arclux/arc-ui-icons/lucide/brain-circuit'
import calendar from '@arclux/arc-ui-icons/lucide/calendar-days'
import gauge from '@arclux/arc-ui-icons/lucide/gauge'
import history from '@arclux/arc-ui-icons/lucide/history'
import key from '@arclux/arc-ui-icons/lucide/key-round'
import landmark from '@arclux/arc-ui-icons/lucide/landmark'
import layers from '@arclux/arc-ui-icons/lucide/layers'
import link from '@arclux/arc-ui-icons/lucide/link'
import logOut from '@arclux/arc-ui-icons/lucide/log-out'
import notebook from '@arclux/arc-ui-icons/lucide/notebook'
import network from '@arclux/arc-ui-icons/lucide/network'
import person from '@arclux/arc-ui-icons/lucide/user-round'
import repeat from '@arclux/arc-ui-icons/lucide/repeat'
import scale from '@arclux/arc-ui-icons/lucide/scale'
import scanEye from '@arclux/arc-ui-icons/lucide/scan-eye'
import sliders from '@arclux/arc-ui-icons/lucide/sliders-horizontal'
import target from '@arclux/arc-ui-icons/lucide/target'
import user from '@arclux/arc-ui-icons/lucide/user-round-cog'
import waypoints from '@arclux/arc-ui-icons/lucide/waypoints'

export const GLYPHS = {
  activity, arrowLeftRight, bellRing, binary, blocks, brainCircuit, calendar, gauge, history, key, landmark,
  layers, link, logOut, network, notebook, person, repeat, scale, scanEye, sliders, target, user, waypoints,
}
export type Glyph = keyof typeof GLYPHS
