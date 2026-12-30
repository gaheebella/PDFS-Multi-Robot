# """Read-only session telemetry and rendering for the recovery dashboard."""

# from collections import Counter, deque

# import pygame

# from .centralized_bfs_local_safety import bfs_risk_categories
# from .centralized_bfs_recovery import BFSNodeState
# from .robot_fsm import RecoveryNavigationPhase


# PANEL_WIDTH = 550
# PANEL_HEIGHT = 680
# TREE_LINK_COLOR = (142, 151, 164)
# REPAIRED_LINK_COLOR = (37, 99, 235)
# COMPONENT_LINK_COLOR = (159, 109, 166)
# RESTRICTIONS = (
#     ('WallRisk', 'Wall Risk'), ('LinkRisk', 'Link Risk'),
#     ('PARENT_STOP_DISTANCE', 'Parent Stop Distance'), ('UPSTREAM_BLOCKED', 'Upstream Blocked'),
#     ('INVALID_PARENT_LINK', 'Invalid Parent Link'), ('DISCONNECTED', 'Disconnected'),
#     ('BOUNDARY_AWAITING_ACK', 'Boundary Awaiting ACK'), ('NO_BOUNDARY_DIRECTION', 'No Boundary Direction'),
#     ('ARRIVED_WAITING_TREE_EXIT', 'Arrived Waiting Tree Exit'),
# )


# class RecoverySessionView:
#     """Observe confirmed states from a session without writing controller state."""

#     def __init__(self, context, target_ids, mode):
#         self.context = context
#         self.target_ids = frozenset(target_ids)
#         self.mode = mode
#         self.snapshot = None
#         self.links = {}
#         self.component_links = ()
#         self.roles = {}
#         self.last_parent = {}
#         self.highlights = {}
#         self.parent_changes = 0
#         self.recent_changes = deque()
#         self.internal_to_leaf = self.leaf_to_internal = 0
#         self.repairs = 0
#         self.active_boundary = set()
#         self.boundary_experienced = set()
#         self.activations = self.handovers = 0
#         self.approaching = set()
#         self.navigating = set()
#         self.exited = set()
#         self.arrived = set()
#         self.returned = set()
#         self.normal_labels = {}
#         self.events = deque(maxlen=10)
#         self.restrictions = {}
#         self.blocked_total = Counter()
#         self.blocked_rounds = 0
#         self.round_open = False

#     def event(self, name, detail):
#         self.events.append(f'[{name}] {detail}')

#     def observe_tree(self, snapshot, now, *, component_links=(), repaired=()):
#         if self.snapshot is snapshot:
#             return
#         self.snapshot = snapshot
#         links = {}
#         roles = {}
#         for rid in sorted(snapshot.connected_ids & self.target_ids):
#             parent = snapshot.parent_by_id[rid]
#             if parent is None:
#                 continue
#             links[rid] = parent
#             role = snapshot.node_state_by_id[rid]
#             roles[rid] = role
#             old = self.last_parent.get(rid)
#             if old is not None and old != parent:
#                 self.parent_changes += 1
#                 self.recent_changes.append(now)
#                 self.highlights[rid] = (parent, now + 1)
#                 self.event('ParentChanged', f'Robot {rid}: Parent {old} → Parent {parent}')
#             self.last_parent[rid] = parent
#             before = self.roles.get(rid)
#             if before is BFSNodeState.INTERNAL and role is BFSNodeState.LEAF:
#                 self.internal_to_leaf += 1
#                 self.event('InternalToLeaf', f'Robot {rid}')
#             elif before is BFSNodeState.LEAF and role is BFSNodeState.INTERNAL:
#                 self.leaf_to_internal += 1
#                 self.event('LeafToInternal', f'Robot {rid}')
#         self.links, self.roles = links, roles
#         self.component_links = tuple((a, b) for a, b in component_links
#                                      if a in snapshot.disconnected_ids and b in snapshot.disconnected_ids)
#         self.highlights = {rid: (parent, until) for rid, (parent, until) in self.highlights.items()
#                            if links.get(rid) == parent and now < until}
#         while self.recent_changes and now - self.recent_changes[0] >= 1:
#             self.recent_changes.popleft()
#         for rid in sorted(repaired):
#             self.repairs += 1
#             self.event('TreeRepaired', f'Robot {rid}')

#     def boundary(self, rid, active):
#         if active and rid not in self.active_boundary:
#             self.active_boundary.add(rid)
#             self.boundary_experienced.add(rid)
#             self.activations += 1
#             self.event('BoundaryActivated', f'Robot {rid}')
#         elif not active and rid in self.active_boundary:
#             self.active_boundary.remove(rid)
#             self.event('BoundaryReleased', f'Robot {rid}')

#     def handover(self, predecessor, successor):
#         self.handovers += 1
#         self.event('BoundaryHandover', f'Robot {predecessor} → Robot {successor}')

#     def tree_release(self, rid):
#         if rid not in self.exited:
#             self.exited.add(rid)
#             self.event('TreeRelease', f'Robot {rid}')

#     def junction_arrival(self, rid):
#         if rid not in self.arrived:
#             self.arrived.add(rid)
#             self.event('JunctionArrived', f'Robot {rid}')

#     def normal_return(self, rid, ledger, now):
#         if rid in ledger.arrived_ids and rid not in self.returned:
#             self.returned.add(rid)
#             self.normal_labels[rid] = now + 2
#             self.event('ReturnedToNormal', f'Robot {rid}')

#     def begin_motion(self, restrictions, approaching, navigating):
#         self.restrictions = restrictions
#         self.approaching = set(approaching)
#         self.navigating = set(navigating)
#         self.round_open = True

#     def physics_result(self, rid, result):
#         peer = result.get('lost_peer_id')
#         if peer is not None:
#             if self.links.get(rid) == peer:
#                 del self.links[rid]
#             if self.links.get(peer) == rid:
#                 del self.links[peer]
#             edge = tuple(sorted((rid, peer)))
#             self.component_links = tuple(link for link in self.component_links if link != edge)
#         if self.round_open and not result['moved']:
#             reasons = set(result['reasons'])
#             if 'WALL' in reasons:
#                 reasons.add('WallRisk')
#             if reasons & {'TREE_LINK_ALREADY_LOST', 'RADIO_LINK_ROLLBACK'}:
#                 reasons.add('LinkRisk')
#             self.restrict(rid, reasons)

#     def restrict(self, rid, reasons):
#         categories = set(reasons) | bfs_risk_categories(reasons)
#         if 'PARENT_LINK_INVALID' in categories:
#             categories.add('INVALID_PARENT_LINK')
#         matches = categories & RESTRICTION_KEYS
#         if matches:
#             self.restrictions.setdefault(rid, set()).update(matches)

#     def finish_motion(self):
#         if self.round_open:
#             self.blocked_total.update(reason for reasons in self.restrictions.values() for reason in reasons)
#             self.blocked_rounds += len(self.restrictions)
#             self.round_open = False


# RESTRICTION_KEYS = frozenset(key for key, _ in RESTRICTIONS)


# class RecoveryDashboard:
#     """Keep separately keyed views; selection is supplied by the host UI."""

#     def __init__(self):
#         self.sessions = {}

#     def view_for(self, runtime):
#         context = runtime.context
#         key = (context.anchor_id, context.root_id, context.branch_id, context.session_id)
#         if key not in self.sessions:
#             mode = 'Dynamic Spanning Tree' if runtime.uses_constraint_tree else 'Dynamic BFS'
#             self.sessions[key] = RecoverySessionView(context, runtime.target_ids, mode)
#         return self.sessions[key]

#     def retire(self, view):
#         for key, session in tuple(self.sessions.items()):
#             if session is view:
#                 del self.sessions[key]


# def draw_recovery_links(surface, view, robots_by_id, now):
#     for a, b in view.component_links:
#         if a in robots_by_id and b in robots_by_id:
#             pygame.draw.line(surface, COMPONENT_LINK_COLOR, robots_by_id[a].position, robots_by_id[b].position)
#     for child, parent in view.links.items():
#         if child not in robots_by_id or parent not in robots_by_id:
#             continue
#         marked_parent, until = view.highlights.get(child, (None, 0))
#         highlight = marked_parent == parent and now < until
#         pygame.draw.line(surface, REPAIRED_LINK_COLOR if highlight else TREE_LINK_COLOR,
#                          robots_by_id[child].position, robots_by_id[parent].position, 2 if highlight else 1)


# def draw_recovery_returns(surface, font, view, robots_by_id, now, map_width):
#     for rid, until in view.normal_labels.items():
#         if now < until and (robot := robots_by_id.get(rid)) is not None:
#             label = font.render(f'R{rid} → NORMAL', True, (22, 101, 52), (247, 250, 250))
#             rect = label.get_rect(midbottom=(round(robot.position.x), round(robot.position.y) - 6))
#             rect.x = max(0, min(rect.x, map_width - rect.width))
#             rect.top = max(0, rect.top)
#             surface.blit(label, rect)


# def draw_recovery_dashboard(surface, font, title_font, view, *, left, now, status,
#                             scope_verified, completion_verified, links_visible):
#     background, ink, muted, accent = (243, 247, 251), (27, 42, 61), (75, 93, 115), (37, 99, 235)
#     panel = pygame.Rect(left, 0, PANEL_WIDTH, surface.get_height())
#     pygame.draw.rect(surface, background, panel)
#     pygame.draw.line(surface, (213, 222, 234), panel.topleft, panel.bottomleft)

#     def text(value, x, y, color=ink, *, large=False):
#         surface.blit((title_font if large else font).render(str(value), True, color), (left + x, y))

#     text('Recovery Dashboard', 16, 13, large=True)
#     text(f'F1 Dashboard  ·  F2 Tree links [{"ON" if links_visible else "OFF"}]', 307, 17, muted)
#     text(f'Simulation time   {now:.2f} s', 16, 42, muted)
#     if view is None:
#         text('Waiting for a Recovery session', 16, 76, muted)
#         return

#     col_width = 253

#     def section(title, rows, x, y):
#         text(title, x, y, accent, large=True)
#         y += 23
#         for label, value in rows:
#             text(label, x, y, muted)
#             rendered = font.render(str(value), True, ink)
#             surface.blit(rendered, (left + x + col_width - rendered.get_width(), y))
#             y += 16
#         return y + 10

#     counts = Counter(view.roles.values())
#     participants = len(view.snapshot.connected_ids) if view.snapshot is not None else 0
#     disconnected = len(view.snapshot.disconnected_ids) if view.snapshot is not None else 0
#     current = Counter(reason for reasons in view.restrictions.values() for reason in reasons)
#     total, returned = len(view.target_ids), len(view.returned)
#     progress = returned / total if total else 0.0
#     x1, x2, top = 16, 280, 69
#     y1 = section('Session', (
#         ('Recovery Session ID', view.context.session_id), ('Recovery Branch ID', view.context.branch_id),
#         ('Tree Mode', view.mode), ('Status', status),
#     ), x1, top)
#     y1 = section('Tree', (
#         ('Total Recovery Targets', total), ('Tree Participants (incl. Root)', participants),
#         ('Internal Nodes', counts[BFSNodeState.INTERNAL]), ('Leaf Nodes', counts[BFSNodeState.LEAF]),
#         ('Parent–Child Links', len(view.links)), ('Parent Changes', view.parent_changes),
#         ('Parent Changes/sec', sum(now - stamp < 1 for stamp in view.recent_changes)),
#         ('Internal → Leaf', view.internal_to_leaf), ('Leaf → Internal', view.leaf_to_internal),
#         ('Disconnected Nodes', disconnected), ('Tree Repair Success', view.repairs),
#         ('Protected Component Links', len(view.component_links)),
#     ), x1, y1)
#     y1 = section('Dynamic Boundary', (
#         ('Active Boundary Robots', len(view.active_boundary)), ('Boundary Activations', view.activations),
#         ('Boundary Handovers', view.handovers),
#         ('Released Boundary Navigating', len(view.navigating & (view.boundary_experienced - view.active_boundary))),
#         ('Boundary → NORMAL', len(view.boundary_experienced & view.returned)),
#     ), x1, y1)
#     y2 = section('Recovery', (
#         ('Tree Exited', len(view.exited)),
#         ('Tree Exited / Navigating', len((view.approaching & view.navigating) - view.arrived)),
#         ('Junction Arrived', len(view.arrived)), ('Returned to NORMAL', returned),
#         ('Unrecovered Targets', total - returned), ('Recovery Progress', f'{100 * progress:.1f}%'),
#         ('Participant Scope Verified', 'Yes' if scope_verified else 'No'),
#         ('Completion Gate', 'Verified' if completion_verified else 'Pending'),
#     ), x2, top)
#     pygame.draw.rect(surface, (216, 226, 238), (left + x2, y2, col_width, 5), border_radius=2)
#     if progress:
#         pygame.draw.rect(surface, accent, (left + x2, y2, round(col_width * progress), 5), border_radius=2)
#     y2 = section('Motion limits · now / total', (
#         *((label, f'{current[key]} / {view.blocked_total[key]}') for key, label in RESTRICTIONS),
#         ('Unique blocked / robot rounds', f'{len(view.restrictions)} / {view.blocked_rounds}'),
#     ), x2, y2 + 14)
#     y = max(y1, y2)
#     text('Purple links: protected components', x2, y, COMPONENT_LINK_COLOR)
#     text('Recent events', x1, y, accent, large=True)
#     for row, event in enumerate(reversed(view.events)):
#         text(event, x1, y + 23 + row * 15)
